"""Train town embeddings on Pizzaiolo pizzas.

Usage::

    python -m potemkin.pizza.generate --out data/pizza --train 100 --val 10 --test 30
    python -m potemkin.pizza.train --train data/pizza/train --val data/pizza/val --out model.pt
    python -m potemkin.pizza.evaluate --checkpoint model.pt --data data/pizza/test

Every object of a pizza (the pizza, its toppings, its base, its country flag)
is cropped from the image using its bounding box and embedded as a point in
``R^n`` by a small CNN. Each ontology class is a town in ``R^n`` that should
contain exactly the objects of that class; each role is a town in ``R^{2n}``
that should contain exactly the pairs ``(a, b)`` of objects related by it.
"""

import argparse
import dataclasses
import random
import typing

import numpy as np
import torch

from potemkin.dynamics import ObjectForces, ShapeDynamics
from potemkin.loss.region_loss import (ObservedRelations, cross_scene_loss, margin_penalty, margin_targets,
                                       region_sampling_loss, volume_penalty)
from potemkin.loss.town_loss import DistanceLoss, SoftContainmentLoss
from potemkin.pizza.data import PizzaDataset, all_pairs, collate, cross_pairs, load_ontology, preprocess
from potemkin.pizza.evaluate import metrics, summary
from potemkin.pizza.model import PizzaTownModel


def load_checkpoint(path: str) -> PizzaTownModel:
    checkpoint = torch.load(path, map_location="cpu")
    model = PizzaTownModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model


@torch.no_grad()
def embed_all(model, data, device="cpu", batch_size=1024) -> torch.Tensor:
    """Embeddings of all objects (in evaluation mode)."""
    training = model.training
    model.eval()
    result = torch.cat([model.embed(data["crops"][i:i + batch_size].to(device),
                                    data["geoms"][i:i + batch_size].to(device))
                        for i in range(0, len(data["crops"]), batch_size)])
    model.train(training)
    return result


@dataclasses.dataclass
class Domain:
    """The towns of all classes or roles. Their particles are objects and pairs of objects, respectively. Apart from
    this, both domains are treated in exactly the same way."""
    name: str
    net: torch.nn.Module
    weight: float
    labels: torch.Tensor  # (particles x towns), of the whole training set
    offsets: torch.Tensor  # the particles of pizza p are offsets[p], ..., offsets[p + 1] - 1
    pairs: typing.Optional[torch.Tensor] = None  # (particles x 2) indices of the objects
    known: typing.Optional[torch.Tensor] = None  # (particles x towns), which labels are known (default: all)
    cross: typing.Optional[torch.Tensor] = None  # the particles that consist of objects of different pizzas
    dynamics: typing.Optional[ShapeDynamics] = None
    targets: typing.Optional[tuple] = None  # see margin_targets

    def ids(self, pizzas) -> torch.Tensor:
        return torch.cat([torch.arange(*self.offsets[p:p + 2].tolist()) for p in pizzas]).to(self.labels.device)

    @staticmethod
    def particles(x: torch.Tensor, pairs: typing.Optional[torch.Tensor]) -> torch.Tensor:
        """Embeddings of (or forces on) particles, given those of the objects."""
        return x if pairs is None else torch.cat((x[pairs[:, 0]], x[pairs[:, 1]]), dim=-1)


def train(model, train_data, val_data=None, ontology=None, epochs=20, batch_size=16, lr=1e-3, geometry_lr=1e-2,
          role_weight=1.0, loss="soft", device="cpu", out=None, log=print, region_weight=0.0, cross_weight=0.0,
          extra_samples=2048, volume_weight=0.0, volume_scale="log",
          margin_weight=0.0, margin=5.0, dynamics=None, check_every=50, warmup=200):
    """Train a model on labelled scenes. The ontology is only used to evaluate it on the validation data.

    All losses and rules for regions are the same for classes and roles (see :class:`Domain`). The sum of those for
    roles is multiplied by ``role_weight``.

    :param region_weight: weight of :func:`potemkin.loss.region_loss.region_sampling_loss`
    :param cross_weight: weight of :func:`potemkin.loss.region_loss.cross_scene_loss`. If it is positive, the pairs of
        :func:`potemkin.pizza.data.cross_pairs` are also particles for the pressure on roles.
    :param volume_weight: weight of :func:`potemkin.loss.region_loss.volume_penalty`
    :param volume_scale: ``log`` or ``linear``
    :param margin_weight: weight of :func:`potemkin.loss.region_loss.margin_penalty`. Its targets are computed
        at every check.
    :param margin: see :func:`potemkin.loss.region_loss.margin_targets`
    :param dynamics: parameters of :class:`potemkin.dynamics.ShapeDynamics` (a dict), which are the same for classes
        and roles. All towns start with one house and no cut-outs, and others are created (and removed) by pressure
        and tension. Their numbers are not limited.
    :param check_every: number of batches between two checks (creation and removal of shapes, margin targets)
    :param warmup: number of batches before forces are averaged, shapes are checked and margins are penalised
    :param extra_samples: number of points and pairs that are sampled per batch for each of these losses
    """
    model.to(device)
    loader = torch.utils.data.DataLoader(PizzaDataset(train_data), batch_size=batch_size, shuffle=True,
                                         collate_fn=collate)
    # Regions usually have to move by several units, so their parameters get a separate learning rate.
    optimizer = torch.optim.Adam([
        dict(params=model.encoder.parameters(), lr=lr),
        dict(params=list(model.concepts.parameters()) + list(model.relations.parameters()), lr=geometry_lr),
    ])
    loss_fn = SoftContainmentLoss() if loss == "soft" else DistanceLoss()
    if loss != "soft":
        raise ValueError("Houses and cut-outs are created by pressure and tension, which are only defined for the "
                         "soft loss.")
    pairs, pair_labels, pair_offsets = all_pairs(train_data)
    known = cross = object_forces = None
    if cross_weight:
        other, other_known = cross_pairs(train_data)
        cross = torch.arange(len(pairs), len(pairs) + len(other), device=device)
        known = torch.cat((torch.ones_like(pair_labels, dtype=torch.bool), other_known)).to(device)
        pair_labels = torch.cat((pair_labels, torch.zeros_like(other_known)))
        pairs = torch.cat((pairs, other))
    object_labels = train_data["labels"].to(device)
    domains = [Domain("classes", model.concepts, 1.0, object_labels, train_data["offsets"]),
               Domain("roles", model.relations, role_weight, pair_labels.to(device), pair_offsets, pairs.to(device),
                      known, cross)]
    domains = [domain for domain in domains if domain.weight and len(domain.labels)]
    for domain in domains:
        net = domain.net
        if net.town_frame_tensor.shape[1] != 1 or net.town_windows_tensor.shape[2] or not net.house_active.all():
            raise ValueError("All towns have to start with one house and no cut-outs.")
        domain.dynamics = ShapeDynamics(net, len(domain.labels), windows=True, houses=True, **(dynamics or {}))
        if domain.cross is not None:
            object_forces = ObjectForces(len(object_labels), model.dim, domain.dynamics.decay, device)
    step = 0
    best = -float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loader:
            result = model(batch["crops"].to(device), batch["geoms"].to(device), batch["pairs"].to(device))
            embeddings = result["embeddings"]
            embeddings.retain_grad()
            batch_pairs = batch["pairs"].to(device)
            # Output, labels and pairs of the particles of the batch
            particles = dict(classes=(result["concepts"], batch["labels"].to(device), None))
            if "roles" in result:
                particles["roles"] = result["roles"], batch["pair_labels"].to(device), batch_pairs
            loss = 0.0
            for domain in domains:
                domain_loss = 0.0
                if domain.name in particles:
                    output, labels, batch_index = particles[domain.name]
                    domain_loss = loss_fn(output, labels)
                    domain_loss = domain_loss + domain.dynamics.inertia_loss(
                        domain.ids(batch["pizzas"]), domain.particles(embeddings, batch_index))
                if volume_weight:
                    domain_loss = domain_loss + volume_weight * volume_penalty(
                        domain.net, model.encoder.bound, volume_scale)
                if domain.targets is not None:
                    domain_loss = domain_loss + margin_weight * margin_penalty(domain.net, *domain.targets)
                loss = loss + domain.weight * domain_loss
            if region_weight or cross_weight:
                labels = batch["labels"].to(device)
                seen = ObservedRelations(labels, batch["pairs"].to(device), batch["pair_labels"].to(device))
                if region_weight:
                    loss = loss + region_weight * region_sampling_loss(
                        loss_fn, model.concepts, model.relations, result["embeddings"], labels, seen,
                        extra_samples, model.encoder.bound, role_weight)
                if cross_weight:
                    loss = loss + cross_weight * role_weight * cross_scene_loss(
                        loss_fn, model.relations, result["embeddings"], seen, extra_samples,
                        batch["pizza_offsets"][:-1])  # the pizza is the first object of every scene
            optimizer.zero_grad()
            loss.backward()
            step += 1
            if step > warmup:
                for domain in domains:
                    if domain.name in particles:
                        _, labels, batch_index = particles[domain.name]
                        # The loss is averaged over particles and towns. The unit of the forces is the one of a
                        # single town on a single particle.
                        force = -embeddings.grad * labels.numel() / domain.weight
                        domain.dynamics.update(
                            domain.ids(batch["pizzas"]), domain.particles(embeddings.detach(), batch_index),
                            labels, domain.particles(force, batch_index))
                        if domain.cross is not None:
                            object_forces.update(domains[0].ids(batch["pizzas"]), force)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step > warmup and step % check_every == 0:
                objects = embed_all(model, train_data, device)
                for domain in domains:
                    points = domain.particles(objects, domain.pairs)
                    if domain.cross is not None:
                        ids = domain.cross
                        domain.dynamics.update(ids, points[ids], domain.labels[ids],
                                               domain.particles(object_forces.force, domain.pairs[ids]),
                                               domain.known[ids])
                    stats = domain.dynamics.check(points, domain.labels, optimizer, domain.known)
                    log(f"  step {step} ({domain.name}): " + ", ".join(f"{k} {v:.4g}" for k, v in stats.items()))
                    if margin_weight:  # after the check, since it may create and remove houses
                        domain.targets = margin_targets(domain.net, points, domain.labels, margin)
            total, n = total + loss.item(), n + 1
        entry = dict(epoch=epoch, loss=total / max(n, 1))
        message = f"epoch {epoch:3d}  loss {entry['loss']:.4f}"
        if val_data is not None:
            results, _ = metrics(model, val_data, ontology, device=device)
            score = results["concepts"]["micro_f1"] + results.get("roles", {}).get("micro_f1", 0.0)
            entry["val"] = {k: v for k, v in results.items() if k != "per_axiom"}
            message += "\n" + summary(results)
        else:
            score = -entry["loss"]
        history.append(entry)
        if out is not None and score > best:
            best = score
            torch.save(dict(config=model.config(), state_dict=model.state_dict(), epoch=epoch), out)
            message += "  [saved]"
        log(message)
    return history


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", required=True, help="Pizzaiolo dataset directory for training")
    parser.add_argument("--val", help="Pizzaiolo dataset directory for validation/model selection")
    parser.add_argument("--out", default="pizza_towns.pt", help="Checkpoint path")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16, help="Pizzas per batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate of the CNN encoder")
    parser.add_argument("--geometry-lr", type=float, default=1e-2, help="Learning rate of the class/role regions")
    parser.add_argument("--dim", type=int, default=8, help="Dimension n of the concept space")
    parser.add_argument("--role-weight", type=float, default=1.0)
    parser.add_argument("--loss", choices=("soft", "distance"), default="soft",
                        help="SoftContainmentLoss or DistanceLoss")
    parser.add_argument("--region-weight", type=float, default=0.0,
                        help="Weight of the loss on points sampled from the regions (0: off)")
    parser.add_argument("--cross-weight", type=float, default=0.0,
                        help="Weight of the role loss on pairs of objects of different pizzas (0: off)")
    parser.add_argument("--volume-weight", type=float, default=0.0,
                        help="Weight of the penalty on the volume of the regions (0: off)")
    parser.add_argument("--volume-scale", choices=("log", "linear"), default="log",
                        help="Penalise the logarithm of the volume or the volume itself")
    parser.add_argument("--margin-weight", type=float, default=0.0,
                        help="Weight of the penalty on the distance of the faces of regions to their "
                             "outermost member plus a margin that is the same for all of them (0: off)")
    parser.add_argument("--margin", type=float, default=5.0,
                        help="This margin, in multiples of the temperature")
    parser.add_argument("--min-points", type=int, default=5,
                        help="Number of stuck points close to each other that is required for a new shape")
    parser.add_argument("--min-force", type=float, default=0.1,
                        help="Average pressure or tension above which a point can be stuck")
    parser.add_argument("--still-speed", type=float, default=0.075,
                        help="Maximal momentum of a stuck point (average movement between two checks)")
    parser.add_argument("--window-fit", type=float, default=3.0,
                        help="Distance of the faces of a new cut-out to its points (except for the direction in "
                             "which they push), in multiples of the temperature")
    parser.add_argument("--inertia", type=float, default=0.0,
                        help="Initial strength of the force in the direction of the momentum of a point (0: off)")
    parser.add_argument("--inertia-decay", type=float, default=0.9,
                        help="Factor for the strength of this force at every check")
    parser.add_argument("--check-every", type=int, default=50, help="Batches between two checks")
    parser.add_argument("--warmup", type=int, default=200, help="Batches before forces are averaged")
    parser.add_argument("--extra-samples", type=int, default=2048,
                        help="Points/pairs sampled per batch for each of these two losses")
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ontology = load_ontology(args.train)
    train_data = preprocess(args.train, ontology, crop_size=args.crop_size)
    val_data = preprocess(args.val, ontology, crop_size=args.crop_size) if args.val else None
    model = PizzaTownModel(train_data["classes"], train_data["roles"], dim=args.dim)
    train(model, train_data, val_data, ontology, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          geometry_lr=args.geometry_lr, loss=args.loss,
          role_weight=args.role_weight, device=args.device, out=args.out,
          region_weight=args.region_weight, cross_weight=args.cross_weight, extra_samples=args.extra_samples,
          volume_weight=args.volume_weight, volume_scale=args.volume_scale,
          margin_weight=args.margin_weight, margin=args.margin,
          dynamics=dict(min_points=args.min_points,
                        min_force=args.min_force, still_speed=args.still_speed, inertia=args.inertia,
                        inertia_decay=args.inertia_decay, fit=args.window_fit),
          check_every=args.check_every, warmup=args.warmup)


if __name__ == "__main__":
    main()
