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
import random

import numpy as np
import torch

from potemkin.loss.region_loss import (ObservedRelations, cross_scene_loss, region_sampling_loss,
                                       volume_penalty)
from potemkin.loss.town_loss import DistanceLoss, SoftContainmentLoss
from potemkin.pizza.data import PizzaDataset, collate, load_ontology, preprocess
from potemkin.pizza.evaluate import metrics, summary
from potemkin.pizza.model import PizzaTownModel


def load_checkpoint(path: str) -> PizzaTownModel:
    checkpoint = torch.load(path, map_location="cpu")
    model = PizzaTownModel(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model


def train(model, train_data, val_data=None, ontology=None, epochs=20, batch_size=16, lr=1e-3, geometry_lr=1e-2,
          role_weight=1.0, loss="soft", device="cpu", out=None, log=print, region_weight=0.0, cross_weight=0.0,
          extra_samples=2048, volume_weight=0.0, volume_scale="log"):
    """Train a model on labelled scenes. The ontology is only used to evaluate it on the validation data.

    :param region_weight: weight of :func:`potemkin.loss.region_loss.region_sampling_loss`
    :param cross_weight: weight of :func:`potemkin.loss.region_loss.cross_scene_loss`
    :param volume_weight: weight of :func:`potemkin.loss.region_loss.volume_penalty` on the class regions
    :param volume_scale: ``log`` or ``linear``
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
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loader:
            result = model(batch["crops"].to(device), batch["geoms"].to(device), batch["pairs"].to(device))
            loss = loss_fn(result["concepts"], batch["labels"].to(device))
            if "roles" in result:
                loss = loss + role_weight * loss_fn(result["roles"], batch["pair_labels"].to(device))
            if volume_weight:
                loss = loss + volume_weight * volume_penalty(model.concepts, model.encoder.bound, volume_scale)
            if region_weight or cross_weight:
                labels = batch["labels"].to(device)
                seen = ObservedRelations(labels, batch["pairs"].to(device), batch["pair_labels"].to(device))
                if region_weight:
                    loss = loss + region_weight * region_sampling_loss(
                        loss_fn, model.concepts, model.relations, result["embeddings"], labels, seen,
                        extra_samples, model.encoder.bound, role_weight)
                if cross_weight:
                    loss = loss + cross_weight * role_weight * cross_scene_loss(
                        loss_fn, model.relations, result["embeddings"], seen, extra_samples)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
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
    parser.add_argument("--houses", type=int, default=3, help="Houses per class town")
    parser.add_argument("--cutouts", type=int, default=2, help="Cut-outs per house of a class town")
    parser.add_argument("--role-houses", type=int, default=3)
    parser.add_argument("--role-cutouts", type=int, default=2)
    parser.add_argument("--role-weight", type=float, default=1.0)
    parser.add_argument("--loss", choices=("soft", "distance"), default="soft",
                        help="SoftContainmentLoss or DistanceLoss")
    parser.add_argument("--region-weight", type=float, default=0.0,
                        help="Weight of the loss on points sampled from the regions (0: off)")
    parser.add_argument("--cross-weight", type=float, default=0.0,
                        help="Weight of the role loss on pairs of objects of different pizzas (0: off)")
    parser.add_argument("--volume-weight", type=float, default=0.0,
                        help="Weight of the penalty on the volume of the class regions (0: off)")
    parser.add_argument("--volume-scale", choices=("log", "linear"), default="log",
                        help="Penalise the logarithm of the volume or the volume itself")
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
    model = PizzaTownModel(train_data["classes"], train_data["roles"], dim=args.dim, houses=args.houses,
                           cutouts=args.cutouts, role_houses=args.role_houses, role_cutouts=args.role_cutouts)
    train(model, train_data, val_data, ontology, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
          geometry_lr=args.geometry_lr, loss=args.loss,
          role_weight=args.role_weight, device=args.device, out=args.out,
          region_weight=args.region_weight, cross_weight=args.cross_weight, extra_samples=args.extra_samples,
          volume_weight=args.volume_weight, volume_scale=args.volume_scale)


if __name__ == "__main__":
    main()
