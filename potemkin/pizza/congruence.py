"""Evaluate whether the learned regions adhere to the semantics of the pizza ontology.

Usage::

    python -m potemkin.pizza.congruence --checkpoint model.pt --data data/pizza/test --out results/

The learned regions form an S-model. For every axiom ``C ⊑ D`` of the ontology, the regions of ``C`` and
``D`` are computed with the semantics of the paper, and the axiom is

* ``satisfied`` if the region of ``C`` is contained in the region of ``D``,
* ``vacuous`` if it is satisfied only because the region of ``C`` (for disjointness: of one of the two
  classes) is empty,
* ``violated`` otherwise.

Domain and range axioms are the ALC axioms ``∃r.⊤ ⊑ C`` and ``⊤ ⊑ ∀r.C``. Role inclusions and inverse
roles are not part of ALC; they are checked as containments between the regions ``Ω^r`` (all roles share
the same ``α`` and ``β``). Number restrictions, functionality and transitivity are not checked.

Since containment is all-or-nothing, three degrees (the share of ``C`` that is in ``D``) are reported, too:

* ``region``: the share of the region's volume within ``[-bound, bound]^n``, the range of the encoder
  (estimated by sampling),
* ``embedding``: the share of the embedded objects of the dataset,
* ``scene``: the share of the objects of the dataset if, unlike in the S-model, quantifiers only range
  over the objects of the same pizza, using the predicted classes and roles. This is how the training
  labels are defined.

Vacuous axioms are counted, but excluded from the rate of satisfied axioms and from the mean degrees.
If an axiom consists of several inclusions, the smallest degree is reported.

Axioms about names without any positive example in the dataset are reported separately, since nothing
could be learned about them. Nominals are treated as ordinary concepts.
"""

import argparse
import dataclasses
import json
import os
import typing

import owlready2
import torch

from potemkin.alc import And, Atomic, Bottom, Concept, Exists, Forall, Not, Or, Subsumption, Top
from potemkin.congruence import FiniteSemantics, names, sample_town
from potemkin.pizza.data import load_ontology, preprocess
from potemkin.pizza.ontology import PizzaOntology, nominal
from potemkin.towns.geometry import House, Town
from potemkin.towns.shape import Box


STATUSES = ("satisfied", "vacuous", "violated")
DEGREES = ("region", "embedding", "scene")


class Unsupported(Exception):
    pass


@dataclasses.dataclass
class AxiomCheck:
    kind: str
    text: str
    # Pairs (C, D) for C ⊑ D; for role axioms, pairs of (role, inverted?)
    inclusions: typing.List[typing.Tuple]
    on_roles: bool = False
    vocabulary: typing.Set[str] = dataclasses.field(default_factory=set)


# ---------------------------------------------------------------------- #
# OWL -> ALC
# ---------------------------------------------------------------------- #
def _fold(op, concepts):
    result = concepts[0]
    for c in concepts[1:]:
        result = op(result, c)
    return result


def translate(expr) -> Concept:
    """Translate an OWL class expression to ALC (with nominals as atomic concepts)."""
    if expr is owlready2.Thing:
        return Top()
    if expr is owlready2.Nothing:
        return Bottom()
    if isinstance(expr, owlready2.ThingClass):
        return Atomic(expr.name)
    if isinstance(expr, owlready2.And):
        return _fold(And, [translate(e) for e in expr.Classes])
    if isinstance(expr, owlready2.Or):
        return _fold(Or, [translate(e) for e in expr.Classes])
    if isinstance(expr, owlready2.Not):
        return Not(translate(expr.Class))
    if isinstance(expr, owlready2.OneOf):
        return _fold(Or, [Atomic(nominal(i.name)) for i in expr.instances])
    if isinstance(expr, owlready2.Restriction):
        if not isinstance(expr.property, owlready2.ObjectPropertyClass):
            raise Unsupported("inverse role in a restriction")
        role = expr.property.name
        if expr.type == owlready2.VALUE:
            return Exists(role, Atomic(nominal(expr.value.name)))
        if expr.type not in (owlready2.SOME, owlready2.ONLY):
            if not (expr.type == owlready2.MIN and expr.cardinality == 1):
                raise Unsupported("number restriction")
        filler = translate(expr.value if expr.value is not None else owlready2.Thing)
        return Forall(role, filler) if expr.type == owlready2.ONLY else Exists(role, filler)
    raise Unsupported(type(expr).__name__)


def ontology_axioms(ontology: PizzaOntology):
    """All axioms that can be checked, and a list of those that cannot (with the reason)."""
    checks, skipped = [], []

    def text(expr):
        return str(expr).replace(ontology.onto.name + ".", "")

    def add(kind, label, build):
        try:
            inclusions = build()
            checks.append(AxiomCheck(kind, label, inclusions,
                                     vocabulary=set().union(*[names(c) | names(d) for c, d in inclusions])))
        except Unsupported as e:
            skipped.append(dict(kind=kind, axiom=label, reason=str(e)))

    for a, b in ontology.subsumptions():
        add("subsumption", f"{a} ⊑ {b}", lambda: [(Atomic(a), Atomic(b))])
    for a, b in ontology.disjointness():
        add("disjointness", f"{a} ⊓ {b} ⊑ ⊥", lambda: [(Atomic(a), ~Atomic(b)), (Atomic(b), ~Atomic(a))])
    for c in sorted(ontology.onto.classes(), key=lambda c: c.name):
        for e in c.is_a:
            if not isinstance(e, owlready2.ThingClass):
                add("restriction", f"{c.name} ⊑ {text(e)}", lambda: [(Atomic(c.name), translate(e))])
        for e in c.equivalent_to:
            add("definition (⊑)", f"{c.name} ⊑ {text(e)}", lambda: [(Atomic(c.name), translate(e))])
            add("definition (⊒)", f"{text(e)} ⊑ {c.name}", lambda: [(translate(e), Atomic(c.name))])

    def add_roles(kind, label, inclusions):
        checks.append(AxiomCheck(kind, label, inclusions, True, {r for pair in inclusions for r, _ in pair}))

    for p in sorted(ontology.onto.object_properties(), key=lambda p: p.name):
        for s in p.is_a:
            if isinstance(s, owlready2.ObjectPropertyClass) and s.name in ontology.role_names:
                add_roles("role hierarchy", f"{p.name} ⊑ {s.name}", [((p.name, False), (s.name, False))])
            elif s in (owlready2.FunctionalProperty, owlready2.TransitiveProperty):
                skipped.append(dict(kind="role characteristic", axiom=f"{s.name}({p.name})",
                                    reason="functional/transitive role"))
        q = p.inverse_property
        if q is not None and p.name < q.name:
            add_roles("inverse roles", f"{p.name} ≡ {q.name}⁻",
                      [((p.name, False), (q.name, True)), ((q.name, True), (p.name, False))])
        for c in p.domain:
            add("domain", f"∃{p.name}.⊤ ⊑ {text(c)}", lambda: [(Exists(p.name, Top()), translate(c))])
        for c in p.range:
            add("range", f"⊤ ⊑ ∀{p.name}.{text(c)}", lambda: [(Top(), Forall(p.name, translate(c)))])
    return checks, skipped


# ---------------------------------------------------------------------- #
# Evaluation
# ---------------------------------------------------------------------- #
@torch.no_grad()
def _predictions(model, data, device, batch_size=512):
    """Embeddings, predicted classes, all pairs of objects of the same pizza, and their predicted roles."""
    model.eval()
    embeddings, concepts, roles = [], [], []
    for i in range(0, len(data["crops"]), batch_size):
        e = model.embed(data["crops"][i:i + batch_size].to(device), data["geoms"][i:i + batch_size].to(device))
        embeddings.append(e)
        concepts.append(model.concepts(e)["crisp_containment"].bool().cpu())
    embeddings = torch.cat(embeddings)
    offsets = data["offsets"].tolist()
    pairs = torch.cat([torch.cartesian_prod(torch.arange(a, b), torch.arange(a, b))
                       for a, b in zip(offsets[:-1], offsets[1:])])
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    for chunk in pairs.split(8192):
        x = torch.cat((embeddings[chunk[:, 0]], embeddings[chunk[:, 1]]), dim=-1)
        roles.append(model.relations(x)["crisp_containment"].bool().cpu())
    return embeddings.cpu(), torch.cat(concepts), pairs, torch.cat(roles)


def _swap(town: Town, n: int) -> Town:
    """Exchange the first and the last ``n`` coordinates, i.e. invert a role."""
    def swap(box):
        return Box(*[torch.cat((v[n:], v[:n])) for v in (box.lower, box.upper, box.lower_closed, box.upper_closed)])

    return Town(House(swap(h.body), [swap(w) for w in h.cutouts]) for h in town.houses)


def _share(values: torch.Tensor) -> typing.Optional[float]:
    return float(values.float().mean()) if len(values) else None


def congruence(model, data: dict, ontology: PizzaOntology, samples: int = 1000, seed: int = 0,
               device="cpu") -> dict:
    generator = torch.Generator().manual_seed(seed)
    embeddings, predicted, pairs, predicted_roles = _predictions(model, data, device)
    shapes = model.to_shape_model()
    bound = model.encoder.bound
    clip = Box(torch.full((model.dim,), -bound), torch.full((model.dim,), bound))
    pair_clip = Box(clip.lower.repeat(2), clip.upper.repeat(2))
    scenes = FiniteSemantics(
        {c: predicted[:, i].numpy() for i, c in enumerate(model.classes)},
        {r: tuple(pairs[predicted_roles[:, i]].T.numpy()) for i, r in enumerate(model.roles)})
    pair_points = torch.cat((embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]), dim=-1)

    has_examples = {c for c, n in zip(data["classes"], data["labels"].sum(0).tolist()) if n}
    has_examples |= {data["roles"][r] for r in set(data["role_pairs"][:, 1].tolist())}

    def role_region(role):
        name, inverted = role
        omega = shapes.roles[name].omega
        return _swap(omega, model.dim) if inverted else omega

    def check_inclusion(c, d, on_roles):
        if on_roles:
            lhs, rhs = role_region(c), role_region(d)
            holds = rhs.contains(lhs, shapes.role_domain)
            points, box = pair_points, pair_clip
        else:
            lhs, rhs = shapes.interpret(c), shapes.interpret(d)
            holds = shapes.satisfies(Subsumption(c, d))
            points, box = embeddings, clip
        region = rhs.contains_points(sample_town(lhs, box, samples, generator))
        embedded = rhs.contains_points(points[lhs.contains_points(points).bool()])
        if on_roles:
            scene = embedded
        else:
            scene = torch.from_numpy(scenes.member(d)[scenes.member(c)])
        return dict(holds=holds, empty=lhs.is_empty(), region=_share(region), embedding=_share(embedded),
                    embedding_samples=len(embedded), scene=_share(scene), scene_samples=len(scene))

    checks, skipped = ontology_axioms(ontology)
    rows = []
    for check in checks:
        parts = [check_inclusion(c, d, check.on_roles) for c, d in check.inclusions]
        if not all(p["holds"] for p in parts):
            status = "violated"
        else:
            status = "vacuous" if any(p["empty"] for p in parts) else "satisfied"
        row = dict(kind=check.kind, axiom=check.text, has_examples=check.vocabulary <= has_examples, status=status)
        for key in DEGREES:
            values = [p[key] for p in parts if p[key] is not None]
            row[key] = min(values) if values else None
        row["inclusions"] = parts
        rows.append(row)
    learnable = [r for r in rows if r["has_examples"]]
    by_kind = {kind: _aggregate([r for r in learnable if r["kind"] == kind])
               for kind in dict.fromkeys(r["kind"] for r in learnable)}
    return dict(overall=_aggregate(learnable), by_kind=by_kind,
                without_examples=_aggregate([r for r in rows if not r["has_examples"]]),
                skipped=skipped, axioms=rows, settings=dict(samples=samples, seed=seed, bound=bound))


def _aggregate(rows) -> dict:
    result = dict(axioms=len(rows))
    for status in STATUSES:
        result[status] = sum(r["status"] == status for r in rows)
    # Vacuous axioms say nothing about what was learned
    rows = [r for r in rows if r["status"] != "vacuous"]
    result["satisfied_rate"] = result["satisfied"] / len(rows) if rows else None
    for key in DEGREES:
        values = [r[key] for r in rows if r[key] is not None]
        result[key] = sum(values) / len(values) if values else None
        result[f"{key}_axioms"] = len(values)
    return result


def congruence_summary(results: dict) -> str:
    lines = ["Congruence with the ontology (rate: satisfied / non-vacuous axioms; degrees: mean over the "
             "non-vacuous axioms with examples of the left-hand side, their number in brackets)",
             " " * 18 + "".join(f"{h:>10s}" for h in ("axioms",) + STATUSES)
             + f"{'rate':>8s}" + "".join(f"{h:>13s}" for h in DEGREES)]
    for name, r in [*results["by_kind"].items(), ("all", results["overall"]),
                    ("(no examples)", results["without_examples"])]:
        lines.append(f"{name:18s}" + "".join(f"{r[k]:10d}" for k in ("axioms",) + STATUSES)
                     + (f"{'-':>8s}" if r["satisfied_rate"] is None else f"{r['satisfied_rate']:8.3f}") + "".join(
            f"{'-':>13s}" if r[k] is None else f"{r[k]:7.3f} ({r[k + '_axioms']:3d})" for k in DEGREES))
    reasons = {}
    for s in results["skipped"]:
        reasons[s["reason"]] = reasons.get(s["reason"], 0) + 1
    lines.append("Not checked: " + (", ".join(f"{n} x {r}" for r, n in reasons.items()) or "none"))
    return "\n".join(lines)


def main(argv=None):
    from potemkin.pizza.train import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Pizzaiolo dataset directory")
    parser.add_argument("--out", help="Directory for congruence.json")
    parser.add_argument("--samples", type=int, default=1000,
                        help="Samples per inclusion to estimate the share of the volume")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    model = load_checkpoint(args.checkpoint).to(args.device)
    ontology = load_ontology(args.data)
    data = preprocess(args.data, ontology, crop_size=args.crop_size)
    if data["classes"] != model.classes or data["roles"] != model.roles:
        raise ValueError("The dataset's ontology does not match the model's classes/roles.")
    results = congruence(model, data, ontology, args.samples, args.seed, args.device)
    print(congruence_summary(results))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "congruence.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
