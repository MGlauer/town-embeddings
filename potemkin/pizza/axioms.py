"""True positives, false positives and false negatives of learned axioms, separately for every axiom shape.

Usage::

    python -m potemkin.pizza.axioms --checkpoint model.pt --train data/pizza/train --out results/

For every shape, *all* axioms over the names with examples in the training data are candidates, e.g.
``A ⊑ ∃r.B`` for all names ``A``, ``r`` and ``B``. Compound expressions without a finite set of candidates
(unions, and the bodies of definitions) are taken from the ontology, but are combined with all names.

* TP: entailed by the ontology (according to the reasoner HermiT), and holds in the model
* FP: not entailed, but holds in the model
* FN: entailed, but does not hold in the model
* vacuous: holds in the model only because a region that it talks about (its *witnesses*, e.g. the
  ``A`` with any ``r``-successor for ``A ⊑ ∀r.B``) is empty. These count neither as positive nor as negative.

Candidates are dropped from all counts if they are trivial in the ontology: if one of their witnesses is
unsatisfiable, or if they follow from a more general axiom that is a candidate of another shape (e.g.
``A ⊑ ∀r.B`` from ``⊤ ⊑ ∀r.B``).

The model is evaluated with the semantics of the paper. For comparison, the same candidates are evaluated on
the training labels, where quantifiers only range over the objects of the same pizza. Entailments are used for
evaluation only. OWL makes the open-world assumption, i.e. an axiom that holds for all training labels is
still a false positive if it is not entailed.
"""

import argparse
import dataclasses
import json
import os
import re
import subprocess
import tempfile
import types
import typing

import owlready2
import owlready2.reasoning
import torch

from potemkin.alc import And, Atomic, Bottom, Concept, Exists, Forall, Not, Or, ShapeModel, Top
from potemkin.congruence import FiniteSemantics, names, sample_town
from potemkin.pizza.congruence import Unsupported, _swap, translate
from potemkin.pizza.data import load_ontology, preprocess
from potemkin.pizza.ontology import PizzaOntology, nominal
from potemkin.towns.shape import Box

RoleName = typing.Tuple[str, bool]  # name, inverted?


@dataclasses.dataclass(frozen=True)
class Candidate:
    """``lhs ⊑ rhs`` for two concepts, or for two (possibly inverted) roles."""
    shape: str
    lhs: typing.Union[Concept, RoleName]
    rhs: typing.Union[Concept, RoleName]
    witnesses: typing.Tuple[Concept, ...] = ()
    implied_by: typing.Tuple[typing.Tuple[Concept, Concept], ...] = ()

    @property
    def on_roles(self) -> bool:
        return isinstance(self.lhs, tuple)

    def __str__(self):
        return f"{show(self.lhs)} ⊑ {show(self.rhs)}"


def show(c) -> str:
    if isinstance(c, tuple):
        return c[0] + ("⁻" if c[1] else "")
    if isinstance(c, Top):
        return "⊤"
    if isinstance(c, Bottom):
        return "⊥"
    if isinstance(c, Atomic):
        return c.name
    if isinstance(c, Not):
        return "¬" + show(c.concept)
    if isinstance(c, (And, Or)):
        return f"({show(c.left)} {'⊓' if isinstance(c, And) else '⊔'} {show(c.right)})"
    return f"{'∃' if isinstance(c, Exists) else '∀'}{c.role}.{show(c.concept)}"


def _parts(c: Concept, op) -> typing.List[Concept]:
    return _parts(c.left, op) + _parts(c.right, op) if isinstance(c, op) else [c]


# ---------------------------------------------------------------------- #
# Candidates
# ---------------------------------------------------------------------- #
def definitions(ontology: PizzaOntology) -> typing.Tuple[typing.List[Concept], typing.List[str]]:
    """The right-hand sides of all definitions, and the names of the classes whose definition is not in ALC."""
    result, skipped = [], []
    for c in sorted(ontology.onto.classes(), key=lambda c: c.name):
        for e in c.equivalent_to:
            try:
                result.append(translate(e))
            except Unsupported:
                skipped.append(c.name)
    return result, skipped


def candidates(classes: typing.Sequence[str], roles: typing.Sequence[str],
               bodies: typing.Iterable[Concept] = ()) -> typing.List[Candidate]:
    """All candidates over the given names.

    :param bodies: compound expressions of the ontology; those with other names are ignored
    """
    top, known = Top(), set(classes) | set(roles)
    atoms = [Atomic(c) for c in classes]
    bodies = [b for b in dict.fromkeys(bodies) if names(b) <= known]
    parts = [p for b in bodies for p in _parts(b, And)]
    unions = list(dict.fromkeys(p for p in parts if isinstance(p, Or)))
    closures = list(dict.fromkeys(p for p in parts if isinstance(p, Forall) and isinstance(p.concept, Or)))
    result = []

    def add(shape, lhs, rhs, witnesses=(), implied_by=()):
        result.append(Candidate(shape, lhs, rhs, (lhs, *witnesses), tuple(implied_by)))

    for a in atoms:
        for b in atoms:
            if a != b:
                add("A ⊑ B", a, b)
            if a.name < b.name:
                add("A ⊓ B ⊑ ⊥", a, Not(b), [b])
        for u in unions:
            add("A ⊑ C₁ ⊔ … ⊔ Cₙ", a, u, implied_by=[(a, p) for p in _parts(u, Or)])
        for r in roles:
            some = And(a, Exists(r, top))
            add("A ⊑ ∃r.⊤", a, Exists(r, top))
            for b in atoms:
                add("A ⊑ ∃r.B", a, Exists(r, b))
                add("A ⊑ ∀r.B", a, Forall(r, b), [some], [(top, Forall(r, b))])
                add("A ⊑ ¬∃r.B", a, Not(Exists(r, b)), [some, Exists(r, b)])
                add("∃r.B ⊑ A", Exists(r, b), a, implied_by=[(Exists(r, top), a)])
            add("∃r.⊤ ⊑ A (domain)", Exists(r, top), a)
            add("⊤ ⊑ ∀r.A (range)", top, Forall(r, a), [Exists(r, top)])
        for f in closures:
            add("A ⊑ ∀r.(B₁ ⊔ … ⊔ Bₙ)", a, f, [And(a, Exists(f.role, top))],
                [(top, f)] + [(a, Forall(f.role, p)) for p in _parts(f.concept, Or)])
        for body in bodies:
            if isinstance(body, And):
                add("C₁ ⊓ … ⊓ Cₙ ⊑ A", body, a, implied_by=[(p, a) for p in _parts(body, And)])
    for r in roles:
        for s in roles:
            if r != s:
                result.append(Candidate("r ⊑ s", (r, False), (s, False)))
            result.append(Candidate("r ⊑ s⁻", (r, False), (s, True)))
    return result


# ---------------------------------------------------------------------- #
# Ground truth
# ---------------------------------------------------------------------- #
def _to_owl(c: Concept, symbols: dict):
    if isinstance(c, Top):
        return owlready2.Thing
    if isinstance(c, Bottom):
        return owlready2.Nothing
    if isinstance(c, Atomic):
        return symbols[c.name]
    if isinstance(c, Not):
        return owlready2.Not(_to_owl(c.concept, symbols))
    if isinstance(c, (And, Or)):
        return (owlready2.And if isinstance(c, And) else owlready2.Or)([_to_owl(c.left, symbols),
                                                                        _to_owl(c.right, symbols)])
    role = symbols[c.role]
    return (role.some if isinstance(c, Exists) else role.only)(_to_owl(c.concept, symbols))


def _nnf(c: Concept, negate: bool = False) -> Concept:
    """Negation normal form of ``c`` (or of ``¬c``)."""
    if isinstance(c, (Top, Bottom)):
        return c if not negate else Bottom() if isinstance(c, Top) else Top()
    if isinstance(c, Atomic):
        return Not(c) if negate else c
    if isinstance(c, Not):
        return _nnf(c.concept, not negate)
    if isinstance(c, (And, Or)):
        return (And if isinstance(c, And) != negate else Or)(_nnf(c.left, negate), _nnf(c.right, negate))
    return (Exists if isinstance(c, Exists) != negate else Forall)(c.role, _nnf(c.concept, negate))


class Entailments:
    """Which of the given inclusions between concepts are entailed? It can also be called with roles.

    ``C ⊑ D`` is entailed if and only if ``C ⊓ ¬D`` is unsatisfiable. For every inclusion, a name ``Q`` with
    ``Q ⊑ C ⊓ ¬D`` is added to a copy of the ontology, and HermiT returns the unsatisfiable names. Definitions
    ``Q ≡ ...`` would be much slower: for ``Q ≡ ∀r.B``, HermiT has to decide for every object whether it is in
    ``Q`` or has an ``r``-successor outside of ``B``.

    Role inclusions are the closure of the told ones (including inverse roles).
    """

    def __init__(self, ontology: PizzaOntology, inclusions: typing.Iterable[typing.Tuple[Concept, Concept]],
                 batch_size: int = 400, timeout: float = 300.0):
        self._path, self._timeout = ontology.path, timeout
        self._roles = {p.name: p for p in ontology.onto.object_properties()}
        self._role_graph = self._told_roles()
        inclusions = list(dict.fromkeys(inclusions))
        self._entailed = {}
        for i in range(0, len(inclusions), batch_size):
            batch = inclusions[i:i + batch_size]
            unsatisfiable = self._unsatisfiable([_nnf(And(c, Not(d))) for c, d in batch])
            self._entailed.update(zip(batch, unsatisfiable))

    def _unsatisfiable(self, concepts: typing.Sequence[Concept]) -> typing.List[bool]:
        world = owlready2.World()
        onto = world.get_ontology("file://" + self._path).load()
        symbols = {c.name: c for c in onto.classes()}
        symbols.update({nominal(i.name): owlready2.OneOf([i]) for i in onto.individuals()})
        symbols.update({p.name: p for p in onto.object_properties()})
        with onto:
            # The last one is certainly unsatisfiable, to check that the output is complete
            for i, concept in enumerate([*concepts, Bottom()]):
                types.new_class(f"Query{i}", (owlready2.Thing,)).is_a.append(_to_owl(concept, symbols))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "queries.owl")
            onto.save(path, format="rdfxml")
            world.close()
            output = subprocess.run(
                [owlready2.JAVA_EXE, "-Xmx4000M", "-cp", owlready2.reasoning._HERMIT_CLASSPATH,
                 "org.semanticweb.HermiT.cli.CommandLine", "-c", "-I", "file://" + path],
                capture_output=True, text=True, timeout=self._timeout)
        found = {name for line in output.stdout.splitlines() if "owl#Nothing>" in line
                 for name in re.findall(r"#(Query\d+)>", line)}
        if output.returncode or f"Query{len(concepts)}" not in found:
            raise RuntimeError("HermiT failed:\n" + output.stderr[-2000:])
        return [f"Query{i}" in found for i in range(len(concepts))]

    @staticmethod
    def _reachable(graph, start):
        seen, todo = {start}, [start]
        while todo:
            for n in graph.get(todo.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen

    def _told_roles(self):
        graph = {}

        def add(a, b):  # also for the inverse roles
            graph.setdefault(a, set()).add(b)
            graph.setdefault((a[0], not a[1]), set()).add((b[0], not b[1]))

        for p in self._roles.values():
            for s in p.is_a:
                if isinstance(s, owlready2.ObjectPropertyClass) and s.name in self._roles:
                    add((p.name, False), (s.name, False))
            if p.inverse_property is not None:
                add((p.name, False), (p.inverse_property.name, True))
                add((p.inverse_property.name, True), (p.name, False))
        return graph

    def __call__(self, lhs, rhs) -> bool:
        if isinstance(lhs, tuple):
            return rhs in self._reachable(self._role_graph, lhs)
        return self._entailed[lhs, rhs]


def label_candidates(ontology: PizzaOntology, axioms: typing.Sequence[Candidate]):
    """Which candidates are entailed? Trivial ones are dropped.

    :return: a list of (candidate, entailed?), and the number of dropped candidates of every shape
    """
    inclusions = [pair for a in axioms if not a.on_roles
                  for pair in ((a.lhs, a.rhs), *a.implied_by, *[(w, Bottom()) for w in a.witnesses])]
    entailed = Entailments(ontology, inclusions)
    result, dropped = [], {}
    for a in axioms:
        if any(entailed(w, Bottom()) for w in a.witnesses) or any(entailed(*p) for p in a.implied_by):
            dropped[a.shape] = dropped.get(a.shape, 0) + 1
        else:
            result.append((a, entailed(a.lhs, a.rhs)))
    return result, dropped


# ---------------------------------------------------------------------- #
# Interpretations
# ---------------------------------------------------------------------- #
class RegionInterpretation:
    """Which axioms hold in an S-model? Equivalent to :meth:`ShapeModel.satisfies`, but faster for many axioms:
    points of the left-hand side are used to refute axioms, all others are checked exactly.

    :param points: points (e.g. embeddings) that are used in addition to sampled ones
    """

    def __init__(self, shapes: ShapeModel, dim: int, bound: float, points: torch.Tensor = None,
                 samples: int = 200, seed: int = 0):
        self.shapes, self.dim, self.samples = shapes, dim, samples
        self.points = torch.zeros((0, dim)) if points is None else points
        self.clip = Box(torch.full((dim,), -bound), torch.full((dim,), bound))
        self.generator = torch.Generator().manual_seed(seed)
        self._empty = {}

    def empty(self, c: Concept) -> bool:
        if c not in self._empty:
            self._empty[c] = self.shapes.interpret(c).is_empty()
        return self._empty[c]

    def _complement(self, c: Concept):
        # ``∀r.X`` is defined as ``¬∃r.¬X``
        if isinstance(c, Not):
            return self.shapes.interpret(c.concept)
        if isinstance(c, Forall):
            return self.shapes.interpret(Exists(c.role, Not(c.concept)))
        return self.shapes.interpret(Not(c))

    def _role(self, role: RoleName):
        omega = self.shapes.roles[role[0]].omega
        return _swap(omega, self.dim) if role[1] else omega

    def _sample(self, c: Concept) -> torch.Tensor:
        town = self.shapes.interpret(c)
        known = self.points[town.contains_points(self.points).bool()][:self.samples]
        return torch.cat((sample_town(town, self.clip, self.samples, self.generator, max_rounds=5), known))

    def holds(self, axioms: typing.Sequence[Candidate]) -> typing.List[bool]:
        result, by_rhs, samples = [True] * len(axioms), {}, {}
        for i, a in enumerate(axioms):
            if a.on_roles:
                result[i] = self._role(a.rhs).contains(self._role(a.lhs), self.shapes.role_domain)
            else:
                by_rhs.setdefault(a.rhs, []).append(i)
                if a.lhs not in samples:
                    samples[a.lhs] = self._sample(a.lhs)
        for rhs, indices in by_rhs.items():
            points = [samples[axioms[i].lhs] for i in indices]
            inside = self.shapes.interpret(rhs).contains_points(torch.cat(points)).bool()
            for i, part in zip(indices, inside.split([len(p) for p in points])):
                result[i] = bool(part.all()) and (
                    self.shapes.interpret(axioms[i].lhs) & self._complement(rhs)).is_empty()
        return result


class LabelInterpretation:
    """Which axioms hold for the labels of a dataset, if quantifiers only range over the same pizza?"""

    def __init__(self, data: dict):
        self.roles = {r: set() for r in data["roles"]}
        offsets = data["offsets"].tolist()
        for pizza, role, a, b in data["role_pairs"].tolist():
            self.roles[data["roles"][role]].add((offsets[pizza] + a, offsets[pizza] + b))
        pairs = {r: torch.tensor(sorted(p), dtype=torch.long).reshape(-1, 2).T.numpy()
                 for r, p in self.roles.items()}
        self.semantics = FiniteSemantics({c: data["labels"][:, i].bool().numpy()
                                          for i, c in enumerate(data["classes"])}, pairs)
        self._cache = {}

    def _member(self, c: Concept):
        if c not in self._cache:
            self._cache[c] = self.semantics.member(c)
        return self._cache[c]

    def empty(self, c: Concept) -> bool:
        return not self._member(c).any()

    def _role(self, role: RoleName):
        return {(b, a) for a, b in self.roles[role[0]]} if role[1] else self.roles[role[0]]

    def holds(self, axioms: typing.Sequence[Candidate]) -> typing.List[bool]:
        return [self._role(a.lhs) <= self._role(a.rhs) if a.on_roles
                else not (self._member(a.lhs) & ~self._member(a.rhs)).any() for a in axioms]


# ---------------------------------------------------------------------- #
# Evaluation
# ---------------------------------------------------------------------- #
def confusion(labelled: typing.Sequence[typing.Tuple[Candidate, bool]], interpretation) -> dict:
    """TP, FP, FN and vacuous axioms (as lists of candidates) for every shape."""
    axioms = [a for a, _ in labelled]
    result = {}
    for (a, entailed), holds in zip(labelled, interpretation.holds(axioms)):
        row = result.setdefault(a.shape, dict(candidates=0, entailed=0, TP=[], FP=[], FN=[],
                                              vacuous_entailed=[], vacuous_other=[]))
        row["candidates"] += 1
        row["entailed"] += entailed
        if holds and any(interpretation.empty(w) for w in a.witnesses):
            row["vacuous_entailed" if entailed else "vacuous_other"].append(a)
        elif holds:
            row["TP" if entailed else "FP"].append(a)
        elif entailed:
            row["FN"].append(a)
    return result


COLUMNS = ("candidates", "entailed", "TP", "FP", "FN", "vacuous_entailed", "vacuous_other")


def counts(result: dict) -> dict:
    return {shape: {k: v if isinstance(v, int) else len(v) for k, v in row.items()} for shape, row in result.items()}


def table(result: dict) -> str:
    """The columns are explained in the module's documentation; ``vac+`` and ``vac-`` are the numbers of entailed
    and other axioms that hold vacuously. Always TP + FN + vac+ = entailed."""
    lines = [f"{'shape':24s}" + "".join(f"{h:>8s}" for h in ("cand.", "entail.", "TP", "FP", "FN", "vac+", "vac-",
                                                             "prec.", "recall"))]
    for shape, row in counts(result).items():
        tp, fp, fn = row["TP"], row["FP"], row["FN"]
        ratios = [f"{tp / n:8.3f}" if n else f"{'-':>8s}" for n in (tp + fp, tp + fn)]
        lines.append(f"{shape:24s}" + "".join(f"{row[k]:8d}" for k in COLUMNS) + "".join(ratios))
    return "\n".join(lines)


def main(argv=None):
    from potemkin.pizza.train import embed_all, load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, nargs="+")
    parser.add_argument("--train", required=True, help="Pizzaiolo dataset directory that the model was trained on")
    parser.add_argument("--out", help="Directory for <checkpoint>_axioms.json with all TP, FP and FN")
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    ontology = load_ontology(args.train)
    data = preprocess(args.train, ontology, crop_size=args.crop_size)
    classes = [c for c, n in zip(data["classes"], data["labels"].sum(0).tolist()) if n]
    seen = set(data["role_pairs"][:, 1].tolist())
    roles = [r for i, r in enumerate(data["roles"]) if i in seen]
    bodies, skipped = definitions(ontology)
    labelled, dropped = label_candidates(ontology, candidates(classes, roles, bodies))
    print(f"{len(classes)} classes and {len(roles)} roles with examples. Not in ALC: definitions of {skipped}")
    print("Dropped as trivial:", dropped, flush=True)

    def report(name, result):
        print(f"\n{name}\n{table(result)}", flush=True)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            rows = {s: {k: v if isinstance(v, int) else [str(a) for a in v] for k, v in row.items()}
                    for s, row in result.items()}
            with open(os.path.join(args.out, f"{name}_axioms.json"), "w") as f:
                json.dump(dict(counts=counts(result), dropped=dropped, axioms=rows), f, indent=1,
                          ensure_ascii=False)

    report("training_labels", confusion(labelled, LabelInterpretation(data)))
    for path in args.checkpoint:
        model = load_checkpoint(path).to(args.device)
        points = embed_all(model, data, args.device).cpu()
        interpretation = RegionInterpretation(model.cpu().to_shape_model(), model.dim, model.encoder.bound, points)
        report(os.path.splitext(os.path.basename(path))[0], confusion(labelled, interpretation))


if __name__ == "__main__":
    main()
