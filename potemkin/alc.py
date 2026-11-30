"""ALC syntax and its interpretation in S-models (Section 3 of the paper).

Example::

    A, B, r = Atomic("A"), Atomic("B"), "r"
    model = ShapeModel(concept_domain, role_domain,
                       concepts={"A": ..., "B": ...},
                       roles={"r": Role(...)},
                       individuals={"a": torch.tensor([...])})
    model.satisfies(Subsumption(A & B, Exists(r, A)))
"""

import dataclasses
import typing

import torch

from potemkin.towns.geometry import House, Town
from potemkin.towns.roles import Role
from potemkin.towns.shape import Box, Shape


# ---------------------------------------------------------------------- #
# Concepts
# ---------------------------------------------------------------------- #
class Concept:
    def __and__(self, other: "Concept") -> "Concept":
        return And(self, other)

    def __or__(self, other: "Concept") -> "Concept":
        return Or(self, other)

    def __invert__(self) -> "Concept":
        return Not(self)


@dataclasses.dataclass(frozen=True)
class Top(Concept):
    pass


@dataclasses.dataclass(frozen=True)
class Bottom(Concept):
    pass


@dataclasses.dataclass(frozen=True)
class Atomic(Concept):
    name: str


@dataclasses.dataclass(frozen=True)
class Not(Concept):
    concept: Concept


@dataclasses.dataclass(frozen=True)
class And(Concept):
    left: Concept
    right: Concept


@dataclasses.dataclass(frozen=True)
class Or(Concept):
    left: Concept
    right: Concept


@dataclasses.dataclass(frozen=True)
class Exists(Concept):
    role: str
    concept: Concept


@dataclasses.dataclass(frozen=True)
class Forall(Concept):
    role: str
    concept: Concept


# ---------------------------------------------------------------------- #
# Axioms
# ---------------------------------------------------------------------- #
class Axiom:
    pass


@dataclasses.dataclass(frozen=True)
class Subsumption(Axiom):
    sub: Concept
    sup: Concept


@dataclasses.dataclass(frozen=True)
class Equivalence(Axiom):
    left: Concept
    right: Concept


@dataclasses.dataclass(frozen=True)
class ConceptAssertion(Axiom):
    concept: Concept
    individual: str


@dataclasses.dataclass(frozen=True)
class RoleAssertion(Axiom):
    role: str
    subject: str
    object: str


# ---------------------------------------------------------------------- #
# S-models
# ---------------------------------------------------------------------- #
class ShapeModel:
    """An S-model ``I_S = (Δ^C, Δ^R, int)``.

    :param concept_domain: ``Δ^C``, a shape containing all other concept shapes.
    :param role_domain: ``Δ^R``, a shape containing all other relation shapes.
    :param concepts: interpretation of concept names as composite regions.
    :param roles: interpretation of role names.
    :param individuals: interpretation of individual names as points in ``Δ^C``.
    """

    def __init__(
        self,
        concept_domain: Shape,
        role_domain: Shape,
        concepts: typing.Mapping[str, Town],
        roles: typing.Mapping[str, Role] = None,
        individuals: typing.Mapping[str, torch.Tensor] = None,
    ):
        self.concept_domain = concept_domain
        self.role_domain = role_domain
        self.concepts = dict(concepts)
        self.roles = dict(roles or {})
        self.individuals = {k: torch.as_tensor(v, dtype=torch.float) for k, v in (individuals or {}).items()}
        self._cache = {}

    @property
    def top(self) -> Town:
        return Town.top(self.concept_domain)

    def interpret(self, concept: Concept) -> Town:
        if concept not in self._cache:
            self._cache[concept] = self._interpret(concept)
        return self._cache[concept]

    def _interpret(self, concept: Concept) -> Town:
        dom = self.concept_domain
        if isinstance(concept, Top):
            return self.top
        if isinstance(concept, Bottom):
            return Town.bottom()
        if isinstance(concept, Atomic):
            return self.concepts[concept.name]
        if isinstance(concept, Not):
            return self.interpret(concept.concept).complement(dom)
        if isinstance(concept, And):
            return self.interpret(concept.left) & self.interpret(concept.right)
        if isinstance(concept, Or):
            return self.interpret(concept.left) | self.interpret(concept.right)
        if isinstance(concept, Exists):
            return self.roles[concept.role].exists(self.interpret(concept.concept), dom)
        if isinstance(concept, Forall):
            return self.roles[concept.role].forall(self.interpret(concept.concept), dom)
        raise TypeError(f"Unknown concept: {concept!r}")

    def individual(self, name: str) -> torch.Tensor:
        return self.individuals[name]

    def satisfies(self, axiom: Axiom) -> bool:
        dom = self.concept_domain
        if isinstance(axiom, Subsumption):
            return self.interpret(axiom.sup).contains(self.interpret(axiom.sub), dom)
        if isinstance(axiom, Equivalence):
            return self.interpret(axiom.left).equivalent(self.interpret(axiom.right), dom)
        if isinstance(axiom, ConceptAssertion):
            point = self.individual(axiom.individual)
            return bool(self.interpret(axiom.concept).contains_points(point.unsqueeze(0))[0])
        if isinstance(axiom, RoleAssertion):
            role = self.roles[axiom.role]
            obj = Town([House(Box.point(self.individual(axiom.object)))])
            region = role.exists(obj, dom)
            return bool(region.contains_points(self.individual(axiom.subject).unsqueeze(0))[0])
        raise TypeError(f"Unknown axiom: {axiom!r}")

    def satisfies_all(self, axioms: typing.Iterable[Axiom]) -> bool:
        return all(self.satisfies(a) for a in axioms)
