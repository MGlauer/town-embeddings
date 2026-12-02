"""Helpers to evaluate whether an S-model adheres to the semantics of an ontology.

Whether an axiom holds is decided by :meth:`potemkin.alc.ShapeModel.satisfies`, i.e. by computing the
regions of both class expressions and checking containment. This module adds means to quantify *how far*
an axiom is from being satisfied, and an evaluation in finite interpretations for comparison.
"""

import typing

import numpy as np
import torch

from potemkin.alc import And, Atomic, Bottom, Concept, Exists, Forall, Not, Or, Top
from potemkin.towns.geometry import Town
from potemkin.towns.shape import Box


def names(c: Concept) -> typing.Set[str]:
    """Names of all concepts and roles in ``c``."""
    if isinstance(c, Atomic):
        return {c.name}
    if isinstance(c, Not):
        return names(c.concept)
    if isinstance(c, (And, Or)):
        return names(c.left) | names(c.right)
    if isinstance(c, (Exists, Forall)):
        return {c.role} | names(c.concept)
    return set()


def sample_town(town: Town, clip: Box, n: int, generator: torch.Generator = None, max_rounds: int = 50):
    """Up to ``n`` points that are uniformly distributed in ``town ∩ clip`` (fewer if its houses are almost
    completely covered by their cut-outs)."""
    houses = [(h, h.body.intersection(clip)) for h in town.houses]
    houses = [(h, b) for h, b in houses if bool(torch.all(b.lower < b.upper))]
    if not houses:
        return torch.zeros((0, clip.dim))
    lower = torch.stack([b.lower for _, b in houses])
    size = torch.stack([b.upper for _, b in houses]) - lower
    volumes = torch.prod(size.double(), dim=-1)
    found, count = [], 0
    for _ in range(max_rounds):
        k = torch.multinomial(volumes, max(n, 256), replacement=True, generator=generator)
        points = lower[k] + torch.rand((len(k), clip.dim), generator=generator) * size[k]
        member = torch.stack([h.contains_points(points) for h, _ in houses])
        # Points in the overlap of m houses are proposed m times as often.
        accept = member[k, torch.arange(len(k))].bool() & (
            torch.rand(len(k), generator=generator) * member.sum(dim=0) < 1)
        found.append(points[accept])
        count += int(accept.sum())
        if count >= n:
            break
    return torch.cat(found)[:n]


class FiniteSemantics:
    """Evaluate concepts in a finite interpretation, e.g. the predictions for the objects of some scenes.

    :param concepts: for every concept name, a Boolean vector over all objects
    :param roles: for every role name, two index vectors (subjects, objects)
    """

    def __init__(self, concepts: typing.Mapping[str, np.ndarray],
                 roles: typing.Mapping[str, typing.Tuple[np.ndarray, np.ndarray]]):
        self.concepts, self.roles = concepts, roles
        self.size = len(next(iter(concepts.values())))

    def member(self, concept: Concept) -> np.ndarray:
        if isinstance(concept, (Top, Bottom)):
            return np.full(self.size, isinstance(concept, Top))
        if isinstance(concept, Atomic):
            return self.concepts[concept.name]
        if isinstance(concept, Not):
            return ~self.member(concept.concept)
        if isinstance(concept, And):
            return self.member(concept.left) & self.member(concept.right)
        if isinstance(concept, Or):
            return self.member(concept.left) | self.member(concept.right)
        if isinstance(concept, Forall):
            return ~self.member(Exists(concept.role, Not(concept.concept)))
        if isinstance(concept, Exists):
            subjects, objects = self.roles[concept.role]
            result = np.zeros(self.size, dtype=bool)
            result[subjects[self.member(concept.concept)[objects]]] = True
            return result
        raise TypeError(f"Unknown concept: {concept!r}")
