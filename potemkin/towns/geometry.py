"""Perforated regions (houses) and composite regions (towns).

Terminology of the paper and the corresponding names in the code:

=======================  ==========  =========================
paper                    code        notation in the paper
=======================  ==========  =========================
sheet region             ``body``    B_H
cut-out                  ``cutouts`` W_H (set of cut-outs)
perforated region        ``House``   H = (B_H, W_H)
composite region         ``Town``    T (finite set of houses)
=======================  ==========  =========================

A point lies in a house iff it lies in its body but in none of its cut-outs.
A point lies in a town iff it lies in at least one of its houses.
"""

import typing
from typing import FrozenSet, Iterable

import numpy as np
import shapely
import torch
from matplotlib import pyplot as plt

from potemkin.towns.shape import Shape, Box


class House:
    """An S-perforated region ``(B_H, W_H)``."""

    body: Shape
    cutouts: FrozenSet[Shape]

    def __init__(self, body: Shape, cutouts: Iterable[Shape] = ()):
        self.body = body
        self.cutouts = frozenset(cutouts)

    # Backwards compatible aliases for the preliminary implementation
    @property
    def frame(self) -> Shape:
        return self.body

    @property
    def windows(self) -> FrozenSet[Shape]:
        return self.cutouts

    # ------------------------------------------------------------------ #
    # Boolean operations
    # ------------------------------------------------------------------ #
    def __and__(self, other: "House") -> "House":
        """Intersection: intersect the bodies, pool the cut-outs."""
        return House(self.body.intersection(other.body), self.cutouts | other.cutouts)

    def complement(self, domain: Shape) -> "Town":
        """Complement over the domain ``Δ``:

        ``{(Δ, {B_H})} ∪ {(B_H ∩ w, ∅) | w ∈ W_H}``
        """
        houses = [House(domain, {self.body})]
        houses += [House(self.body.intersection(w)) for w in self.cutouts]
        return Town(houses).simplify()

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def contains_points(self, points: torch.Tensor) -> torch.Tensor:
        containment = self.body.contains_points(points)
        for w in self.cutouts:
            containment = containment * (1 - w.contains_points(points))
        return containment

    def detailed_containment(self, points: torch.Tensor):
        body_containment = self.body.contains_points(points)
        if self.cutouts:
            cutout_containment = torch.stack([w.contains_points(points) for w in self.cutouts], dim=0)
        else:
            cutout_containment = torch.zeros((0,) + body_containment.shape)
        return dict(body_containment=body_containment, cutout_containments=cutout_containment)

    def is_empty(self) -> bool:
        """Exact: a house is empty iff its body is covered by its cut-outs."""
        return self.body.is_covered_by(self.cutouts)

    def simplify(self) -> "House":
        """Remove cut-outs that do not intersect the body (semantics-preserving)."""
        return House(self.body, {w for w in self.cutouts if not self.body.intersection(w).is_empty()})

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    def __eq__(self, other):
        return isinstance(other, House) and self.body == other.body and self.cutouts == other.cutouts

    def __hash__(self):
        return hash((self.body, self.cutouts))

    def __repr__(self):
        return f"House(body={self.body!r}, cutouts={set(self.cutouts)!r})"

    def get_patch(self, clip: typing.Optional[Shape] = None) -> shapely.Geometry:
        shape = self.body.get_patch(clip)
        for w in self.cutouts:
            shape = shapely.difference(shape, w.get_patch(clip))
        return shape

    def render(self, ax: plt.Axes, color, clip: typing.Optional[Shape] = None, **style):
        _fill(ax, self.get_patch(clip), color, **style)


class Town:
    """An S-composite region: a finite set of houses."""

    houses: FrozenSet[House]

    def __init__(self, houses: Iterable[House] = ()):
        self.houses = frozenset(houses)
        self.color = list(np.random.choice(range(256), size=3) / 255)

    @classmethod
    def top(cls, domain: Shape) -> "Town":
        """``{(Δ, ∅)}``"""
        return cls([House(domain)])

    @classmethod
    def bottom(cls) -> "Town":
        """``∅``"""
        return cls()

    # ------------------------------------------------------------------ #
    # Boolean operations
    # ------------------------------------------------------------------ #
    def __and__(self, other: "Town") -> "Town":
        """Conjunction: pairwise intersection of houses."""
        return Town(a & b for a in self.houses for b in other.houses).simplify()

    def __or__(self, other: "Town") -> "Town":
        """Disjunction: union of the sets of houses."""
        return Town(self.houses | other.houses)

    def complement(self, domain: Shape) -> "Town":
        """Conjunction of the complements of all houses (``top`` for the empty town)."""
        result = Town.top(domain)
        for house in self.houses:
            result = result & house.complement(domain)
        return result

    # ------------------------------------------------------------------ #
    # Queries
    # ------------------------------------------------------------------ #
    def contains_points(self, points: torch.Tensor) -> torch.Tensor:
        if not self.houses:
            return torch.zeros(points.shape[:-1], device=points.device)
        return torch.max(torch.stack([h.contains_points(points) for h in self.houses], dim=0), dim=0)[0]

    def is_empty(self) -> bool:
        return all(h.is_empty() for h in self.houses)

    def contains(self, other: "Town", domain: Shape) -> bool:
        """``other ≤ self``: every point of ``other`` (in ``domain``) is a point of ``self``."""
        return (other & Town.top(domain) & self.complement(domain)).is_empty()

    def equivalent(self, other: "Town", domain: Shape) -> bool:
        return self.contains(other, domain) and other.contains(self, domain)

    def simplify(self) -> "Town":
        """Drop empty houses and irrelevant cut-outs (semantics-preserving)."""
        return Town(h.simplify() for h in self.houses if not h.is_empty())

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    def __eq__(self, other):
        return isinstance(other, Town) and self.houses == other.houses

    def __hash__(self):
        return hash(self.houses)

    def __len__(self):
        return len(self.houses)

    def __iter__(self):
        return iter(self.houses)

    def __repr__(self):
        return "Town({" + ", ".join(repr(h) for h in self.houses) + "})"

    def get_patch(self, clip: typing.Optional[Shape] = None) -> shapely.Geometry:
        return shapely.union_all([h.get_patch(clip) for h in self.houses])

    def render(self, ax: plt.Axes, color=None, clip: typing.Optional[Shape] = None, **style):
        _fill(ax, self.get_patch(clip), self.color if color is None else color, **style)


def _fill(ax: plt.Axes, shape: shapely.Geometry, color, alpha=0.1, edgecolor="k", **kwargs):
    """Draw a (multi-)polygon, holes included."""
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    if shape is None or shapely.is_empty(shape):
        return
    geoms = shape.geoms if hasattr(shape, "geoms") else [shape]
    for geom in geoms:
        if not isinstance(geom, shapely.Polygon) or geom.is_empty:
            continue
        vertices, codes = [], []
        for ring in [geom.exterior, *geom.interiors]:
            coords = np.asarray(ring.coords)
            vertices.extend(coords)
            codes.extend([Path.MOVETO] + [Path.LINETO] * (len(coords) - 2) + [Path.CLOSEPOLY])
        patch = PathPatch(Path(np.asarray(vertices), codes), facecolor=color, edgecolor=edgecolor, alpha=alpha,
                          **kwargs)
        ax.add_patch(patch)
