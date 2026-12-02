r"""Geometric evaluation of learned axioms: TP, FP and FN per shape, and degrees of violation.

Usage::

    python -m potemkin.pizza.geometric --checkpoint model.pt --train data/pizza/train --out results/

Only the regions of the model are used (with the semantics of the paper, over all of R^n), no objects. The
candidates and the entailments are those of :mod:`potemkin.pizza.axioms`. The degree of violation is

    d(A ⊑ B) = 1 - V(A ⊓ B) / V(A)

All volumes are calculated exactly from the boxes (up to floating-point rounding), nothing is sampled. A region is
written as a signed sum of boxes (inclusion-exclusion, see :func:`signed`): a house is ``body · ∏ (1 - cut-out)``,
a union ``f + g - f·g``, and the product of two boxes is their intersection. Equal boxes are merged. This is done
once per region. Then, the volume of a conjunction is a sum over pairs of boxes. If there are too many terms, or
if rounding errors could matter since the signs alternate, the boxes are split instead (:func:`split_volume`).
Special cases:

* ``A ⊓ B ⊑ ⊥``: the maximum of ``d(A ⊑ ¬B)`` and ``d(B ⊑ ¬A)``
* ``⊤ ⊑ ∀r.A``: ``V(⊤)`` is infinite, so this is the degree of the equivalent ``∃r⁻.⊤ ⊑ A``
* ``r ⊑ s``: the volumes of ``Ω^r`` and ``Ω^s`` (for inverse roles with exchanged coordinates)

Whether an axiom holds is decided by an exact check whether ``A ⊓ ¬B`` is empty, which only compares coordinates.
Axioms for which this takes too long are *undecided*. They are neither TP nor FP nor FN. If only the calculation
of a volume takes too long, the degree is missing (``not computed``). It is never replaced by an estimate. As in the
paper, containment refers to all points, i.e. a single point of ``A ⊓ ¬B`` violates an axiom. Hence, the degree of a
violated axiom can be zero (e.g. if only a common face of two boxes violates it).
"""

import argparse
import fractions
import json
import multiprocessing
import os
import pickle
import statistics
import time
import typing

import numpy as np

from potemkin.alc import And, Atomic, Bottom, Concept, Exists, Forall, Not, Or, Top
from potemkin.pizza.axioms import Candidate, candidates, definitions, label_candidates, show
from potemkin.pizza.data import load_ontology, preprocess


class Undecided(Exception):
    pass


class Clock:
    """Raises :class:`Undecided` if the time is up."""
    end = float("inf")

    @classmethod
    def start(cls, seconds):
        cls.end = time.monotonic() + seconds

    @classmethod
    def check(cls):
        if time.monotonic() > cls.end:
            raise Undecided()


# ---------------------------------------------------------------------- #
# Exact operations. A house is a tuple of arrays: lower and upper corner of the body, and (cut-outs x dimensions)
# lower and upper corners of the cut-outs. A town is a list of houses. Only coordinates are compared, i.e. there
# are no rounding errors.
# ---------------------------------------------------------------------- #
def covered(lo, hi, cl, ch) -> bool:
    """Is every point of the closed box in one of the closed cut-outs?

    The rest of the box is open relative to the box. So, if it is not empty, it has a positive volume within the
    dimensions in which the box is not flat. Only these dimensions need to be considered, with the cut-outs that
    contain the coordinates of the box in all others."""
    if not (lo <= hi).all():
        return True
    flat = lo == hi
    if flat.any():
        keep = ((cl[:, flat] <= lo[flat]) & (hi[flat] <= ch[:, flat])).all(axis=1)
        lo, hi, cl, ch = lo[~flat], hi[~flat], cl[keep][:, ~flat], ch[keep][:, ~flat]
        if not len(lo):
            return bool(keep.any())
    stack = [(lo, hi, cl, ch)]
    while stack:
        Clock.check()
        lo, hi, cl, ch = stack.pop()
        l, h = np.maximum(cl, lo), np.minimum(ch, hi)
        keep = (l < h).all(axis=1)
        if not keep.any():
            return False
        l, h = l[keep], h[keep]
        if ((l == lo) & (h == hi)).all(axis=1).any():
            continue
        # Split the box at the faces of the largest cut-out. Unbounded dimensions only count if they are covered.
        with np.errstate(invalid="ignore"):
            share = np.where((l == lo) & (h == hi), 1.0, np.where(np.isfinite(hi - lo), (h - l) / (hi - lo), 1e-3))
        i = share.prod(axis=1).argmax()
        cut_l, cut_h = l[i], h[i]
        l, h = np.delete(l, i, axis=0), np.delete(h, i, axis=0)
        lo, hi = lo.copy(), hi.copy()
        for d in range(len(lo)):
            if lo[d] < cut_l[d]:
                upper = hi.copy()
                upper[d] = cut_l[d]
                stack.append((lo.copy(), upper, l, h))
                lo[d] = cut_l[d]
            if cut_h[d] < hi[d]:
                lower = lo.copy()
                lower[d] = cut_h[d]
                stack.append((lower, hi.copy(), l, h))
                hi[d] = cut_h[d]
    return True


def uncovered(lo, hi, cl, ch) -> float:
    """Volume of the bounded box without the cut-outs.

    As in Chan's algorithm for Klee's measure problem, cut-outs that span the box in all dimensions but one (slabs)
    are removed by shortening this dimension. If others are left, the box is split at one of their faces. All terms
    of the sum are non-negative, so nothing cancels out."""
    total, stack = 0.0, [(lo, hi, cl, ch)]
    while stack:
        Clock.check()
        lo, hi, cl, ch = stack.pop()
        while True:
            if not (lo < hi).all():
                break
            l, h = np.maximum(cl, lo), np.minimum(ch, hi)
            keep = (l < h).all(axis=1)
            l, h = l[keep], h[keep]
            if not len(l):
                total += float(np.prod(hi - lo))
                break
            partial = (lo < l) | (h < hi)
            count = partial.sum(axis=1)
            if not count.all():
                break  # covered
            slabs = count == 1
            if slabs.any():
                lo, hi = lo.copy(), hi.copy()
                cl, ch = l[~slabs], h[~slabs]
                dims = partial[slabs].argmax(axis=1)
                for d in np.unique(dims):
                    rows = dims == d
                    # The gaps between the slabs, and the length of the gaps below a coordinate
                    start, end, gaps = l[slabs][rows, d], h[slabs][rows, d], []
                    position = lo[d]
                    for i in start.argsort():
                        if start[i] > position:
                            gaps.append((position, start[i]))
                        position = max(position, end[i])
                    if position < hi[d]:
                        gaps.append((position, hi[d]))

                    def below(x):
                        result = np.zeros_like(x)
                        for a, b in gaps:
                            result = result + np.maximum(np.minimum(x, b) - a, 0)
                        return result

                    cl[:, d], ch[:, d] = below(cl[:, d]), below(ch[:, d])
                    lo[d], hi[d] = 0.0, below(hi[d:d + 1])[0]
                continue
            if len(l) == 1:  # the parts of the box around a single cut-out
                size, inner = hi - lo, h[0] - l[0]
                rest = (l[0] - lo) + (hi - h[0])
                total += sum(float(np.prod(inner[:d]) * rest[d] * np.prod(size[d + 1:])) for d in range(len(lo))
                             if partial[0, d])
                break
            # Split at the median face of the dimension with most faces
            faces = (lo < l).sum(axis=0) + (h < hi).sum(axis=0)
            d = faces.argmax()
            values = np.sort(np.concatenate((l[:, d][lo[d] < l[:, d]], h[:, d][h[:, d] < hi[d]])))
            middle = values[len(values) // 2]
            upper, lower = lo.copy(), hi.copy()
            lower[d] = upper[d] = middle
            stack.append((upper, hi, l, h))
            hi, cl, ch = lower, l, h
    return total


def split_volume(n, positive, negative) -> float:
    """Volume of the intersection of the ``positive`` towns (at least one is bounded) without the ``negative``."""
    positive = sorted(positive, key=len)

    def outside(lo, hi, cl, ch, houses):
        for i, (body_l, body_h, window_l, window_h) in enumerate(houses):
            l, h = np.maximum(body_l, lo), np.minimum(body_h, hi)
            if not (l < h).all():
                continue
            rest, result = houses[i + 1:], 0.0
            if len(window_l):
                keep = (np.maximum(window_l, l) < np.minimum(window_h, h)).all(axis=1)
                window_l, window_h = window_l[keep], window_h[keep]
                for k in range(len(window_l)):  # in this cut-out of the house, but not in an earlier one
                    result += outside(np.maximum(l, window_l[k]), np.minimum(h, window_h[k]),
                                      np.concatenate((cl, window_l[:k])), np.concatenate((ch, window_h[:k])), rest)
            cl, ch = np.concatenate((cl, body_l[None])), np.concatenate((ch, body_h[None]))
            if result or len(window_l):
                return result + outside(lo, hi, cl, ch, rest)
        return uncovered(lo, hi, cl, ch)

    def search(k, lo, hi, cl, ch, houses):
        Clock.check()
        if k == len(positive):
            return outside(lo, hi, cl, ch, houses)
        total = 0.0
        for i, (lo2, hi2, cl2, ch2) in enumerate(positive[k]):  # not in an earlier house of the same town
            l, h = np.maximum(lo, lo2), np.minimum(hi, hi2)
            if (l < h).all():
                total += search(k + 1, l, h, np.concatenate((cl, cl2)), np.concatenate((ch, ch2)),
                                houses + positive[k][:i])
        return total

    return search(0, *whole(n)[0], [house for town in negative for house in town])


def _house(lo, hi, cl, ch):
    """Without cut-outs that do not intersect the body; ``None`` if it is empty."""
    if not (lo <= hi).all():
        return None
    keep = (np.maximum(cl, lo) <= np.minimum(ch, hi)).all(axis=1)
    cl, ch = cl[keep], ch[keep]
    return None if len(cl) and covered(lo, hi, cl, ch) else (lo, hi, cl, ch)


def intersect(first, second):
    result = []
    for lo, hi, cl, ch in first:
        for lo2, hi2, cl2, ch2 in second:
            house = _house(np.maximum(lo, lo2), np.minimum(hi, hi2), np.concatenate((cl, cl2)),
                           np.concatenate((ch, ch2)))
            if house is not None:
                result.append(house)
    return result


def whole(n):
    return [(np.full(n, -np.inf), np.full(n, np.inf), np.zeros((0, n)), np.zeros((0, n)))]


def complement(town, n):
    result = whole(n)
    for lo, hi, cl, ch in town:
        outside = [(np.full(n, -np.inf), np.full(n, np.inf), lo[None], hi[None])]
        outside += [(np.maximum(lo, l), np.minimum(hi, h), np.zeros((0, n)), np.zeros((0, n)))
                    for l, h in zip(cl, ch)]
        result = intersect(result, outside)
    return result


def image(town, n):
    """Projection of a town in R^2n to the first n coordinates, as in :func:`potemkin.towns.roles.image_house`:
    only cut-outs that remove whole fibres are kept."""
    result = []
    for lo, hi, cl, ch in town:
        keep = ((cl[:, n:] <= lo[n:]) & (hi[n:] <= ch[:, n:])).all(axis=1)
        house = _house(lo[:n], hi[:n], cl[keep][:, :n], ch[keep][:, :n])
        if house is not None:
            result.append(house)
    return without_redundant(result)


def without_redundant(town):
    """Remove houses that are contained in the body of another house without cut-outs. Projections of different
    houses are often equal."""
    result = []
    for house in sorted(town, key=lambda h: len(h[2])):
        if not any(not len(other[2]) and (other[0] <= house[0]).all() and (house[1] <= other[1]).all()
                   for other in result):
            result = [other for other in result if len(house[2]) or
                      not ((house[0] <= other[0]).all() and (other[1] <= house[1]).all())]
            result.append(house)
    return result


def swap(town, n):
    order = np.r_[n:2 * n, :n]
    return [(lo[order], hi[order], cl[:, order], ch[:, order]) for lo, hi, cl, ch in town]


def empty(n, positive, negative) -> bool:
    """Is the intersection of the ``positive`` towns without the ``negative`` towns empty?

    Depth-first search for a non-empty part, i.e. no complements or intersections of whole towns are computed."""
    positive = sorted(positive, key=len)
    houses = [house for town in negative for house in town]

    def outside(lo, hi, cl, ch, houses):
        houses = [h for h in houses if (np.maximum(h[0], lo) <= np.minimum(h[1], hi)).all()]
        if not covered(lo, hi, np.concatenate([cl] + [h[0][None] for h in houses]),
                       np.concatenate([ch] + [h[1][None] for h in houses])):
            return True  # some point is outside of all bodies
        for i, (body_l, body_h, window_l, window_h) in enumerate(houses):  # or inside of a cut-out
            for l, h in zip(window_l, window_h):
                l, h = np.maximum(np.maximum(l, body_l), lo), np.minimum(np.minimum(h, body_h), hi)
                if (l <= h).all() and outside(l, h, cl, ch, houses[:i] + houses[i + 1:]):
                    return True
        return False

    def search(k, lo, hi, cl, ch):
        Clock.check()
        if k == len(positive):
            return outside(lo, hi, cl, ch, houses)
        for lo2, hi2, cl2, ch2 in positive[k]:
            l, h = np.maximum(lo, lo2), np.minimum(hi, hi2)
            if (l <= h).all() and search(k + 1, l, h, np.concatenate((cl, cl2)), np.concatenate((ch, ch2))):
                return True
        return False

    return not search(0, *whole(n)[0])


class TooManyTerms(Exception):
    pass


MAX_TERMS = 1_000_000
ROUNDING = 1e-14  # generous bound for the relative rounding error of a term
TOLERANCE = 1e-9  # maximal absolute rounding error of a degree


def _merge(lo, hi, sign):
    """Add the signs of equal boxes."""
    if len(sign) < 2:
        return lo, hi, sign
    boxes = np.ascontiguousarray(np.c_[lo, hi])
    _, first, index = np.unique(boxes.view(np.dtype((np.void, boxes.dtype.itemsize * boxes.shape[1]))).ravel(),
                                return_index=True, return_inverse=True)
    total = np.bincount(index.ravel(), weights=sign)
    keep = total != 0
    return lo[first[keep]], hi[first[keep]], total[keep]


def _product(f, g):
    """Product of two signed sums of boxes."""
    if len(f[2]) > len(g[2]):
        f, g = g, f
    parts, count = [], 0
    for lo, hi, sign in zip(*f):
        Clock.check()
        l, h = np.maximum(lo, g[0]), np.minimum(hi, g[1])
        keep = (l < h).all(axis=1)
        parts.append((l[keep], h[keep], sign * g[2][keep]))
        count += len(parts[-1][2])
        if count > 4 * MAX_TERMS:
            raise TooManyTerms()
    result = _merge(*[np.concatenate(x) for x in zip(*parts)]) if parts else f
    if len(result[2]) > MAX_TERMS:
        raise TooManyTerms()
    return result


def _add(f, g, factor=1.0):
    return _merge(np.concatenate((f[0], g[0])), np.concatenate((f[1], g[1])), np.concatenate((f[2], factor * g[2])))


def signed(town, n):
    """The indicator function of a town as a signed sum of boxes: lower and upper corners, and signs (which are
    other integers if equal boxes were merged)."""
    result = np.zeros((0, n)), np.zeros((0, n)), np.zeros(0)
    for lo, hi, cl, ch in town:
        house = lo[None], hi[None], np.ones(1)
        for l, h in zip(cl, ch):
            house = _add(house, _product(house, (l[None], h[None], np.ones(1))), -1.0)
        result = _add(_add(result, house), _product(result, house), -1.0)
    return result


def signed_volume(f, g=None):
    """Volume of (the product of) signed sums of boxes, and a bound for its rounding error."""
    if g is None:
        terms = f[2] * np.prod(f[1] - f[0], axis=1)
        return float(terms.sum()), ROUNDING * float(np.abs(terms).sum())
    if len(f[2]) > len(g[2]):
        f, g = g, f
    total = error = 0.0
    for lo, hi, sign in zip(*f):
        Clock.check()
        size = np.minimum(hi, g[1]) - np.maximum(lo, g[0])
        terms = sign * g[2] * np.prod(np.maximum(size, 0), axis=1)
        total, error = total + float(terms.sum()), error + float(np.abs(terms).sum())
    return total, ROUNDING * error


_signed: dict = {}


def _key(town):
    return tuple(x.tobytes() for house in town for x in house)


def _signed_town(town, n):
    """:func:`signed` with a cache, where ``None`` means that there are too many terms."""
    key = _key(town)
    if key not in _signed:
        try:
            _signed[key] = signed(town, n)
        except TooManyTerms:
            _signed[key] = None
    if _signed[key] is None:
        raise TooManyTerms()
    return _signed[key]


def volume(n, positive, negative, scale=None) -> typing.Tuple[float, float]:
    """Volume of the intersection of the ``positive`` towns (at least one is bounded) without the ``negative``, and
    a bound for its rounding error. This is at most ``TOLERANCE`` times ``scale`` (default: the volume)."""
    try:
        if not all(positive):
            return 0.0, 0.0
        factors = sorted((_signed_town(t, n) for t in positive), key=lambda f: len(f[2]))
        others = [_signed_town(t, n) for t in negative if t]
        result = factors[0]
        for f in factors[1:] if others else factors[1:-1]:
            result = _product(result, f)
        for f in others:
            result = _add(result, _product(result, f), -1.0)
        value, error = signed_volume(result, factors[-1] if len(factors) > 1 and not others else None)
        if error <= TOLERANCE * (value if scale is None else scale):
            return max(value, 0.0), error
    except TooManyTerms:
        pass
    value = split_volume(n, positive, negative)
    return value, ROUNDING * value


# ---------------------------------------------------------------------- #
# Interpretation
# ---------------------------------------------------------------------- #
class Geometry:
    """The regions of a :class:`potemkin.pizza.model.PizzaTownModel`."""

    def __init__(self, model):
        self.n = model.dim
        self.concepts = dict(zip(model.classes, self._towns(model.concepts)))
        self.roles = dict(zip(model.roles, self._towns(model.relations)))
        self._cache = {}

    @staticmethod
    def _towns(net):
        frames = net.town_frame_tensor.detach().cpu().double().numpy()
        windows = net.town_windows_tensor.detach().cpu().double().numpy()
        house_active, window_active = net.house_active.cpu().numpy(), net.window_active.cpu().numpy()
        result = []
        for c in range(len(frames)):
            town = [_house(frames[c, h].min(axis=0), frames[c, h].max(axis=0),
                           windows[c, h][window_active[c, h]].min(axis=1),
                           windows[c, h][window_active[c, h]].max(axis=1))
                    for h in range(frames.shape[1]) if house_active[c, h]]
            result.append([house for house in town if house is not None])
        return result

    def omega(self, role):
        name, inverted = role
        return swap(self.roles[name], self.n) if inverted else self.roles[name]

    def projection(self, role):
        """``∃r.⊤`` for a role ``(name, inverted)``."""
        return image(self.omega(role), self.n)

    def town(self, c: Concept):
        if c not in self._cache:
            self._cache[c] = self._town(c)
        return self._cache[c]

    def _town(self, c):
        n = self.n
        if isinstance(c, Top):
            return whole(n)
        if isinstance(c, Bottom):
            return []
        if isinstance(c, Atomic):
            return self.concepts[c.name]
        if isinstance(c, Not):
            return complement(self.town(c.concept), n)
        if isinstance(c, And):
            return intersect(self.town(c.left), self.town(c.right))
        if isinstance(c, Or):
            return self.town(c.left) + self.town(c.right)
        if isinstance(c, Forall):
            return complement(self.town(Exists(c.role, Not(c.concept))), n)
        free = np.full(n, np.inf)
        preimage = [(np.r_[-free, lo], np.r_[free, hi], np.c_[np.full_like(cl, -np.inf), cl],
                     np.c_[np.full_like(ch, np.inf), ch]) for lo, hi, cl, ch in self.town(c.concept)]
        return image(intersect(preimage, self.roles[c.role]), n)

    def literals(self, c: Concept, negated=False):
        """``c`` (or ``¬c``) as a conjunction of concepts and negated concepts."""
        if isinstance(c, Not):
            return self.literals(c.concept, not negated)
        if isinstance(c, Forall):
            return self.literals(Exists(c.role, Not(c.concept)), not negated)
        if (Or if negated else And) is type(c):
            first, second = self.literals(c.left, negated), self.literals(c.right, negated)
            return first[0] + second[0], first[1] + second[1]
        return ([], [c]) if negated else ([c], [])

    def is_empty(self, *conjuncts: typing.Tuple[Concept, bool]) -> bool:
        """Exact emptiness of the conjunction of the concepts (negated if the second component is true)."""
        literals = [self.literals(c, negated) for c, negated in conjuncts]
        return empty(self.n, [self.town(c) for l in literals for c in l[0]],
                     [self.town(c) for l in literals for c in l[1]])

    def signed(self, c: Concept):
        """``c`` as a signed sum of boxes, without computing the houses of the conjunction."""
        positive, negative = [[self.town(p) for p in part if not isinstance(p, Top)] for part in self.literals(c)]
        if not all(positive):
            return signed([], self.n)
        result, *factors = sorted((_signed_town(t, self.n) for t in positive), key=lambda f: len(f[2]))
        for f in factors:
            result = _product(result, f)
        for f in sorted((_signed_town(t, self.n) for t in negative if t), key=lambda f: len(f[2])):
            result = _add(result, _product(result, f), -1.0)
        return result

    def volume(self, *conjuncts: typing.Tuple[Concept, bool], scale=None) -> typing.Tuple[float, float]:
        """Exact volume of the same region as in :meth:`is_empty`, and a bound for the rounding error."""
        literals = [self.literals(c, negated) for c, negated in conjuncts]
        return volume(self.n, [self.town(c) for l in literals for c in l[0] if not isinstance(c, Top)],
                      [self.town(c) for l in literals for c in l[1]], scale)


# ---------------------------------------------------------------------- #
# Degrees and exact checks
# ---------------------------------------------------------------------- #
_geometry: Geometry = None
_limits = (30.0, 120.0)
_volumes: dict = {}
_conjunctions: dict = {}  # signed sums of compound left-hand sides


def _left_hand_sides(a: Candidate) -> list:
    """The regions whose volume is the denominator of a degree."""
    if a.lhs == Top():
        return [("projection", a.rhs.role, True)]
    return [a.lhs, a.rhs.concept] if a.shape == "A ⊓ B ⊑ ⊥" else [a.lhs]


def _signed_item(item):
    key, (town, n) = item
    Clock.start(_limits[1])
    try:
        return key, signed(town, n)
    except (TooManyTerms, Undecided, MemoryError):
        return key, None


def _conjunction_item(lhs):
    start = time.monotonic()
    Clock.start(_limits[1])
    try:
        return lhs, _geometry.signed(lhs), time.monotonic() - start
    except (TooManyTerms, Undecided, MemoryError):
        return lhs, None, time.monotonic() - start


def _volume(lhs):
    g = _geometry
    Clock.start(_limits[1])
    try:
        if lhs in _conjunctions:
            value, error = signed_volume(_conjunctions[lhs])
            if error <= TOLERANCE * value or not len(_conjunctions[lhs][2]):
                return lhs, (value, error)
        if isinstance(lhs, Concept):
            return lhs, g.volume((lhs, False))
        if len(lhs) == 3:
            return lhs, volume(g.n, [g.projection(lhs[1:])], [])
        return lhs, volume(2 * g.n, [g.omega(lhs)], [])
    except (Undecided, RecursionError, MemoryError):
        return lhs, None


def _degree(a: Candidate) -> typing.Optional[float]:
    """Only volumes of intersections are needed, compound right-hand sides are not negated."""
    g = _geometry
    total = [_volumes[lhs] for lhs in _left_hand_sides(a)]
    if any(v is None or v[0] <= 0 for v in total):
        return None
    total = min(v[0] for v in total)
    if a.on_roles:
        return max(0.0, 1 - volume(2 * g.n, [g.omega(a.lhs), g.omega(a.rhs)], [], total)[0] / total)
    if a.lhs == Top():
        return max(0.0, 1 - volume(g.n, [g.projection((a.rhs.role, True)), g.town(a.rhs.concept)], [],
                                   total)[0] / total)
    if a.lhs in _conjunctions and isinstance(a.rhs, Atomic):
        value, error = signed_volume(_conjunctions[a.lhs], signed(g.town(a.rhs), g.n))
        if error <= TOLERANCE * total:
            return max(0.0, 1 - value / total)
    if isinstance(a.rhs, (Not, Forall)):  # V(A ⊓ ¬B) / V(A), where ¬B is a positive concept, e.g. ∃r.¬C for ∀r.C
        return g.volume((a.lhs, False), (a.rhs, True), scale=total)[0] / total
    return max(0.0, 1 - g.volume((a.lhs, False), (a.rhs, False), scale=total)[0] / total)


def _evaluate(item):
    """Index, status (``holds``, ``vacuous``, ``violated`` or ``undecided``) and degree of an axiom."""
    i, a = item
    g, status, degree = _geometry, "undecided", None
    Clock.start(_limits[0])
    try:
        if a.on_roles:
            lhs, rhs = g.omega(a.lhs), g.omega(a.rhs)
            holds = empty(2 * g.n, [lhs], [rhs])
            status = "violated" if not holds else "holds" if lhs else "vacuous"
        elif not g.is_empty((a.lhs, False), (a.rhs, True)):
            status = "violated"
        else:
            status = "vacuous" if any(g.is_empty((w, False)) for w in a.witnesses) else "holds"
    except (Undecided, RecursionError, MemoryError):
        pass
    if status == "holds":
        degree = 0.0
    elif status != "vacuous":
        Clock.start(_limits[1])
        try:
            degree = _degree(a)
        except (Undecided, RecursionError, MemoryError):
            pass
        # The rounding errors of both volumes are at most TOLERANCE * V(A), i.e. V(A ⊓ ¬B) is certainly positive
        if status == "undecided" and degree is not None and degree > 10 * TOLERANCE:
            status = "violated"
    return i, status, degree


def evaluate(geometry: Geometry, axioms: typing.Sequence[Candidate], limits=(30.0, 120.0), workers=16, log=print):
    """Status and degree of all axioms, and the volumes of their left-hand sides.

    :param limits: seconds for the decision and for the volume of every axiom
    """
    global _geometry, _limits, _volumes
    _geometry, _limits = geometry, limits
    context, start = multiprocessing.get_context("fork"), time.monotonic()
    for a in axioms:  # shared with the workers
        if not a.on_roles:
            for c, negated in ((a.lhs, False), (a.rhs, True)):
                for part in (p for literals in geometry.literals(c, negated) for p in literals):
                    Clock.start(limits[1])
                    try:
                        geometry.town(part)
                    except Undecided:
                        pass
    log(f"regions finished ({time.monotonic() - start:.0f}s)")
    # The signed sums of all regions that are used for degrees, which are often the same for several concepts
    towns = {}
    for a in axioms:
        if a.on_roles:
            used = [(2 * geometry.n, geometry.omega(r)) for r in (a.lhs, a.rhs)]
        else:
            literals = [geometry.literals(a.lhs), geometry.literals(a.rhs, isinstance(a.rhs, (Not, Forall)))]
            used = [(geometry.n, geometry.town(c)) for l in literals for c in l[0] + l[1] if not isinstance(c, Top)]
            if a.lhs == Top():
                used = [(geometry.n, town) for town in (geometry.projection((a.rhs.role, True)),
                                                        geometry.town(a.rhs.concept))]
        towns.update({_key(town): (town, n) for n, town in used if town})
    with context.Pool(workers) as pool:
        _signed.update(pool.imap_unordered(_signed_item, towns.items()))
    sizes = sorted(len(f[2]) for f in _signed.values() if f is not None)
    log(f"signed sums of {len(towns)} different regions finished ({time.monotonic() - start:.0f}s), too many terms: "
        f"{sum(f is None for f in _signed.values())}, terms: median {sizes[len(sizes) // 2]}, max. {sizes[-1]}")
    sides = list(dict.fromkeys(lhs for a in axioms for lhs in _left_hand_sides(a)))
    compound = [lhs for lhs in sides if isinstance(lhs, And)]
    with context.Pool(workers) as pool:
        for lhs, f, seconds in pool.imap_unordered(_conjunction_item, compound):
            if f is not None:
                _conjunctions[lhs] = f
            if f is None or seconds > 10:
                log(f"  {show(lhs)[:100]}...: {'not computed' if f is None else len(f[2])} ({seconds:.0f}s)")
    log(f"signed sums of {len(_conjunctions)}/{len(compound)} compound left-hand sides finished "
        f"({time.monotonic() - start:.0f}s)")
    with context.Pool(workers) as pool:
        _volumes = dict(pool.imap_unordered(_volume, sides))
    missing = [str(lhs) if isinstance(lhs, tuple) else show(lhs) for lhs, v in _volumes.items() if v is None]
    log(f"volumes of {len(sides)} left-hand sides finished ({time.monotonic() - start:.0f}s), not computed: "
        f"{len(missing)} {missing}")
    result, last = [None] * len(axioms), time.monotonic()
    with context.Pool(workers) as pool:
        for count, (i, status, degree) in enumerate(pool.imap_unordered(_evaluate, enumerate(axioms), chunksize=8), 1):
            result[i] = status, degree
            if time.monotonic() - last > 60:
                last = time.monotonic()
                done = [r for r in result if r is not None]
                log(f"  {count}/{len(axioms)} axioms ({last - start:.0f}s), undecided "
                    f"{sum(r[0] == 'undecided' for r in done)}, violated without degree "
                    f"{sum(r[0] == 'violated' and r[1] is None for r in done)}")
    return result


def summarize(rows) -> dict:
    result = {}
    for row in rows:
        s = result.setdefault(row["shape"], dict(candidates=0, entailed=0, TP=0, FP=0, FN=0, vacuous_entailed=0,
                                                 vacuous_other=0, undecided_entailed=0, undecided_other=0))
        entailed, status = row["entailed"], row["status"]
        s["candidates"] += 1
        s["entailed"] += entailed
        if status in ("vacuous", "undecided"):
            s[f"{status}_{'entailed' if entailed else 'other'}"] += 1
        elif status == "holds":
            s["TP" if entailed else "FP"] += 1
        elif entailed:
            s["FN"] += 1
    for shape, s in result.items():
        for name, entailed in (("entailed", True), ("other", False)):
            d = [r["degree"] for r in rows if r["shape"] == shape and r["entailed"] == entailed
                 and r["status"] in ("holds", "violated") and r["degree"] is not None]
            s[f"degree_missing_{name}"] = sum(r["degree"] is None for r in rows if r["shape"] == shape
                                              and r["entailed"] == entailed and r["status"] == "violated")
            s[f"degree_{name}"] = dict(n=len(d), mean=statistics.fmean(d), median=statistics.median(d),
                                       at_most_1_percent=sum(v <= .01 for v in d),
                                       at_most_5_percent=sum(v <= .05 for v in d)) if d else dict(n=0)
    return result


def table(summary: dict) -> str:
    head = ("cand.", "entail.", "TP", "FP", "FN", "vac+", "vac-", "und+", "und-")
    keys = ("candidates", "entailed", "TP", "FP", "FN", "vacuous_entailed", "vacuous_other", "undecided_entailed",
            "undecided_other")
    lines = [f"{'shape':24s}" + "".join(f"{h:>8s}" for h in head)]
    lines += [f"{shape:24s}" + "".join(f"{s[k]:8d}" for k in keys) for shape, s in summary.items()]
    lines += ["", "Degrees of violation of the decided axioms that are not vacuous (entailed | not entailed):",
              f"{'shape':24s}" + 2 * "".join(f"{h:>8s}" for h in ("n", "mean", "median", "<=1%", "<=5%", "missing"))]
    for shape, s in summary.items():
        line = f"{shape:24s}"
        for name in ("entailed", "other"):
            d = s[f"degree_{name}"]
            line += (f"{d['n']:8d}{d['mean']:8.3f}{d['median']:8.3f}{d['at_most_1_percent']:8d}"
                     f"{d['at_most_5_percent']:8d}" if d["n"] else f"{0:8d}" + 4 * f"{'-':>8s}")
            line += f"{s[f'degree_missing_{name}']:8d}"
        lines.append(line)
    return "\n".join(lines)


def check_volumes(trials=300, seed=0) -> float:
    """Largest relative error for random towns in 2 to 4 dimensions, compared to the sum over all cells of the grid
    that consists of the faces of all boxes (with fractions, i.e. without rounding). Emptiness is compared for one
    point of every face, edge, ..., and cell of this grid, i.e. for all combinations of boxes that exist."""
    rng, error = np.random.default_rng(seed), 0.0
    for trial in range(trials):
        n = 2 + trial % 3

        def box():
            x = rng.integers(0, 9, (2, n)) / 8
            return x.min(axis=0), x.max(axis=0)  # may be flat

        def town(houses):
            result = []
            for _ in range(houses):
                windows = [box() for _ in range(rng.integers(0, 3))]
                result.append((*box(), np.array([w[0] for w in windows]).reshape(-1, n),
                               np.array([w[1] for w in windows]).reshape(-1, n)))
            return result

        positive, negative = [town(3) for _ in range(1 + trial % 2)], [town(2) for _ in range(trial % 3)]
        points = np.stack(np.meshgrid(*[np.arange(0, 17) / 16] * n, indexing="ij"), axis=-1).reshape(-1, n)
        cells = (points * 16 % 2 == 1).all(axis=1)  # the centres of the cells, others are on faces

        def inside(town):
            result = np.zeros(len(points), dtype=bool)
            for lo, hi, cl, ch in town:
                house = ((lo <= points) & (points <= hi)).all(axis=1)
                for l, h in zip(cl, ch):
                    house &= ~((l <= points) & (points <= h)).all(axis=1)
                result |= house
            return result

        region = np.all([inside(t) for t in positive] + [~inside(t) for t in negative], axis=0)
        expected = fractions.Fraction(int((region & cells).sum()), 8 ** n)
        if empty(n, positive, negative) != (not region.any()):
            return float("inf")
        for found in (volume(n, positive, negative, scale=1.0)[0], split_volume(n, positive, negative)):
            error = max(error, abs(found - float(expected)) / float(expected or 1))
    return error


def check_regions(model, geometry: Geometry, concepts) -> int:
    """For how many concepts does the region differ from :meth:`potemkin.alc.ShapeModel.interpret`? (exact)"""
    shapes, differences = model.to_shape_model(), 0

    def convert(house):
        boxes = [b for b in house.cutouts]
        return (house.body.lower.double().numpy(), house.body.upper.double().numpy(),
                np.array([b.lower.double().numpy() for b in boxes]).reshape(-1, geometry.n),
                np.array([b.upper.double().numpy() for b in boxes]).reshape(-1, geometry.n))

    for c in concepts:
        first, second = geometry.town(c), [convert(h) for h in shapes.interpret(c).houses]
        differences += not (empty(geometry.n, [first], [second]) and empty(geometry.n, [second], [first]))
    return differences


def main(argv=None):
    from potemkin.pizza.train import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train", required=True, help="Only used for the names with examples and the ontology")
    parser.add_argument("--out", required=True, help="Directory for geometric.json and geometric.txt")
    parser.add_argument("--labelled", help="Pickled candidates with their entailments (skips the reasoner)")
    parser.add_argument("--limits", type=float, nargs=2, default=(30.0, 120.0),
                        help="Seconds for the decision and for the volume of every axiom")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--check", action="store_true", help="Only check the volumes and some regions")
    args = parser.parse_args(argv)

    ontology = load_ontology(args.train)
    if args.labelled:
        with open(args.labelled, "rb") as f:
            labelled = pickle.load(f)
    else:
        data = preprocess(args.train, ontology)
        classes = [c for c, n in zip(data["classes"], data["labels"].sum(0).tolist()) if n]
        seen = set(data["role_pairs"][:, 1].tolist())
        labelled, _ = label_candidates(ontology, candidates(
            classes, [r for i, r in enumerate(data["roles"]) if i in seen], definitions(ontology)[0]))
    model = load_checkpoint(args.checkpoint).cpu().eval()
    geometry = Geometry(model)
    axioms = [a for a, _ in labelled]
    if args.check:
        atoms = list(dict.fromkeys(a.lhs for a in axioms if isinstance(a.lhs, Atomic)))
        roles = list(dict.fromkeys(a.rhs.role for a in axioms if isinstance(a.rhs, Exists)))
        chosen = atoms[::8] + [Not(c) for c in atoms[::16]]
        chosen += [Exists(r, c) for r in roles for c in [Top()] + atoms[::30]]
        chosen += [Exists(r, Not(c)) for r in roles[:4] for c in atoms[::40]]  # for ∀r.C
        print(f"volumes: largest relative error {check_volumes():.2g}")
        print(f"{len(chosen)} concepts, different from the library: {check_regions(model, geometry, chosen)}")
        return
    os.makedirs(args.out, exist_ok=True)
    start = time.monotonic()
    result = evaluate(geometry, axioms, tuple(args.limits), args.workers, log=lambda s: print(s, flush=True))
    rows = [dict(shape=a.shape, axiom=str(a), entailed=bool(entailed), status=status, degree=degree)
            for (a, entailed), (status, degree) in zip(labelled, result)]
    summary = summarize(rows)
    with open(os.path.join(args.out, "geometric.json"), "w") as f:
        json.dump(dict(checkpoint=args.checkpoint, limits=args.limits, summary=summary,
                       axioms=rows), f, indent=1, ensure_ascii=False)
    text = table(summary)
    with open(os.path.join(args.out, "geometric.txt"), "w") as f:
        f.write(text + "\n")
    print(f"\n{text}\nfinished ({time.monotonic() - start:.0f}s)")


if __name__ == "__main__":
    main()
