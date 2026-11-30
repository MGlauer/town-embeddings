"""Basic shapes (the class S of the paper).

The framework requires a class of shapes that is closed under intersection.
This module provides axis-aligned boxes, which satisfy this requirement.

Boxes keep track of whether each of their bounds is closed or open. Shapes in
models are usually closed, but removing a cut-out from a sheet region yields a
set whose boundary is partially open. Tracking this explicitly makes
emptiness and containment checks exact (e.g. for individuals, which are
represented as degenerate boxes).
"""

import typing

import shapely
import torch

Point = torch.Tensor


class Shape:
    """Base class for shapes in S."""

    @property
    def dim(self) -> int:
        raise NotImplementedError

    def contains_points(self, points: Point) -> torch.Tensor:
        raise NotImplementedError

    def contains_shape(self, other: "Shape") -> bool:
        raise NotImplementedError

    def intersection(self, other: "Shape") -> "Shape":
        raise NotImplementedError

    def difference(self, other: "Shape") -> typing.List["Shape"]:
        """Return pairwise disjoint shapes whose union is ``self`` minus ``other``."""
        raise NotImplementedError

    def is_empty(self) -> bool:
        raise NotImplementedError

    def get_patch(self, clip: typing.Optional["Shape"] = None) -> shapely.Geometry:
        raise NotImplementedError


# Kept for backwards compatibility with the preliminary implementation.
FrameShape = Shape


def _as_bool_tensor(value, like: torch.Tensor) -> torch.Tensor:
    if value is None:
        return torch.ones_like(like, dtype=torch.bool)
    if isinstance(value, bool):
        return torch.full_like(like, value, dtype=torch.bool)
    return torch.as_tensor(value, dtype=torch.bool, device=like.device)


class Box(Shape):
    """An axis-aligned box ``{p | lower <= p <= upper}``.

    Bounds may be infinite. For each bound, ``lower_closed``/``upper_closed``
    state whether the bound itself belongs to the box (default: closed).

    For backwards compatibility, ``Box(tensor)`` with a tensor of shape
    ``(2, d)`` holding two arbitrary opposite corners is also accepted.
    """

    def __init__(
        self,
        lower: torch.Tensor,
        upper: typing.Optional[torch.Tensor] = None,
        lower_closed=None,
        upper_closed=None,
    ):
        super().__init__()
        if upper is None:
            corners = torch.as_tensor(lower, dtype=torch.float)
            lower = torch.minimum(corners[0], corners[1])
            upper = torch.maximum(corners[0], corners[1])
        self.lower = torch.as_tensor(lower, dtype=torch.float)
        self.upper = torch.as_tensor(upper, dtype=torch.float)
        self.lower_closed = _as_bool_tensor(lower_closed, self.lower)
        self.upper_closed = _as_bool_tensor(upper_closed, self.upper)

    # ------------------------------------------------------------------ #
    # Constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def universe(cls, dim: int) -> "Box":
        """The whole space R^dim."""
        return cls(torch.full((dim,), -float("inf")), torch.full((dim,), float("inf")))

    @classmethod
    def point(cls, point) -> "Box":
        """A degenerate box containing exactly one point."""
        point = torch.as_tensor(point, dtype=torch.float)
        return cls(point, point)

    # Backwards compatible accessors
    @property
    def corner1(self):
        return self.lower

    @property
    def corner2(self):
        return self.upper

    @property
    def dim(self) -> int:
        return self.lower.shape[-1]

    # ------------------------------------------------------------------ #
    # Set-theoretic operations
    # ------------------------------------------------------------------ #
    def is_empty(self) -> bool:
        both_closed = self.lower_closed & self.upper_closed
        empty = (self.lower > self.upper) | ((self.lower == self.upper) & ~both_closed)
        return bool(torch.any(empty))

    def contains_points(self, points: Point) -> torch.Tensor:
        above = torch.where(self.lower_closed, self.lower <= points, self.lower < points)
        below = torch.where(self.upper_closed, points <= self.upper, points < self.upper)
        return torch.all(above & below, dim=-1).float()

    def contains_shape(self, other: "Box") -> bool:
        if other.is_empty():
            return True
        if self.is_empty():
            return False
        lower_ok = (self.lower < other.lower) | (
            (self.lower == other.lower) & (self.lower_closed | ~other.lower_closed)
        )
        upper_ok = (other.upper < self.upper) | (
            (self.upper == other.upper) & (self.upper_closed | ~other.upper_closed)
        )
        return bool(torch.all(lower_ok & upper_ok))

    def intersection(self, other: "Box") -> "Box":
        lower = torch.maximum(self.lower, other.lower)
        upper = torch.minimum(self.upper, other.upper)
        lower_closed = torch.where(
            self.lower == other.lower,
            self.lower_closed & other.lower_closed,
            torch.where(self.lower > other.lower, self.lower_closed, other.lower_closed),
        )
        upper_closed = torch.where(
            self.upper == other.upper,
            self.upper_closed & other.upper_closed,
            torch.where(self.upper < other.upper, self.upper_closed, other.upper_closed),
        )
        return Box(lower, upper, lower_closed, upper_closed)

    def difference(self, other: "Box") -> typing.List["Box"]:
        """Split ``self \\ other`` into at most ``2 * dim`` pairwise disjoint boxes."""
        if self.is_empty():
            return []
        cut = self.intersection(other)
        if cut.is_empty():
            return [self]
        pieces = []
        lower = self.lower.clone()
        upper = self.upper.clone()
        lower_closed = self.lower_closed.clone()
        upper_closed = self.upper_closed.clone()
        for i in range(self.dim):
            # Slab below the cut in dimension i
            below_upper = upper.clone()
            below_upper[i] = cut.lower[i]
            below_upper_closed = upper_closed.clone()
            below_upper_closed[i] = ~cut.lower_closed[i]
            below = Box(lower.clone(), below_upper, lower_closed.clone(), below_upper_closed)
            if not below.is_empty():
                pieces.append(below)
            # Slab above the cut in dimension i
            above_lower = lower.clone()
            above_lower[i] = cut.upper[i]
            above_lower_closed = lower_closed.clone()
            above_lower_closed[i] = ~cut.upper_closed[i]
            above = Box(above_lower, upper.clone(), above_lower_closed, upper_closed.clone())
            if not above.is_empty():
                pieces.append(above)
            # Restrict the remaining region to the cut's extent in dimension i
            lower[i] = cut.lower[i]
            upper[i] = cut.upper[i]
            lower_closed[i] = cut.lower_closed[i]
            upper_closed[i] = cut.upper_closed[i]
        return pieces

    def is_covered_by(self, shapes: typing.Iterable["Box"]) -> bool:
        """Exact check whether ``self`` is a subset of the union of ``shapes``."""
        remainder = [self] if not self.is_empty() else []
        for shape in shapes:
            remainder = [piece for r in remainder for piece in r.difference(shape)]
            if not remainder:
                return True
        return not remainder

    # ------------------------------------------------------------------ #
    # Misc
    # ------------------------------------------------------------------ #
    def _key(self):
        return (
            tuple(self.lower.tolist()),
            tuple(self.upper.tolist()),
            tuple(self.lower_closed.tolist()),
            tuple(self.upper_closed.tolist()),
        )

    def __eq__(self, other):
        return isinstance(other, Box) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        def interval(i):
            lb = "[" if self.lower_closed[i] else "("
            ub = "]" if self.upper_closed[i] else ")"
            return f"{lb}{self.lower[i].item():g}, {self.upper[i].item():g}{ub}"

        return "Box(" + " x ".join(interval(i) for i in range(self.dim)) + ")"

    def get_size(self):
        return torch.sum(torch.abs(self.upper - self.lower), dim=0)

    @staticmethod
    def _norm(point, p=2, dim=-1):
        if p is None:
            return torch.max(torch.abs(point), dim=dim)[0]
        else:
            return torch.sum(torch.abs(point) ** p, dim=dim) ** (1 / p)

    def distance_to_points(self, point: Point, p=2):
        min_corner = self.lower
        max_corner = self.upper
        margin = 0.1 * (max_corner - min_corner).detach()
        inside = torch.prod((min_corner + margin <= point) * (point <= max_corner - margin), dim=-1)
        outside = 1 - torch.prod((min_corner - margin <= point) * (point <= max_corner + margin), dim=-1)
        outer_distance = (1 - inside) * self._norm(
            torch.relu(min_corner + margin - point) + torch.relu(point - max_corner + margin), dim=-1, p=p
        )
        inner_distance = (1 - outside) * self._norm(
            torch.minimum(torch.relu(max_corner + margin - point), torch.relu(point - min_corner + margin)),
            dim=-1,
            p=p,
        )
        center_points = (min_corner + max_corner) / 2
        center_distances = (1 - outside) * self._norm(center_points - point, dim=-1, p=p)
        return dict(outside=outer_distance, inside=inner_distance, center=center_distances)

    def get_patch(self, clip: typing.Optional["Box"] = None) -> shapely.Geometry:
        """2D polygon of this box. Unbounded boxes have to be clipped first."""
        box = self if clip is None else self.intersection(clip)
        if box.is_empty():
            return shapely.Polygon()
        if not bool(torch.all(torch.isfinite(box.lower) & torch.isfinite(box.upper))):
            raise ValueError("Cannot render an unbounded box. Pass a bounded `clip` box.")
        return shapely.box(box.lower[0].item(), box.lower[1].item(), box.upper[0].item(), box.upper[1].item())


class AxisAlignedAffineMap:
    """An affine map ``p -> M p + b`` from R^m to R^n that keeps boxes boxes.

    Every row of ``M`` must have at most one non-zero entry. Then the preimage
    of a box is a box. If, additionally, every column has at most one non-zero
    entry, the image of a box is a box as well (see Section 3 of the paper).
    """

    def __init__(self, matrix: torch.Tensor, bias: typing.Optional[torch.Tensor] = None):
        self.matrix = torch.as_tensor(matrix, dtype=torch.float)
        n, _ = self.matrix.shape
        self.bias = torch.zeros(n) if bias is None else torch.as_tensor(bias, dtype=torch.float)
        nonzero = self.matrix != 0
        if bool(torch.any(nonzero.sum(dim=1) > 1)):
            raise ValueError("Each row of the matrix may contain at most one non-zero entry.")
        self.supports_images = not bool(torch.any(nonzero.sum(dim=0) > 1))

    @classmethod
    def projection(cls, in_dim: int, coordinates: typing.Sequence[int]) -> "AxisAlignedAffineMap":
        """Map a point of R^in_dim to the given coordinates."""
        matrix = torch.zeros((len(coordinates), in_dim))
        for row, col in enumerate(coordinates):
            matrix[row, col] = 1
        return cls(matrix)

    @property
    def in_dim(self) -> int:
        return self.matrix.shape[1]

    @property
    def out_dim(self) -> int:
        return self.matrix.shape[0]

    def __call__(self, points: Point) -> Point:
        return points @ self.matrix.T + self.bias

    def _row_entries(self):
        """For each row, the column of its non-zero entry (or -1) and its value."""
        values, columns = torch.max(torch.abs(self.matrix), dim=1)
        columns = torch.where(values == 0, -1, columns)
        factors = torch.where(
            columns >= 0, self.matrix[torch.arange(self.out_dim), columns.clamp(min=0)], torch.zeros(())
        )
        return columns, factors

    def image(self, box: Box) -> Box:
        if not self.supports_images:
            raise ValueError("Images are only boxes if each column has at most one non-zero entry.")
        if box.is_empty():
            return Box(torch.ones(self.out_dim), torch.zeros(self.out_dim))
        columns, factors = self._row_entries()
        lower, upper = self.bias.clone(), self.bias.clone()
        lower_closed = torch.ones(self.out_dim, dtype=torch.bool)
        upper_closed = torch.ones(self.out_dim, dtype=torch.bool)
        for i in range(self.out_dim):
            j, f = columns[i].item(), factors[i]
            if j < 0:
                continue
            a = f * box.lower[j] + self.bias[i]
            b = f * box.upper[j] + self.bias[i]
            if f > 0:
                lower[i], upper[i] = a, b
                lower_closed[i], upper_closed[i] = box.lower_closed[j], box.upper_closed[j]
            else:
                lower[i], upper[i] = b, a
                lower_closed[i], upper_closed[i] = box.upper_closed[j], box.lower_closed[j]
        return Box(lower, upper, lower_closed, upper_closed)

    def preimage(self, box: Box) -> Box:
        result = Box.universe(self.in_dim)
        columns, factors = self._row_entries()
        for i in range(self.out_dim):
            j, f = columns[i].item(), factors[i]
            if j < 0:
                # Constant coordinate: either every point or no point is mapped into the box.
                inside = Box(box.lower[i:i + 1], box.upper[i:i + 1], box.lower_closed[i:i + 1],
                             box.upper_closed[i:i + 1]).contains_points(self.bias[i:i + 1])
                if not bool(inside):
                    return Box(torch.ones(self.in_dim), torch.zeros(self.in_dim))
                continue
            constraint = Box.universe(self.in_dim)
            a = (box.lower[i] - self.bias[i]) / f
            b = (box.upper[i] - self.bias[i]) / f
            if f > 0:
                constraint.lower[j], constraint.upper[j] = a, b
                constraint.lower_closed[j], constraint.upper_closed[j] = box.lower_closed[i], box.upper_closed[i]
            else:
                constraint.lower[j], constraint.upper[j] = b, a
                constraint.lower_closed[j], constraint.upper_closed[j] = box.upper_closed[i], box.lower_closed[i]
            result = result.intersection(constraint)
        return result
