from typing import Iterable, List, Optional

import shapely
import torch
from torch.utils.checkpoint import checkpoint

from potemkin.towns.geometry import House, Town
from potemkin.towns.shape import Box

# Maximal size (points x classes x houses x windows x dimensions) that is processed at once
MAX_ELEMENTS = 2 ** 24


def _log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(x))`` for ``x <= 0``.

    Both branches are evaluated on safe inputs, since ``torch.where`` also propagates
    gradients (and NaNs) through the branch that is not selected.
    """
    x = torch.clamp(x, max=-1e-30)
    near_zero = x > -0.6931
    a = torch.log(-torch.expm1(torch.where(near_zero, x, torch.full_like(x, -1.0))))
    b = torch.log1p(-torch.exp(torch.where(near_zero, torch.full_like(x, -1.0), x)))
    return torch.where(near_zero, a, b)


def _log_union(log_p: torch.Tensor, log_not_union: torch.Tensor) -> torch.Tensor:
    """``log(1 - prod_i (1 - p_i))`` given ``log p_i`` (last dim) and ``log prod_i (1 - p_i)``.

    If the union is unlikely, ``log(-expm1(·))`` loses its gradient; then ``log sum_i p_i`` is used instead
    (relative error below 1e-3).
    """
    unlikely = log_not_union > -1e-3
    exact = _log1mexp(torch.where(unlikely, torch.full_like(log_not_union, -1.0), log_not_union))
    return torch.where(unlikely, torch.logsumexp(log_p, dim=-1), exact)


class GeometryNet(torch.nn.Module):

    def __init__(self, embedding_dimensions: int, num_classes, num_houses_per_class=5, num_windows_per_house=4,
                 shape_kwargs=None):
        super().__init__()

        self.town_frame_tensor = torch.nn.Parameter(3-6*torch.rand((num_classes, num_houses_per_class, 2, embedding_dimensions)))
        self.town_windows_tensor = torch.nn.Parameter(3-6*torch.rand((num_classes, num_houses_per_class, num_windows_per_house, 2, embedding_dimensions)))
        # Inactive houses and windows do not exist: they are ignored everywhere
        # (see :class:`potemkin.dynamics.ShapeDynamics`).
        self.register_buffer("house_active", torch.ones((num_classes, num_houses_per_class), dtype=torch.bool))
        self.register_buffer("window_active", torch.ones((num_classes, num_houses_per_class, num_windows_per_house),
                                                         dtype=torch.bool))
        self.p = 2
        # Temperature of the soft containment (see :class:`potemkin.loss.town_loss.SoftContainmentLoss`)
        self.temperature = 0.1

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # All shapes are active in checkpoints from before these buffers were introduced.
        for name in ("house_active", "window_active"):
            state_dict.setdefault(prefix + name, torch.ones_like(getattr(self, name)))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def add_slots(self, houses: int = 0, windows: int = 0, optimizer: Optional[torch.optim.Optimizer] = None):
        """Add memory for more (inactive) houses per town and windows per house, such that towns can have any
        finite number of them. The state of the optimizer is kept.

        The parameters are replaced, since the shape of a parameter cannot change."""
        def grow(x, dims):
            shape = list(x.shape)
            for dim, count in dims:
                shape[dim] += count
            result = x.new_zeros(shape)
            result[tuple(slice(s) for s in x.shape)] = x
            return result

        for name, dims in (("town_frame_tensor", [(1, houses)]), ("town_windows_tensor", [(1, houses), (2, windows)])):
            old = getattr(self, name)
            new = torch.nn.Parameter(grow(old.data, dims))
            setattr(self, name, new)
            if optimizer is not None:
                for group in optimizer.param_groups:
                    group["params"] = [new if p is old else p for p in group["params"]]
                if old in optimizer.state:
                    optimizer.state[new] = {
                        k: grow(v, dims) if torch.is_tensor(v) and v.shape == old.shape else v
                        for k, v in optimizer.state.pop(old).items()}
        self.house_active = grow(self.house_active, [(1, houses)])
        self.window_active = grow(self.window_active, [(1, houses), (2, windows)])

    def forward(self, points):
        """Large inputs are processed in chunks. Their intermediate results are not stored but computed again in
        the backward pass, since they need a lot of memory if there are many houses."""
        size = max(1, MAX_ELEMENTS // max(1, self.town_frame_tensor[..., 0, :].numel(),
                                          self.town_windows_tensor[..., 0, :].numel()))
        if len(points) <= size:
            return self._forward(points)
        if torch.is_grad_enabled():
            parts = [checkpoint(self._forward, chunk, use_reentrant=False, preserve_rng_state=False)
                     for chunk in points.split(size)]
        else:
            parts = [self._forward(chunk) for chunk in points.split(size)]
        return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}

    def _forward(self, points):
        points_2 = points.unsqueeze(1).unsqueeze(-2)
        min_frame = torch.min(self.town_frame_tensor, dim=-2)[0].unsqueeze(0)
        max_frame = torch.max(self.town_frame_tensor, dim=-2)[0].unsqueeze(0)

        min_windows = torch.min(self.town_windows_tensor, dim=-2)[0].unsqueeze(0)
        max_windows = torch.max(self.town_windows_tensor, dim=-2)[0].unsqueeze(0)

        frame_containment = self._inside(min_frame, max_frame, points_2)
        inner_frame_distance = self._inner_distance(min_frame, max_frame, points_2)
        outer_frame_distance = self._outer_distance(min_frame, max_frame, points_2, p=self.p)

        points_3 = points_2.unsqueeze(-2)
        window_containment = self._inside(min_windows, max_windows, points_3)
        inner_window_distance = self._inner_distance(min_windows, max_windows, points_3)
        outer_window_distance = self._outer_distance(min_windows, max_windows, points_3, p=self.p)

        # Distances to inactive shapes: houses cannot be entered (and need not be left), and vice versa for windows
        far = 1e4
        frame_containment = frame_containment * self.house_active
        inner_frame_distance = inner_frame_distance * self.house_active
        outer_frame_distance = torch.where(self.house_active, outer_frame_distance, far)
        window_containment = window_containment * self.window_active
        inner_window_distance = inner_window_distance * self.window_active
        outer_window_distance = torch.where(self.window_active, outer_window_distance, far)

        # The product is 1 if there are no windows
        house_containment = frame_containment * torch.prod(1 - window_containment, dim=-1)
        containment = torch.max(house_containment, dim=-1)[0]

        # Soft containment: a box contains a point with "probability" prod_d σ((p-l)/τ)·σ((u-p)/τ),
        # a house is its body without its cut-outs, and a town is the (noisy-)union of its houses.
        log_house = self._log_house(points_2, self.town_frame_tensor, self.town_windows_tensor)
        log_not_contained = torch.sum(_log1mexp(log_house), dim=-1)

        return dict(
            embeddings=points,
            crisp_frame_containment=frame_containment,
            crisp_window_containment=window_containment,
            crisp_house_containment=house_containment,
            crisp_containment=containment,
            inner_frame_distance=inner_frame_distance,
            outer_frame_distance=outer_frame_distance,
            inner_window_distances=inner_window_distance,
            outer_window_distances=outer_window_distance,
            log_containment=_log_union(log_house, log_not_contained),
            log_non_containment=log_not_contained,
        )

    def _log_house(self, points, frames, windows):
        """Logarithm of the soft containment in every house.

        :param points: tensor that can be broadcast to (points x classes x houses x dimensions)
        """
        log_frame = self._log_soft_inside(frames.min(dim=-2)[0], frames.max(dim=-2)[0], points)
        log_windows = self._log_soft_inside(windows.min(dim=-2)[0], windows.max(dim=-2)[0], points.unsqueeze(-2))
        log_frame = torch.where(self.house_active, log_frame, -1e4)
        log_windows = torch.where(self.window_active, log_windows, -1e4)
        return log_frame + torch.sum(_log1mexp(log_windows), dim=-1)

    def log_house_complement(self, points, detach=False):
        """``log(1 - house(x))`` for (points x classes x houses x dimensions) points, one for each house."""
        frames, windows = self.town_frame_tensor, self.town_windows_tensor
        if detach:
            frames, windows = frames.detach(), windows.detach()
        return _log1mexp(self._log_house(points, frames, windows))

    def log_town(self, points, detach=False):
        """``log(town(x))`` for (points x classes x dimensions) points, one for each town."""
        frames, windows = self.town_frame_tensor, self.town_windows_tensor
        if detach:
            frames, windows = frames.detach(), windows.detach()
        log_house = self._log_house(points.unsqueeze(-2), frames, windows)
        return _log_union(log_house, torch.sum(_log1mexp(log_house), dim=-1))

    def box_membership(self, points):
        """Which bodies (points x classes x houses) and which windows (points x classes x houses x windows)
        contain which points? Inactive ones do not contain any."""
        x = points[:, None, None, :]
        frames, windows = self.town_frame_tensor, self.town_windows_tensor
        in_frame = self._inside(frames.min(dim=-2)[0], frames.max(dim=-2)[0], x).bool()
        in_window = self._inside(windows.min(dim=-2)[0], windows.max(dim=-2)[0], x.unsqueeze(-2)).bool()
        return in_frame & self.house_active, in_window & self.window_active

    def _log_soft_inside(self, l, r, p):
        t = self.temperature
        return torch.sum(torch.nn.functional.logsigmoid((p - l) / t) + torch.nn.functional.logsigmoid((r - p) / t),
                         dim=-1)

    def _inside(self, l, r, p):
        return torch.prod((l <= p) * (p <= r), dim=-1)

    def _outer_distance(self, min_corner, max_corner, point, p=2):
        """Distance a point has to move to get inside the box shrunk by the margin (0 if it is inside)."""
        margin = 0.1 * (max_corner - min_corner).detach()
        return self._norm(torch.relu(min_corner + margin - point) + torch.relu(point - max_corner + margin), dim=-1, p=p)

    def _inner_distance(self, min_corner, max_corner, point):
        """Distance a point has to move to get outside the box enlarged by the margin (0 if it is outside).

        Crossing a single face is enough to leave a box, so this is the minimum over all
        dimensions (for every p-norm).
        """
        margin = 0.1 * (max_corner - min_corner).detach()
        per_dimension = torch.minimum(torch.relu(max_corner + margin - point), torch.relu(point - min_corner + margin))
        return torch.min(per_dimension, dim=-1)[0]

    def _norm(self, point, p=2, dim=-1):
        if p is None:
            return torch.max(torch.abs(point), dim=dim)[0]
        else:
            return torch.sum(torch.abs(point)**p, dim=dim)**(1/p)

    def to_towns(self) -> List[Town]:
        """Export the learned parameters as symbolic composite regions (one per class).

        Each house's cut-outs are taken as is; as in the forward pass, a point
        inside a cut-out is excluded even if the cut-out exceeds the body.
        """
        min_frame = torch.min(self.town_frame_tensor, dim=-2)[0].detach().cpu()
        max_frame = torch.max(self.town_frame_tensor, dim=-2)[0].detach().cpu()
        min_windows = torch.min(self.town_windows_tensor, dim=-2)[0].detach().cpu()
        max_windows = torch.max(self.town_windows_tensor, dim=-2)[0].detach().cpu()
        towns = []
        for t in range(min_frame.shape[0]):
            houses = []
            for h in range(min_frame.shape[1]):
                if not self.house_active[t, h]:
                    continue
                cutouts = [Box(min_windows[t, h, w], max_windows[t, h, w]) for w in range(min_windows.shape[2])
                           if self.window_active[t, h, w]]
                houses.append(House(Box(min_frame[t, h], max_frame[t, h]), cutouts))
            towns.append(Town(houses))
        return towns

    def get_patches(self) -> Iterable[shapely.Geometry]:
        return [town.get_patch() for town in self.to_towns()]

    def render(self, ax, colors):
        for town, color in zip(self.to_towns(), colors):
            town.render(ax, color)

class TownModel(torch.nn.Module):
    def __init__(self, embedding_model, out_dim: int, num_houses_per_class=5, num_windows_per_house=4, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.automatic_optimization = False
        self.embedding_model = embedding_model
        self.box_model = GeometryNet(embedding_dimensions=self.embedding_model.out_dim, num_classes=out_dim, num_houses_per_class=num_houses_per_class, num_windows_per_house=num_windows_per_house)

    def forward(self, x, **kwargs):
        embeddings = self.embedding_model(x, **kwargs)
        distances = self.box_model(embeddings)
        return distances
