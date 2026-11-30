from typing import Iterable, List

import shapely
import torch

from potemkin.towns.geometry import House, Town
from potemkin.towns.shape import Box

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
        self.p = 2
        # Temperature of the soft containment (see :class:`potemkin.loss.town_loss.SoftContainmentLoss`)
        self.temperature = 0.1

    def forward(self, points):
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

        # The product is 1 if there are no windows
        house_containment = frame_containment * torch.prod(1 - window_containment, dim=-1)
        containment = torch.max(house_containment, dim=-1)[0]

        # Soft containment: a box contains a point with "probability" prod_d σ((p-l)/τ)·σ((u-p)/τ),
        # a house is its body without its cut-outs, and a town is the (noisy-)union of its houses.
        log_frame = self._log_soft_inside(min_frame, max_frame, points_2)
        log_windows = self._log_soft_inside(min_windows, max_windows, points_3)
        log_house = log_frame + torch.sum(_log1mexp(log_windows), dim=-1)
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
                cutouts = [Box(min_windows[t, h, w], max_windows[t, h, w]) for w in range(min_windows.shape[2])]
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
