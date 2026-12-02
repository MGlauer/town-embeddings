"""Label-only training signals beyond the observed points, and a prior for tight regions.

Losses on data points say nothing about the parts of the regions between (or far away from) the data, nor
about pairs of objects from different scenes. The functions in this module provide additional training
points for both. They only use embeddings, class labels and observed role pairs, *no* ontology axioms.
"""

import typing

import numpy as np
import torch


class ObservedRelations:
    """What the scenes of a batch tell about arbitrary pairs of their objects.

    :param labels: (objects x classes) class labels
    :param pairs: (pairs x 2) all ordered pairs of distinct objects of the same scene
    :param pair_labels: (pairs x roles) role labels of these pairs
    """

    def __init__(self, labels: torch.Tensor, pairs: torch.Tensor, pair_labels: torch.Tensor):
        n, roles = len(labels), pair_labels.shape[-1]
        # Objects with the same labels are of the same type
        types, self.type = torch.unique(labels, dim=0, return_inverse=True)
        pair_labels = pair_labels.bool()
        self.target = torch.zeros((n, n, roles), dtype=torch.bool, device=labels.device)
        self.target[pairs[:, 0], pairs[:, 1]] = pair_labels
        self.observed = torch.zeros((n, n), dtype=torch.bool, device=labels.device)
        self.observed[pairs[:, 0], pairs[:, 1]] = True
        # Does object i have an r-successor (r-predecessor) of type t?
        self.successor = torch.zeros((n, len(types), roles), dtype=torch.bool, device=labels.device)
        self.predecessor = torch.zeros_like(self.successor)
        k, r = torch.nonzero(pair_labels, as_tuple=True)
        a, b = pairs[k, 0], pairs[k, 1]
        self.successor[a, self.type[b], r] = True
        self.predecessor[b, self.type[a], r] = True

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> typing.Tuple[torch.Tensor, torch.Tensor]:
        """Targets for the pairs ``(a, b)`` and a mask that states which of them are known.

        Pairs of the same scene have their observed labels. Other pairs are only known to be negative, and
        only if ``a`` has no successor of the type of ``b`` and ``b`` has no predecessor of the type of
        ``a``. Otherwise (e.g. a pizza with olives and an olive of another pizza) the objects cannot be
        told apart from related ones, and the pair is ignored.
        """
        unrelated = ~self.successor[a, self.type[b]] & ~self.predecessor[b, self.type[a]]
        return self.target[a, b], self.observed[a, b].unsqueeze(-1) | unrelated


def sample_in_houses(net, n: int, bound: float) -> torch.Tensor:
    """Sample ``n`` points: a uniformly distributed house (of any class) of a ``GeometryNet``, and then a
    uniformly distributed point of its body within ``[-bound, bound]^d``."""
    corners = net.town_frame_tensor.detach()[net.house_active]
    corners = corners[torch.randint(len(corners), (n,), device=corners.device)].clamp(-bound, bound)
    lower, upper = corners.min(dim=1)[0], corners.max(dim=1)[0]
    return lower + torch.rand_like(lower) * (upper - lower)


def region_sampling_loss(loss_fn, concepts, relations, embeddings: torch.Tensor, labels: torch.Tensor,
                         relations_seen: typing.Optional[ObservedRelations], n: int, bound: float,
                         role_weight: float = 1.0) -> torch.Tensor:
    """Classify points that are sampled from the regions like their nearest embedded object.

    A sampled point gets *all* labels of its nearest object, so that the regions of different classes are
    fitted to the same partition of the space. Pairs are treated analogously. The embeddings are only used
    as references, i.e. this loss only moves the regions.
    """
    embeddings = embeddings.detach()
    points = sample_in_houses(concepts, n, bound)
    loss = loss_fn(concepts(points), labels[torch.cdist(points, embeddings).argmin(dim=1)])
    if relations_seen is not None:
        dim = embeddings.shape[-1]
        points = sample_in_houses(relations, n, bound)
        a = torch.cdist(points[:, :dim], embeddings).argmin(dim=1)
        b = torch.cdist(points[:, dim:], embeddings).argmin(dim=1)
        loss = loss + role_weight * loss_fn(relations(points), *relations_seen(a, b))
    return loss


def cross_scene_loss(loss_fn, relations, embeddings: torch.Tensor, relations_seen: ObservedRelations,
                     n: int, pizzas: typing.Optional[torch.Tensor] = None) -> torch.Tensor:
    """Role loss for ``n`` random pairs of objects of different scenes (see :class:`ObservedRelations`).

    :param pizzas: indices of the pizzas. If given, 80% of the pairs consist of a pizza and any object (half of them
        in each direction) and 10% of two pizzas. Otherwise, all pairs have the same probability.
    """
    a, b = torch.randint(len(embeddings), (2, n), device=embeddings.device)
    if pizzas is not None:
        pizzas = pizzas.to(embeddings.device)
        x, y = pizzas[torch.randint(len(pizzas), (2, n), device=embeddings.device)]
        kind = torch.rand(n, device=embeddings.device)
        a = torch.where((kind < .4) | ((.8 <= kind) & (kind < .9)), x, a)
        b = torch.where((.4 <= kind) & (kind < .9), y, b)
    keep = ~relations_seen.observed[a, b] & (a != b)
    a, b = a[keep], b[keep]
    return loss_fn(relations(torch.cat((embeddings[a], embeddings[b]), dim=-1)), *relations_seen(a, b))


@torch.no_grad()
def margin_targets(net, points: torch.Tensor, labels: torch.Tensor,
                   margin: float = 5.0) -> typing.Tuple[torch.Tensor, torch.Tensor]:
    """Where the faces of all bodies of a ``GeometryNet`` should be: at the same distance to the outermost member
    for all classes.

    Every member of a class belongs to the house that it is deepest inside of (or closest to, if it is outside of
    all of them). The target of a house is the bounding box of its members, extended by the margin. If all
    members of a class are members of another one, and both have a single house, then the target of the first
    class is contained in the target of the second one. This only holds if all targets are computed from the same
    points. Cut-outs are not considered.

    :param points: the embeddings of *all* training points
    :param labels: (points x classes) labels
    :param margin: in multiples of the temperature of the soft containment
    :return: (classes x houses x 2 x dimensions) lower and upper corners, and a (classes x houses) mask of the
        houses that have a target, i.e. that are active and have members
    """
    lower, upper = net.town_frame_tensor.min(dim=-2)[0], net.town_frame_tensor.max(dim=-2)[0]
    targets, mask = torch.zeros_like(net.town_frame_tensor), torch.zeros_like(net.house_active)
    for c in range(len(lower)):
        members = points[labels[:, c].bool()]
        if not len(members) or not net.house_active[c].any():
            continue
        x = members.unsqueeze(1)
        distance = torch.maximum(lower[c] - x, x - upper[c]).max(dim=-1)[0]  # negative inside of the body
        house = torch.where(net.house_active[c], distance, float("inf")).argmin(dim=1)
        for h in house.unique().tolist():
            x = members[house == h]
            targets[c, h, 0] = x.min(dim=0)[0] - margin * net.temperature
            targets[c, h, 1] = x.max(dim=0)[0] + margin * net.temperature
            mask[c, h] = True
    return targets, mask


def margin_penalty(net, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Penalty on the distance of all faces to their targets (see :func:`margin_targets`).

    It is summed over all faces and averaged over all classes. It is linear, but quadratic for distances below
    the temperature, so that faces come to rest.
    """
    frames = net.town_frame_tensor
    frames = torch.stack((frames.min(dim=-2)[0], frames.max(dim=-2)[0]), dim=-2)
    loss = torch.nn.functional.smooth_l1_loss(frames[mask], targets[mask], beta=net.temperature, reduction="sum")
    return loss / len(frames)


def _merge(terms):
    """Add the signs of terms whose boxes have the same faces."""
    lower, upper, sign = terms
    if len(sign) < 2:
        return terms
    _, first, index = np.unique(np.concatenate((lower, upper), axis=1), axis=0, return_index=True,
                                return_inverse=True)
    total = np.bincount(index.ravel(), weights=sign, minlength=len(first))
    keep = total != 0
    return lower[first[keep]], upper[first[keep]], total[keep]


def _signed_boxes(lower: np.ndarray, upper: np.ndarray, houses):
    """The indicator function of a town as a signed sum of indicators of boxes.

    Every box is an intersection of bodies and cut-outs. It is represented by the indices of the boxes that its
    lower and upper faces belong to. Only intersections with a positive volume are ever generated.

    :param lower: (boxes x dimensions) lower corners of all bodies and cut-outs
    :param upper: the upper corners
    :param houses: for every house, the index of its body and those of its cut-outs
    :return: (terms x dimensions) indices of the boxes for the lower and the upper faces, and the signs
    """
    dims = np.arange(lower.shape[1])

    def box(i):
        index = np.full((int((lower[i] < upper[i]).all()), len(dims)), i)  # no term if the box is empty
        return index, index, np.ones(len(index))

    def product(f, g):
        (fl, fu, fs), (gl, gu, gs) = sorted((f, g), key=lambda x: len(x[2]))
        parts = [(gl[:0], gu[:0], gs[:0])]
        for a, b, s in zip(fl, fu, fs):
            lo = np.where(lower[a, dims] >= lower[gl, dims], a, gl)
            up = np.where(upper[b, dims] <= upper[gu, dims], b, gu)
            keep = (lower[lo, dims] < upper[up, dims]).all(axis=1)
            parts.append((lo[keep], up[keep], s * gs[keep]))
        return _merge([np.concatenate(x) for x in zip(*parts)])

    def subtract(f, g):
        return _merge((np.concatenate((f[0], g[0])), np.concatenate((f[1], g[1])), np.concatenate((f[2], -g[2]))))

    result = np.zeros((0, len(dims)), dtype=int), np.zeros((0, len(dims)), dtype=int), np.zeros(0)
    for body, windows in houses:
        house = box(body)  # body * prod_w (1 - w)
        for w in windows:
            house = subtract(house, product(house, box(w)))
        both = product(result, house)  # union(A, B) = A + B - A * B
        result = subtract(tuple(np.concatenate(x) for x in zip(result, house)), both)
    return result


def town_volumes(net, unit: float = 1.0) -> torch.Tensor:
    """Exact, differentiable volumes of all towns of a ``GeometryNet`` (the union of their houses, each
    without its cut-outs), in units of ``unit^d``.

    The indicator function of a town is ``1 - prod_h (1 - b_h prod_w (1 - c_hw))`` for bodies ``b_h`` and
    cut-outs ``c_hw``. Multiplying this out yields a signed sum of indicators of intersections of boxes. Only
    those that are not empty are generated. There is no limit for the numbers of houses and cut-outs.
    """
    frames, windows = net.town_frame_tensor.double() / unit, net.town_windows_tensor.double() / unit
    classes, houses, cutouts = windows.shape[:3]
    dim = frames.shape[-1]
    boxes = torch.cat((frames.flatten(0, 1), windows.flatten(0, 2)))
    lower, upper = boxes.min(dim=1)[0], boxes.max(dim=1)[0]
    lower_np, upper_np = lower.detach().cpu().numpy(), upper.detach().cpu().numpy()
    house_active, window_active = net.house_active.cpu().numpy(), net.window_active.cpu().numpy()
    terms = []
    for c in range(classes):
        town = [(c * houses + h,
                 [classes * houses + (c * houses + h) * cutouts + w for w in np.flatnonzero(window_active[c, h])])
                for h in np.flatnonzero(house_active[c])]
        terms.append(_signed_boxes(lower_np, upper_np, town))
    device = boxes.device
    lo, up, sign = (torch.as_tensor(np.concatenate(x), device=device) for x in zip(*terms))
    index = torch.as_tensor(np.repeat(np.arange(classes), [len(t[2]) for t in terms]), device=device)
    dims = torch.arange(dim, device=device)
    volumes = sign * torch.prod(upper[up, dims] - lower[lo, dims], dim=-1)
    return volumes.new_zeros(classes).index_add(0, index, volumes).clamp(min=0)


def volume_penalty(net, bound: float, scale: str = "log") -> torch.Tensor:
    """Penalty on the volumes of the towns, averaged over all classes.

    It pulls regions tightly around their data. Overlaps of houses count once, and cut-outs reduce the
    penalty. The volume ``V`` is the one relative to ``[-bound, bound]^d`` (but regions are not clipped).

    * ``linear``: the penalty is ``V``. A face of a box of width ``w`` is pulled by ``V / w``, i.e. hardly at
      all for small regions in high dimensions.
    * ``log``: the penalty is ``log(V + ε)``. A face is pulled by ``1 / w`` (for a single box), irrespective
      of the extent in the other dimensions. ``ε`` is the volume of a box of width ``2 τ`` (``τ``: temperature
      of the soft containment), so that regions that are smaller than this resolution do not collapse.
    """
    volumes = town_volumes(net, unit=2 * bound)
    if scale == "linear":
        return volumes.mean().float()
    if scale == "log":
        epsilon = (net.temperature / bound) ** net.town_frame_tensor.shape[-1]
        return torch.log(volumes + epsilon).mean().float()
    raise ValueError(f"Unknown scale: {scale}")
