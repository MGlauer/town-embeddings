"""Creation and removal of shapes during training, driven by points that are stuck.

Embeddings are treated like particles in a closed system. Two kinds of forces can keep a point from getting
where it belongs. In both cases, the forces on the point cancel each other, so that it does not move although
it is misplaced. Gradient descent cannot resolve this, since the topology of the region would have to change.

* *Pressure*: a house repels all points that do not belong to its class. If the other forces push such a point
  against the house, the compensated part of the repulsion is the pressure of the point on the house.
  Where enough points are stuck *inside* the house, a new *window* (cut-out) is created. Points that press from
  outside are where they belong, and do not open windows. Windows that do not contain any points (in the
  intersection with their body) are removed.
* *Tension*: a town attracts the members of its class that are outside of it. If the other forces hold such a
  point back, the compensated part of the attraction is the tension of the point. Where enough members of a
  class are stuck, a new *house* is created. Only if houses can be created, houses that do not contain any
  points are removed, but never the last one of a town.

New shapes are small boxes that are simply put where the stuck points are, regardless of which other points are
there. It is up to the training to adapt them. Windows are fitted to their stuck points, and only extend further
into the direction in which these points push.

Every point has a *momentum*, the average of its past movements (as vectors), in which old movements fade. Back
and forth movements, which all points make since the embeddings are computed by the same network, mostly cancel
out. A point is *stuck* if its pressure (or tension) was high over some time and if its momentum has faded. Many
points that only touch a shape lightly do not have any effect. Optionally, the momentum also acts as a force
(*inertia*) that keeps points moving. This force contributes to the pressure and the tension of a point that is
stopped. It fades in the course of the training: otherwise, it would accelerate all points more and more as soon
as the other forces become small.

The regions of classes and roles are treated in exactly the same way. Only the particles differ: for roles, they are
pairs of objects at the concatenation of their embeddings, and the total force on a pair is the concatenation of the
total forces on both objects. Pairs of objects of different pizzas are hardly ever in the same batch, so their
pressure is updated at every check, with the average forces on their objects (:class:`ObjectForces`). Unknown labels
do not cause any pressure.

Only the labels of the points are used, no ontology axioms.
"""

import typing

import torch

from potemkin.models.town_model import MAX_ELEMENTS, GeometryNet


def house_repulsion(net: GeometryNet, points: torch.Tensor) -> torch.Tensor:
    """The force of every house on every point if the point does not belong to its class.

    For negative examples, the loss of :class:`potemkin.loss.town_loss.SoftContainmentLoss` is the sum of
    ``-log(1 - house(x))`` over all houses. The force is the negative gradient of one of these summands.

    :return: (points x classes x houses x dimensions) tensor
    """
    classes, houses = net.town_frame_tensor.shape[:2]
    with torch.enable_grad():
        x = points.detach()[:, None, None, :].expand(-1, classes, houses, -1).clone().requires_grad_()
        energy = -net.log_house_complement(x, detach=True).sum()
        return -torch.autograd.grad(energy, x)[0]


def town_attraction(net: GeometryNet, points: torch.Tensor) -> torch.Tensor:
    """The force of every town on every point if the point belongs to its class, i.e. the negative gradient of
    ``-log(town(x))``.

    :return: (points x classes x dimensions) tensor
    """
    with torch.enable_grad():
        x = points.detach()[:, None, :].expand(-1, net.town_frame_tensor.shape[0], -1).clone().requires_grad_()
        return torch.autograd.grad(net.log_town(x, detach=True).sum(), x)[0]


def compensated(force: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
    """The part ``min(|F|, max(0, -(F_total - F) · F / |F|))`` of a force that is compensated by all others."""
    norm = force.norm(dim=-1)
    direction = force / norm.clamp(min=1e-12).unsqueeze(-1)
    return torch.minimum(norm, torch.relu(-((total - force) * direction).sum(dim=-1)))


def _non_members(targets: torch.Tensor, known: typing.Optional[torch.Tensor]) -> torch.Tensor:
    return ~targets.bool() if known is None else ~targets.bool() & known


def pressure(net: GeometryNet, points: torch.Tensor, targets: torch.Tensor, total_force: torch.Tensor,
             known: typing.Optional[torch.Tensor] = None) -> torch.Tensor:
    """Pressure of non-members on houses in units of the maximal force ``1 / τ`` of a single face.

    :param targets: (points x classes) labels
    :param total_force: (points x dimensions) sum of all forces, in the same units as ``house_repulsion``
    :param known: (points x classes) mask of the labels that are known (default: all)
    :return: (points x classes x houses) tensor
    """
    result = compensated(house_repulsion(net, points), total_force[:, None, None, :])
    return net.temperature * result * _non_members(targets, known).unsqueeze(-1)


def tension(net: GeometryNet, points: torch.Tensor, targets: torch.Tensor,
            total_force: torch.Tensor) -> torch.Tensor:
    """Tension of members that are outside of their town, in the same units as :func:`pressure`.

    :return: (points x classes) tensor
    """
    frames, windows = net.box_membership(points)
    outside = ~(frames & ~windows.any(dim=-1)).any(dim=-1)
    result = compensated(town_attraction(net, points), total_force[:, None, :])
    return net.temperature * result * (targets.bool() & outside)


class ShapeDynamics:
    """Creates and removes shapes of the towns of a :class:`GeometryNet`. As in the paper, a town can have any
    finite number of houses, and a house any finite number of windows: the network grows if necessary. The points
    are the particles, i.e. objects (for classes) or pairs of objects (for roles).

    :param num_points: number of training points
    :param windows: start without windows, and create and remove them (pressure)
    :param houses: start with one house per town, and create and remove them (tension)
    :param min_points: number of stuck points close to each other that is required for a new shape
    :param min_force: average pressure or tension above which a point can be stuck
    :param momentum: factor for the previous momentum of a point at every check
    :param still_speed: a point can only be stuck if its momentum (in units of movement per check) is at most this
    :param inertia: initial strength of the force in the direction of the momentum (0: off), see
        :meth:`inertia_loss`
    :param inertia_decay: factor for the strength of this force at every check
    :param decay: factor for the previous values of pressure and tension whenever a point is seen again (the
        averages start at 0, i.e. forces have to last for some time)
    :param radius: points within this (maximum norm) distance of a point are close to it
    :param size: distance of the faces of a new house to its centre, and of a new window to its stuck points in
        the direction in which they push, in multiples of the temperature
    :param fit: distance of all other faces of a new window to its stuck points, in multiples of the temperature.
        Smaller windows exclude fewer members. But the soft containment is a product over all faces, i.e. windows
        hardly have any effect if this is too small, in particular in high dimensions.
    :param patience: shapes are removed if they were empty in this many consecutive checks
    """

    def __init__(self, net: GeometryNet, num_points: int, windows: bool = True, houses: bool = False,
                 min_points: int = 5, min_force: float = 0.1, momentum: float = 0.7, still_speed: float = 0.075,
                 inertia: float = 0.0, inertia_decay: float = 0.9, decay: float = 0.7, radius: float = 0.3,
                 size: float = 4.0, fit: float = 3.0, patience: int = 3):
        self.net, self.windows, self.houses = net, windows, houses
        self.min_points, self.min_force, self.decay = min_points, min_force, decay
        self.momentum_decay, self.still_speed = momentum, still_speed
        self.inertia, self.inertia_decay = inertia, inertia_decay
        self.radius, self.size, self.fit, self.patience = radius, size, fit, patience
        if windows:
            net.window_active.fill_(False)
        if houses:
            net.house_active.fill_(False)
            net.house_active[:, 0] = True
        device = net.house_active.device
        self.pressure = torch.zeros((num_points,) + net.house_active.shape, device=device) if windows else None
        self.tension = torch.zeros((num_points, len(net.house_active)), device=device) if houses else None
        self.previous = None  # the embeddings of all points in the last check
        self.momentum = None  # (points x dimensions), known after the second check
        self.empty_houses = torch.zeros_like(net.house_active, dtype=torch.long)
        self.empty_windows = torch.zeros_like(net.window_active, dtype=torch.long)

    @torch.no_grad()
    def update(self, ids: torch.Tensor, points: torch.Tensor, targets: torch.Tensor, total_force: torch.Tensor,
               known: typing.Optional[torch.Tensor] = None):
        """Update the averages with the forces on the points of a batch.

        :param ids: indices of the points of the batch among all training points
        :param known: see :func:`pressure`
        """
        for chunk in torch.arange(len(ids), device=ids.device).split(self._chunk_size()):
            i, args = ids[chunk], (self.net, points[chunk], targets[chunk], total_force[chunk])
            if self.pressure is not None:
                value = pressure(*args, None if known is None else known[chunk])
                self.pressure[i] = self.decay * self.pressure[i] + (1 - self.decay) * value
            if self.tension is not None:
                self.tension[i] = self.decay * self.tension[i] + (1 - self.decay) * tension(*args)

    def inertia_loss(self, ids: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """A loss that pushes every point of a batch with the force ``inertia * momentum / τ²``. Like the
        containment losses, it is averaged over points and classes, so that all forces have the same units.

        :param points: embeddings with gradients
        """
        if not self.inertia or self.momentum is None:
            return points.new_zeros(())
        force = self.inertia * self.momentum[ids] / self.net.temperature ** 2
        return -torch.sum(force * points) / (len(points) * len(self.net.house_active))

    @torch.no_grad()
    def check(self, points: torch.Tensor, labels: torch.Tensor,
              optimizer: typing.Optional[torch.optim.Optimizer] = None,
              known: typing.Optional[torch.Tensor] = None) -> dict:
        """Remove empty shapes and create new ones.

        :param points: the current embeddings of *all* training points
        :param labels: their labels
        :param optimizer: its state (e.g. momentum) is reset for new shapes
        :param known: see :func:`pressure`
        """
        net, labels = self.net, labels.bool()
        stats = {}
        not_moving = torch.zeros(len(points), dtype=torch.bool, device=points.device)
        if self.previous is not None:
            movement = points - self.previous
            if self.momentum is None:
                self.momentum = movement
            else:
                self.momentum = self.momentum_decay * self.momentum + (1 - self.momentum_decay) * movement
                speed = self.momentum.norm(dim=-1)
                not_moving = speed <= self.still_speed
                stats["median_speed"] = float(speed.median())
                self.inertia *= self.inertia_decay
                stats["inertia"] = self.inertia
        self.previous = points.clone()
        stats["still"] = float(not_moving.float().mean())

        self._remove_empty(points, stats)
        for name, average, create in (("window", self.pressure, self._create_window),
                                      ("house", self.tension, self._create_house)):
            if average is None:
                continue
            stuck = (average >= self.min_force) & not_moving.view(-1, *[1] * (average.dim() - 1))
            if name == "window":
                stuck &= self._in_house(points)
            stats[f"stuck_{name}"] = int(stuck.sum())
            counts = dict(created=0)
            if name == "window":
                stats.update(members_cut=0, others_cut=0)
            for index in torch.nonzero(stuck.sum(dim=0) >= self.min_points).tolist():
                group = self._largest_group(points, torch.nonzero(stuck[(slice(None), *index)]).flatten())
                if len(group) < self.min_points:
                    continue
                before = self._in_house(points, index) if name == "window" else None
                if not create(*index, group, points, optimizer):
                    continue
                counts["created"] += 1
                if name == "window":
                    cut = before & ~self._in_house(points, index)
                    members = labels[:, index[0]]
                    stats["members_cut"] += int((cut & members).sum())
                    stats["others_cut"] += int((cut & _non_members(labels, known)[:, index[0]]).sum())
            stats.update({f"{name}s_{k}": v for k, v in counts.items()})
        stats["houses"] = int(net.house_active.sum())
        stats["windows"] = int((net.window_active & net.house_active.unsqueeze(-1)).sum())
        return stats

    def _chunk_size(self):
        """Number of points that are processed at once. It only depends on the size of the network to save memory."""
        return min(1024, max(1, MAX_ELEMENTS // max(1, self.net.town_frame_tensor[..., 0, :].numel(),
                                                    self.net.town_windows_tensor[..., 0, :].numel())))

    def _in_house(self, points, index=None):
        """Which houses (or the house ``index``) contain which points, without their windows?"""
        if index is not None:
            index = tuple(index)  # a list would select several classes
            boxes = self.net.town_frame_tensor[index].unsqueeze(0), self.net.town_windows_tensor[index]
            (body,), windows = [((b.min(dim=-2)[0].unsqueeze(1) <= points)
                                 & (points <= b.max(dim=-2)[0].unsqueeze(1))).all(dim=-1) for b in boxes]
            in_window = (windows & self.net.window_active[index].unsqueeze(1)).any(dim=0)
            return body & self.net.house_active[index] & ~in_window
        result = []
        for chunk in points.split(self._chunk_size()):
            frames, windows = self.net.box_membership(chunk)
            result.append(frames & ~windows.any(dim=-1))
        return torch.cat(result)

    def _largest_group(self, points, indices, limit=4096):
        """The points within the radius of the point that has most neighbours, starting with this point."""
        indices = indices[torch.randperm(len(indices), device=indices.device)[:limit]]
        distances = torch.cdist(points[indices], points[indices], p=float("inf"))
        row = distances[(distances <= self.radius).sum(dim=1).argmax()]
        order = row.argsort()
        return indices[order[row[order] <= self.radius]]

    def _remove_empty(self, points, stats):
        net = self.net
        house_used = torch.zeros_like(net.house_active)
        window_used = torch.zeros_like(net.window_active)
        for chunk in points.split(self._chunk_size()):
            frames, windows = net.box_membership(chunk)
            house_used |= frames.any(dim=0)
            window_used |= (frames.unsqueeze(-1) & windows).any(dim=0)
        self.empty_houses = torch.where(house_used, 0, self.empty_houses + 1)
        self.empty_windows = torch.where(window_used, 0, self.empty_windows + 1)
        if self.houses:
            remove = net.house_active & (self.empty_houses >= self.patience)
            # Never remove the last house of a town: keep the one that was used most recently.
            for c in torch.nonzero((net.house_active & ~remove).sum(dim=1) == 0).flatten().tolist():
                age = torch.where(net.house_active[c], self.empty_houses[c], torch.iinfo(torch.long).max)
                remove[c, age.argmin()] = False
            net.house_active &= ~remove
            stats["houses_removed"] = int(remove.sum())
        if self.windows:
            remove = net.window_active & (
                (self.empty_windows >= self.patience) | ~net.house_active.unsqueeze(-1))
            net.window_active &= ~remove
            stats["windows_removed"] = int(remove.sum())

    def _window_box(self, inside, push):
        """A box around the points ``inside`` that extends further into the direction ``push``."""
        push = push / push.abs().max().clamp(min=1e-12)
        fit, extra = self.fit * self.net.temperature, (self.size - self.fit) * self.net.temperature
        return (inside.min(dim=0)[0] - fit + extra * push.clamp(max=0),
                inside.max(dim=0)[0] + fit + extra * push.clamp(min=0))

    def _add_slots(self, optimizer, houses=0, windows=0):
        self.net.add_slots(houses, windows, optimizer)
        pad = torch.nn.functional.pad
        self.empty_houses = pad(self.empty_houses, (0, houses))
        self.empty_windows = pad(self.empty_windows, (0, windows, 0, houses))
        if self.pressure is not None:
            self.pressure = pad(self.pressure, (0, houses))

    def _set(self, parameter, index, box, optimizer):
        parameter[index] = torch.stack(box)
        if optimizer is not None:
            for value in optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(value) and value.shape == parameter.shape:
                    value[index] = 0

    def _create_window(self, c, h, group, points, optimizer):
        net = self.net
        if not net.house_active[c, h]:
            return False
        if net.window_active[c, h].all():
            self._add_slots(optimizer, windows=1)
        free = torch.nonzero(~net.window_active[c, h]).flatten()
        # The points push against the repulsion of the house, so this is where the window has to lead.
        box = self._window_box(points[group], -house_repulsion(net, points[group])[:, c, h].mean(dim=0))
        w = int(free[0])
        self._set(net.town_windows_tensor, (c, h, w), box, optimizer)
        net.window_active[c, h, w] = True
        self.empty_windows[c, h, w] = 0
        # The points in the window are released
        self.pressure[((box[0] <= points) & (points <= box[1])).all(dim=-1), c, h] = 0
        return True

    def _create_house(self, c, group, points, optimizer):
        net = self.net
        if net.house_active[c].all():
            self._add_slots(optimizer, houses=1)
        free = torch.nonzero(~net.house_active[c]).flatten()
        size = self.size * net.temperature
        box = points[group[0]] - size, points[group[0]] + size
        h = int(free[0])
        self._set(net.town_frame_tensor, (c, h), box, optimizer)
        net.house_active[c, h] = True
        self.empty_houses[c, h] = 0
        if self.windows:
            net.window_active[c, h] = False
            self.pressure[:, c, h] = 0
        self.tension[((box[0] <= points) & (points <= box[1])).all(dim=-1), c] = 0
        return True


class ObjectForces:
    """Average total forces on all objects, for pairs of objects that are not in the same batch."""

    def __init__(self, num_objects: int, dim: int, decay: float, device=None):
        self.decay = decay
        self.force = torch.zeros((num_objects, dim), device=device)
        self.seen = torch.zeros(num_objects, dtype=torch.bool, device=device)

    @torch.no_grad()
    def update(self, ids: torch.Tensor, total_force: torch.Tensor):
        """Update the averages with the forces on the objects of a batch. They start with the first value."""
        decay = torch.where(self.seen[ids], self.decay, 0.0).unsqueeze(-1)
        self.force[ids] = decay * self.force[ids] + (1 - decay) * total_force
        self.seen[ids] = True
