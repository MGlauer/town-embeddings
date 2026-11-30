import torch


def _mean(loss, mask=None):
    """Mean over all entries for which ``mask`` is true (default: all)."""
    if mask is None:
        return torch.mean(loss)
    return torch.sum(loss * mask) / torch.clamp(torch.sum(mask), min=1)


class DistanceLoss(torch.nn.Module):
    """Distance-based loss for towns.

    The loss of a point and a town is the distance by which the point (or the region) has to move
    until the point is classified correctly *with a margin*. The margin is part of the distances
    computed by :class:`potemkin.models.town_model.GeometryNet`: outer distances refer to shrunk
    boxes, inner distances to enlarged ones. Hence, points that are classified correctly but lie
    close to a boundary are still pushed away from it. Without this, points oscillate around the
    boundaries if embeddings and regions are trained together.
    """

    def forward(self, input, target, mask=None):
        """
        :param input: output of ``GeometryNet``
        :param target: (points x classes) tensor, true iff the point belongs to the class
        :param mask: optional tensor of the same shape, false for unknown targets that are to be ignored
        """
        belongs = target.unsqueeze(-1).float()

        # To be in a house, a point must be inside its frame and outside *all* of its windows.
        # To be in a town, being in the closest house is enough.
        enter_house = input["outer_frame_distance"] + torch.sum(input["inner_window_distances"], dim=-1)
        fn_loss = torch.min(belongs * enter_house, dim=-1)[0]

        # To be outside a house, a point must be outside its frame or inside *one* of its windows,
        # whichever is closer. To be outside a town, it must be outside of all houses.
        leave_house = input["inner_frame_distance"]
        if input["outer_window_distances"].shape[-1]:
            leave_house = torch.minimum(leave_house, torch.min(input["outer_window_distances"], dim=-1)[0])
        fp_loss = torch.sum((1 - belongs) * leave_house, dim=-1)

        return _mean(fp_loss + fn_loss, mask)


class SoftContainmentLoss(torch.nn.Module):
    """Binary cross-entropy on the soft containment computed by :class:`GeometryNet`.

    A box contains a point with "probability" ``prod_d σ((p_d - l_d)/τ) σ((u_d - p_d)/τ)``. A house contains
    it if its body does and none of its cut-outs does, and a town if at least one of its houses does
    (treated as independent events). Far away from a box, ``-log σ`` grows linearly with the distance, so
    this loss behaves like a distance loss but is smooth and considers all houses and cut-outs at once.

    :param pos_weight: weight of positive examples (useful if positives are rare).
    """

    def __init__(self, pos_weight: float = 1.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, input, target, mask=None):
        target = target.float()
        loss = -(self.pos_weight * target * input["log_containment"] + (1 - target) * input["log_non_containment"])
        return _mean(loss, mask)
