import torch

class DistanceLoss(torch.nn.Module):


    def forward(self, input, target):
        """
        Compute a distance-based loss for towns.
        For false-positives: The point resides within a frame but not in a window. The loss is therefore
        :param input:
        :param target:
        :return:
        """

        frame_containment = input["crisp_frame_containment"]
        inner_frame_distances_when_inside = input["inner_frame_distance"]*frame_containment
        outer_frame_distances_when_outside = input["outer_frame_distance"]*(1-frame_containment)
        house_containment = input["crisp_house_containment"]
        containment = input["crisp_containment"].unsqueeze(-1)
        inner_window_distances_when_inside = torch.sum(input["inner_window_distances"] * input["crisp_window_containment"],
                                           dim=-1) * frame_containment
        outer_window_distances_when_outside = torch.sum(input["outer_window_distances"] * (1 - input["crisp_window_containment"]),
                                           dim=-1) * frame_containment
        belongs = target.unsqueeze(-1)
        fn_loss = torch.min(belongs * (1 - containment) * (outer_frame_distances_when_outside + inner_window_distances_when_inside), dim=-1)[0]
        fp_loss = torch.max((~belongs) * containment * (inner_frame_distances_when_inside + outer_window_distances_when_outside), dim=-1)[0]

        return torch.mean(fp_loss+fn_loss)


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

    def forward(self, input, target):
        target = target.float()
        loss = -(self.pos_weight * target * input["log_containment"] + (1 - target) * input["log_non_containment"])
        return torch.mean(loss)
