"""Representation of roles (Section 3 of the paper).

A role ``r`` is interpreted as ``(Ω^r, α^r, β^r)`` where ``Ω^r`` is a composite
region in the relation space ``Δ^R`` and ``α^r, β^r : Δ^R → Δ^C`` are mappings.
Intuitively, a point ``p ∈ Ω^r`` represents the pair ``(α^r(p), β^r(p))``.

For boxes, ``α^r`` and ``β^r`` are affine maps whose matrices have at most
one non-zero entry per row; the matrix of ``α^r`` additionally has at most one
non-zero entry per column. Then images under ``α^r`` and preimages under
``β^r`` of boxes are boxes again.
"""

from potemkin.towns.geometry import House, Town
from potemkin.towns.shape import AxisAlignedAffineMap, Box, Shape


def image_house(mapping: AxisAlignedAffineMap, house: House) -> House:
    """Image of a house under an axis-aligned affine map (e.g. a projection):

    ``f((B, W)) = (f[B], {f[B ∩ w] | w ∈ W, B ∩ f⁻¹[f[B ∩ w]] ⊆ w})``

    Images do not commute with set difference. Only cut-outs that remove
    whole fibres of ``f`` are kept. This is exact unless several cut-outs
    jointly cover a fibre; otherwise the result over-approximates the true
    image.
    """
    body = house.body
    cutouts = set()
    for w in house.cutouts:
        image = mapping.image(body.intersection(w))
        if image.is_empty():
            continue
        if w.contains_shape(body.intersection(mapping.preimage(image))):
            cutouts.add(image)
    return House(mapping.image(body), cutouts)


def image_town(mapping: AxisAlignedAffineMap, town: Town) -> Town:
    return Town(image_house(mapping, h) for h in town.houses if not h.is_empty()).simplify()


class Role:
    def __init__(self, omega: Town, alpha: AxisAlignedAffineMap, beta: AxisAlignedAffineMap):
        if not alpha.supports_images:
            raise ValueError("α^r must have at most one non-zero entry per row and column.")
        if alpha.in_dim != beta.in_dim or alpha.out_dim != beta.out_dim:
            raise ValueError("α^r and β^r must both map Δ^R to Δ^C.")
        self.omega = omega
        self.alpha = alpha
        self.beta = beta

    # ------------------------------------------------------------------ #
    # γ^r: Δ^C -> regions of Δ^R
    # ------------------------------------------------------------------ #
    def gamma_house(self, house: House) -> Town:
        """``γ^r(H) = {(β⁻¹[B_H], {β⁻¹[w] | w ∈ W_H})} ⊙ Ω^r``"""
        preimage = House(self.beta.preimage(house.body), {self.beta.preimage(w) for w in house.cutouts})
        return Town([preimage]) & self.omega

    def gamma(self, town: Town) -> Town:
        """``γ^r`` extended to composite regions (preimages commute with unions)."""
        result = Town()
        for house in town.houses:
            result = result | self.gamma_house(house)
        return result

    # ------------------------------------------------------------------ #
    # α^r: regions of Δ^R -> regions of Δ^C
    # ------------------------------------------------------------------ #
    def alpha_house(self, house: House) -> House:
        """``α^r((B, W))``, see :func:`image_house`."""
        return image_house(self.alpha, house)

    def alpha_town(self, town: Town) -> Town:
        return image_town(self.alpha, town)

    # ------------------------------------------------------------------ #
    # Restrictions
    # ------------------------------------------------------------------ #
    def exists(self, town: Town, domain: Shape) -> Town:
        """``(∃r.X) = α^r(γ^r(X)) ⊙ {(Δ^C, ∅)}``"""
        return self.alpha_town(self.gamma(town)) & Town.top(domain)

    def forall(self, town: Town, domain: Shape) -> Town:
        """``(∀r.X) = ¬α^r(γ^r(¬X))``"""
        return self.alpha_town(self.gamma(town.complement(domain))).complement(domain)

    def successors_of(self, point) -> Town:
        """``γ^r`` applied to a single point of ``Δ^C`` (its fibre in ``Ω^r``)."""
        return self.gamma(Town([House(Box.point(point))]))
