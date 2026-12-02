"""CNN object encoder + town models for concepts and roles.

* Every object crop is embedded as a point in the concept space ``R^n``.
* Every class of the ontology is a town (composite region) in ``R^n``.
* Every role ``r`` is a town ``Ω^r`` in the relation space ``R^{2n}``, with
  ``α^r`` and ``β^r`` the projections onto the first and last ``n``
  coordinates. A pair of objects ``(a, b)`` is then represented by the point
  ``(a, b)`` and ``r(a, b)`` holds iff this point lies in ``Ω^r``.
"""

import typing

import torch

from potemkin.alc import ShapeModel
from potemkin.models.town_model import GeometryNet
from potemkin.towns.roles import Role
from potemkin.towns.shape import AxisAlignedAffineMap, Box


class ObjectEncoder(torch.nn.Module):
    def __init__(self, dim: int, channels=(32, 64, 128), hidden: int = 128, bound: float = 3.0):
        super().__init__()
        # Embeddings are kept inside (-bound, bound)^n, the region in which the class regions are initialised.
        self.bound = bound
        layers, in_channels = [], 3
        for c in channels:
            layers += [
                torch.nn.Conv2d(in_channels, c, kernel_size=3, padding=1),
                torch.nn.BatchNorm2d(c),
                torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
            ]
            in_channels = c
        layers += [torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten()]
        self.cnn = torch.nn.Sequential(*layers)
        self.head = torch.nn.Sequential(
            torch.nn.Linear(in_channels + 4, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, dim),
        )

    def forward(self, crops: torch.Tensor, geoms: torch.Tensor) -> torch.Tensor:
        x = self.cnn(crops.float() / 127.5 - 1)
        return self.bound * torch.tanh(self.head(torch.cat((x, geoms), dim=-1)))


class PizzaTownModel(torch.nn.Module):
    def __init__(self, classes: typing.Sequence[str], roles: typing.Sequence[str], dim: int = 8,
                 houses: int = 1, cutouts: int = 0, role_houses: typing.Optional[int] = None,
                 role_cutouts: typing.Optional[int] = None):
        """All towns (of classes and roles) have one house and no cut-outs. Others are only created during the
        training. The numbers of houses and cut-outs are only given to load checkpoints."""
        super().__init__()
        role_houses = houses if role_houses is None else role_houses
        role_cutouts = cutouts if role_cutouts is None else role_cutouts
        self.classes = list(classes)
        self.roles = list(roles)
        self.dim = dim
        self.encoder = ObjectEncoder(dim)
        self.concepts = GeometryNet(dim, len(self.classes), num_houses_per_class=houses,
                                    num_windows_per_house=cutouts)
        self.relations = GeometryNet(2 * dim, len(self.roles), num_houses_per_class=role_houses,
                                     num_windows_per_house=role_cutouts)

    def config(self) -> dict:
        return dict(
            classes=self.classes, roles=self.roles, dim=self.dim,
            houses=self.concepts.town_frame_tensor.shape[1], cutouts=self.concepts.town_windows_tensor.shape[2],
            role_houses=self.relations.town_frame_tensor.shape[1],
            role_cutouts=self.relations.town_windows_tensor.shape[2],
        )

    def embed(self, crops, geoms):
        return self.encoder(crops, geoms)

    def forward(self, crops, geoms, pairs=None):
        embeddings = self.embed(crops, geoms)
        out = dict(embeddings=embeddings, concepts=self.concepts(embeddings))
        if pairs is not None and len(pairs):
            out["roles"] = self.relations(torch.cat((embeddings[pairs[:, 0]], embeddings[pairs[:, 1]]), dim=-1))
        return out

    def to_shape_model(self, individuals: typing.Mapping[str, torch.Tensor] = None) -> ShapeModel:
        """Export the learned regions as a symbolic S-model (see :mod:`potemkin.alc`)."""
        alpha = AxisAlignedAffineMap.projection(2 * self.dim, range(self.dim))
        beta = AxisAlignedAffineMap.projection(2 * self.dim, range(self.dim, 2 * self.dim))
        return ShapeModel(
            Box.universe(self.dim),
            Box.universe(2 * self.dim),
            concepts=dict(zip(self.classes, self.concepts.to_towns())),
            roles={r: Role(t, alpha, beta) for r, t in zip(self.roles, self.relations.to_towns())},
            individuals={k: v.detach().cpu() for k, v in (individuals or {}).items()},
        )
