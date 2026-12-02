"""Turn a Pizzaiolo dataset into objects (crops), class labels and role pairs.

Every pizza yields the following objects, each with a bounding box:

* the pizza itself (the whole image),
* every topping instance (one bounding box each),
* the base and the flag of the country of origin (if any).

The crop of each object is masked with the object's segmentation, so that
e.g. the pizza and its base, which have almost the same bounding box, look
different. Crops are resized to a fixed size; the original (normalised) box
is kept as additional geometric input.
"""

import ast
import json
import os
import typing

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from potemkin.pizza.ontology import PizzaOntology

CACHE_NAME = "potemkin_cache_{size}.pt"


def _ontology_path(dataset_dir: str) -> str:
    ontology_dir = os.path.join(dataset_dir, "ontology")
    return os.path.join(ontology_dir, sorted(os.listdir(ontology_dir))[0])


def load_ontology(dataset_dir: str) -> PizzaOntology:
    return PizzaOntology(_ontology_path(dataset_dir))


def _union_box(boxes):
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def _crop(image: torch.Tensor, mask: typing.Optional[torch.Tensor], box, size: int) -> torch.Tensor:
    x, y, w, h = (int(v) for v in box)
    w, h = max(w, 1), max(h, 1)
    patch = image[:, y:y + h, x:x + w].float()
    if mask is not None:
        patch = patch * mask[y:y + h, x:x + w].unsqueeze(0)
    patch = F.interpolate(patch.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False)
    return patch.squeeze(0).round().clamp(0, 255).to(torch.uint8)


def preprocess(dataset_dir: str, ontology: PizzaOntology = None, crop_size: int = 64, cache: bool = True) -> dict:
    """Load (and cache) all objects of a Pizzaiolo dataset."""
    cache_path = os.path.join(dataset_dir, CACHE_NAME.format(size=crop_size))
    if cache and os.path.exists(cache_path):
        return torch.load(cache_path)
    ontology = ontology or load_ontology(dataset_dir)
    classes, roles = ontology.class_names, ontology.role_names
    class_index = {c: i for i, c in enumerate(classes)}
    role_index = {r: i for i, r in enumerate(roles)}

    with open(os.path.join(dataset_dir, "labels", "concepts.json")) as f:
        segment_ids = {name: int(i) for i, name in json.load(f).items()}
    df = pd.read_csv(os.path.join(dataset_dir, "csv", "pizzaiolo_dataset.csv"), keep_default_na=False)

    crops, geoms, labels, kinds, offsets, pairs = [], [], [], [], [0], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Preprocessing {dataset_dir}"):
        image = torch.from_numpy(np.array(Image.open(os.path.join(dataset_dir, "images", row.img_name)).convert("RGB")))
        image = image.permute(2, 0, 1)
        height, width = image.shape[1:]
        segmentation = torch.from_numpy(
            np.loadtxt(os.path.join(dataset_dir, "labels", row.segmentation_name), dtype=np.int64))
        with open(os.path.join(dataset_dir, "labels", row.boxes_name)) as f:
            boxes = json.load(f)

        base, country = row.hasBase or None, row.hasCountryOfOrigin or None
        toppings = [(t, b) for t in ast.literal_eval(row.hasTopping) for b in boxes.get(t, [])]
        scene, index = ontology.pizza_scene([t for t, _ in toppings], base if base in boxes else None,
                                            country if country in boxes else None)
        memberships, extensions = ontology.labels(scene)

        # Visible objects: (scene index, kind, segment name, box)
        objects = [(index["pizza"], "pizza", None, [0, 0, width, height])]
        objects += [(i, "topping", t, b) for i, (t, b) in zip(index["toppings"], toppings)]
        if index["base"] is not None:
            objects.append((index["base"], "base", base, _union_box(boxes[base])))
        if index["country"] is not None:
            objects.append((index["country"], "country", country, _union_box(boxes[country])))

        local = {scene_i: k for k, (scene_i, *_) in enumerate(objects)}
        for scene_i, kind, segment, box in objects:
            mask = None if segment is None else (segmentation == segment_ids[segment]).float()
            crops.append(_crop(image, mask, box, crop_size))
            geoms.append(torch.tensor(box, dtype=torch.float) / torch.tensor([width, height, width, height]))
            label = torch.zeros(len(classes), dtype=torch.bool)
            label[[class_index[c] for c in memberships[scene_i]]] = True
            labels.append(label)
            kinds.append(kind)
        for role, ext in extensions.items():
            for a, b in ext:
                if a in local and b in local:
                    pairs.append((len(offsets) - 1, role_index[role], local[a], local[b]))
        offsets.append(offsets[-1] + len(objects))

    data = dict(
        crops=torch.stack(crops),
        geoms=torch.stack(geoms),
        labels=torch.stack(labels),
        kinds=kinds,
        offsets=torch.tensor(offsets),
        role_pairs=torch.tensor(pairs, dtype=torch.long).reshape(-1, 4),
        classes=classes,
        roles=roles,
        refs=list(df.ref),
        types=list(df.type),
    )
    if cache:
        torch.save(data, cache_path)
    return data


def all_pairs(data: dict):
    """All ordered pairs of distinct objects of the same pizza, in the same order as in :class:`PizzaDataset`.

    :return: (pairs x 2) indices of the objects, (pairs x roles) labels, and the offsets of the pairs of all pizzas
    """
    dataset = PizzaDataset(data)
    pairs, labels, offsets = [], [], [0]
    for i in range(len(dataset)):
        item = dataset[i]
        pairs.append(item["pairs"] + data["offsets"][i])
        labels.append(item["pair_labels"])
        offsets.append(offsets[-1] + len(pairs[-1]))
    return torch.cat(pairs), torch.cat(labels), torch.tensor(offsets)


def cross_pairs(data: dict, count: int = 50_000, seed: int = 0):
    """A fixed selection of about ``count`` random pairs of objects of different pizzas.

    As most objects are toppings, 80% of them are pairs of a pizza and any object (half of them in each direction),
    and 10% are pairs of two pizzas. They only have known labels if they are known to be unrelated, see
    :class:`potemkin.loss.region_loss.ObservedRelations`.

    :return: (pairs x 2) indices of the objects, (pairs x roles) mask of known labels (all of them are negative)
    """
    generator = torch.Generator().manual_seed(seed)
    offsets, labels = data["offsets"], data["labels"].bool()
    n, roles = len(labels), len(data["roles"])
    sizes = offsets[1:] - offsets[:-1]
    pizza = torch.repeat_interleave(torch.arange(len(sizes)), sizes)
    types, kind = torch.unique(labels, dim=0, return_inverse=True)
    p, r, a, b = data["role_pairs"].T
    a, b = offsets[p] + a, offsets[p] + b
    a, b, r = a[a != b], b[a != b], r[a != b]
    successor = torch.zeros((n, len(types), roles), dtype=torch.bool)
    predecessor = torch.zeros_like(successor)
    successor[a, kind[b], r] = True
    predecessor[b, kind[a], r] = True

    def pick(pool, size):
        return pool[torch.randint(len(pool), (size,), generator=generator)]

    objects, pizzas = torch.arange(n), offsets[:-1]  # the pizza is the first object of every scene
    parts = [(pizzas, objects, .4), (objects, pizzas, .4), (pizzas, pizzas, .1), (objects, objects, .1)]
    pairs = torch.cat([torch.stack((pick(s, int(share * count)), pick(t, int(share * count))), dim=1)
                       for s, t, share in parts])
    pairs = torch.unique(pairs[pizza[pairs[:, 0]] != pizza[pairs[:, 1]]], dim=0)
    return pairs, ~successor[pairs[:, 0], kind[pairs[:, 1]]] & ~predecessor[pairs[:, 1], kind[pairs[:, 0]]]


class PizzaDataset(torch.utils.data.Dataset):
    """One item per pizza: all its objects and all ordered pairs of distinct objects."""

    def __init__(self, data: dict):
        self.data = data
        self.num_roles = len(data["roles"])
        self._pairs = {}
        for pizza, role, a, b in data["role_pairs"].tolist():
            self._pairs.setdefault(pizza, []).append((role, a, b))

    def __len__(self):
        return len(self.data["offsets"]) - 1

    def __getitem__(self, idx):
        start, end = self.data["offsets"][idx].item(), self.data["offsets"][idx + 1].item()
        n = end - start
        a, b = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        keep = a != b
        pairs = torch.stack((a[keep], b[keep]), dim=-1)
        role_labels = torch.zeros((n, n, self.num_roles), dtype=torch.bool)
        for role, i, j in self._pairs.get(idx, []):
            role_labels[i, j, role] = True
        return dict(
            crops=self.data["crops"][start:end],
            geoms=self.data["geoms"][start:end],
            labels=self.data["labels"][start:end],
            pairs=pairs,
            pair_labels=role_labels[keep],
            pizza=idx,
        )


def collate(items):
    offsets = np.cumsum([0] + [len(item["crops"]) for item in items])
    return dict(
        crops=torch.cat([item["crops"] for item in items]),
        geoms=torch.cat([item["geoms"] for item in items]),
        labels=torch.cat([item["labels"] for item in items]),
        pairs=torch.cat([item["pairs"] + int(o) for item, o in zip(items, offsets)]),
        pair_labels=torch.cat([item["pair_labels"] for item in items]),
        pizza_offsets=torch.tensor(offsets),
        pizzas=torch.tensor([item["pizza"] for item in items]),
    )
