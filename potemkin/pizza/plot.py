"""Plot the embedded objects of a dataset (e.g. the validation set) in two dimensions.

The concept space ``R^n`` is projected onto two of its coordinates. Since the
projection is an axis-aligned map, the class regions can be projected exactly
like ``α^r`` in the paper (see :func:`potemkin.towns.roles.image_house`):
bodies are projected, and cut-outs are kept only where they remove whole
fibres. The drawn regions are therefore the (possibly over-approximated)
images of the classes' composite regions.

Points are coloured by their true class; points the model misclassifies with
respect to that class are drawn as crosses.

Usage::

    python -m potemkin.pizza.plot --checkpoint model.pt --data data/pizza/val --out val.png
    python -m potemkin.pizza.plot --checkpoint model.pt --data data/pizza/val --out val.html

The second variant (``.html``) writes an interactive plot: every class of the
ontology has a legend entry that toggles its points and its region (click),
or shows only this class (double click). A dropdown switches between pairs of
dimensions, and hovering over a point shows which object of which pizza it is.
"""

import argparse
import itertools
import typing

import matplotlib
import torch
from matplotlib import pyplot as plt

from potemkin.pizza.evaluate import predict
from potemkin.towns.roles import image_town
from potemkin.towns.shape import AxisAlignedAffineMap, Box

DEFAULT_CLASSES = (
    "Pizza", "PizzaBase", "Country",
    "CheeseTopping", "FruitTopping", "MeatTopping", "SeafoodTopping", "VegetableTopping",
)


def plot_projection(model, data: dict, dims: typing.Optional[typing.Sequence[int]] = None,
                    classes: typing.Sequence[str] = DEFAULT_CLASSES, ax: plt.Axes = None, device="cpu",
                    batch_size: int = 32, show_regions: bool = True, point_size: float = 8.0) -> plt.Figure:
    """Scatter the embeddings of all objects of ``data`` projected onto ``dims``, with the class regions.

    :param dims: the two coordinates to project onto (default: the two with the highest variance).
    :param classes: classes to show. Each point gets the colour of the first of these classes it belongs to;
        points that belong to none of them are grey.
    """
    pred = predict(model, data, batch_size=batch_size, device=device)
    embeddings, labels, predicted = pred["embeddings"], pred["labels"], pred["concepts"]
    if dims is None:
        dims = torch.argsort(embeddings.var(dim=0), descending=True)[:2].tolist()
    dims = list(dims)
    if len(dims) != 2:
        raise ValueError("Exactly two dimensions are needed.")
    unknown = [c for c in classes if c not in data["classes"]]
    if unknown:
        raise ValueError(f"Unknown classes: {unknown}")
    class_idx = [data["classes"].index(c) for c in classes]

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 8))
    else:
        fig = ax.figure
    # tab10 without its grey, which is reserved for objects outside the shown classes
    palette = [c for i, c in enumerate(matplotlib.colormaps["tab10"].colors) if i != 7]
    if len(classes) > len(palette):
        palette = list(matplotlib.colormaps["tab20"].colors)
    colors = [palette[i % len(palette)] for i in range(len(classes))]

    points = embeddings[:, dims]
    lo, hi = points.min(dim=0).values, points.max(dim=0).values
    margin = 0.1 * (hi - lo).clamp(min=1e-3)
    lo, hi = lo - margin, hi + margin

    if show_regions:
        projection = AxisAlignedAffineMap.projection(model.dim, dims)
        towns = model.concepts.to_towns()
        clip = Box(lo, hi)
        for color, i in zip(colors, class_idx):
            image_town(projection, towns[i]).render(ax, color, clip=clip, alpha=0.15, edgecolor=color,
                                                    linewidth=1.0)

    assigned = torch.full((len(points),), -1, dtype=torch.long)
    for k in reversed(range(len(class_idx))):
        assigned[labels[:, class_idx[k]]] = k
    unassigned = assigned < 0
    if unassigned.any():
        ax.scatter(points[unassigned, 0], points[unassigned, 1], s=point_size, c="lightgrey", label="other")
    for k, (name, color) in enumerate(zip(classes, colors)):
        mask = assigned == k
        if not mask.any():
            continue
        correct = mask & predicted[:, class_idx[k]]
        wrong = mask & ~predicted[:, class_idx[k]]
        ax.scatter(points[correct, 0], points[correct, 1], s=point_size, color=color,
                   label=f"{name} ({int(mask.sum())})")
        if wrong.any():
            ax.scatter(points[wrong, 0], points[wrong, 1], s=3 * point_size, color=color, marker="x")

    ax.set_xlim(lo[0].item(), hi[0].item())
    ax.set_ylim(lo[1].item(), hi[1].item())
    ax.set_xlabel(f"dimension {dims[0]}")
    ax.set_ylabel(f"dimension {dims[1]}")
    ax.set_title("Embeddings and class regions (crosses: not predicted in their class)")
    ax.legend(loc="best", fontsize="small", markerscale=2)
    return fig


def _round(values, digits=4):
    return [None if v is None else round(v, digits) for v in values]


def _projected_regions(towns, dims, dim, clip: Box):
    """Fill paths (disjoint rectangles) and outlines of the projected towns, as plotly coordinates."""
    projection = AxisAlignedAffineMap.projection(dim, dims)
    regions = []
    for town in towns:
        image = image_town(projection, town)
        fx, fy = [], []
        for house in image.houses:
            pieces = [house.body.intersection(clip)]
            for w in house.cutouts:
                pieces = [q for piece in pieces for q in piece.difference(w)]
            for box in pieces:
                if box.is_empty():
                    continue
                (x0, y0), (x1, y1) = box.lower.tolist(), box.upper.tolist()
                fx += [x0, x1, x1, x0, x0, None]
                fy += [y0, y0, y1, y1, y0, None]
        ox, oy = [], []
        patch = image.get_patch(clip) if image.houses else None
        if patch is not None and not patch.is_empty:
            outline = patch.boundary
            for line in getattr(outline, "geoms", [outline]):
                if line is not None and not line.is_empty:
                    xs, ys = line.xy
                    ox += list(xs) + [None]
                    oy += list(ys) + [None]
        regions.append((fx, fy, ox, oy))
    return regions


def interactive_projection(model, data: dict, dims: typing.Optional[typing.Sequence[int]] = None,
                           visible: typing.Sequence[str] = DEFAULT_CLASSES, device="cpu", batch_size: int = 32,
                           show_regions: bool = True):
    """Interactive (plotly) version of :func:`plot_projection` covering *all* classes.

    :param dims: the pair of dimensions to show. If omitted, a dropdown offers all pairs, starting with the two
        dimensions of highest variance.
    :param visible: classes that are shown initially; all others can be enabled via the legend.
    :return: a ``plotly.graph_objects.Figure`` (use ``write_html`` to save it).
    """
    import plotly.express as px
    import plotly.graph_objects as go

    pred = predict(model, data, batch_size=batch_size, device=device)
    embeddings, labels, predicted = pred["embeddings"], pred["labels"], pred["concepts"]
    classes = data["classes"]
    if dims is not None:
        pairs = [tuple(dims)]
    else:
        top = torch.argsort(embeddings.var(dim=0), descending=True)[:2].tolist()
        pairs = [tuple(top)] + [p for p in itertools.combinations(range(model.dim), 2) if set(p) != set(top)]

    offsets = data["offsets"].tolist()
    pizza_of = torch.bucketize(torch.arange(len(embeddings)), torch.tensor(offsets[1:]), right=True).tolist()
    hover = [f"{data['kinds'][i]} #{i - offsets[p]} of {data['refs'][p]} ({data['types'][p]})"
             for i, p in enumerate(pizza_of)]

    # The most distinct colours go to the initially visible classes.
    palette = [c for c in px.colors.qualitative.Plotly + px.colors.qualitative.Dark24 + px.colors.qualitative.Light24
               + px.colors.qualitative.Alphabet]
    order = [c for c in classes if c in visible] + [c for c in classes if c not in visible]
    color_of = {c: palette[i % len(palette)] for i, c in enumerate(order)}
    towns = model.concepts.to_towns() if show_regions else None

    # Per pair: coordinates of every trace (in the order the traces are added below)
    per_pair, ranges = [], []
    for pair in pairs:
        points = embeddings[:, list(pair)]
        lo, hi = points.min(dim=0).values, points.max(dim=0).values
        margin = 0.1 * (hi - lo).clamp(min=1e-3)
        lo, hi = lo - margin, hi + margin
        ranges.append((lo.tolist(), hi.tolist()))
        xs, ys = [points[:, 0].tolist()], [points[:, 1].tolist()]
        regions = _projected_regions(towns, list(pair), model.dim, Box(lo, hi)) if show_regions else None
        for c in range(len(classes)):
            members = labels[:, c]
            if show_regions:
                fx, fy, ox, oy = regions[c]
                xs += [fx, ox]
                ys += [fy, oy]
            xs.append(points[members, 0].tolist())
            ys.append(points[members, 1].tolist())
        per_pair.append(([_round(v) for v in xs], [_round(v) for v in ys]))

    fig = go.Figure()
    xs, ys = per_pair[0]
    fig.add_trace(go.Scattergl(x=xs[0], y=ys[0], mode="markers", name="all objects", text=hover,
                               hoverinfo="text", marker=dict(color="lightgrey", size=4)))
    k = 1
    for c, name in enumerate(classes):
        color = color_of[name]
        shown = True if name in visible else "legendonly"
        if show_regions:
            fig.add_trace(go.Scatter(x=xs[k], y=ys[k], mode="none", fill="toself", fillcolor=color, opacity=0.08,
                                     legendgroup=name, showlegend=False, visible=shown, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=xs[k + 1], y=ys[k + 1], mode="lines", line=dict(color=color, width=1),
                                     legendgroup=name, showlegend=False, visible=shown, hoverinfo="skip"))
            k += 2
        members = labels[:, c]
        hit = predicted[members, c].tolist()
        text = [f"{hover[i]}<br>{name}: {'predicted' if h else 'missed'}"
                for i, h in zip(torch.nonzero(members).flatten().tolist(), hit)]
        fig.add_trace(go.Scattergl(
            x=xs[k], y=ys[k], mode="markers", name=f"{name} ({int(members.sum())})", legendgroup=name,
            visible=shown, text=text, hoverinfo="text",
            marker=dict(color=color, size=[6 if h else 10 for h in hit],
                        symbol=["circle" if h else "x" for h in hit])))
        k += 1

    def axes(i):
        (x0, y0), (x1, y1) = ranges[i]
        return {"xaxis.title.text": f"dimension {pairs[i][0]}", "yaxis.title.text": f"dimension {pairs[i][1]}",
                "xaxis.range": [x0, x1], "yaxis.range": [y0, y1]}

    groups = [t.legendgroup for t in fig.data]
    default = [True if g is None or g in visible else "legendonly" for g in groups]
    menus = [dict(
        type="buttons", direction="right", x=1.0, xanchor="right", y=1.06, yanchor="bottom", showactive=False,
        buttons=[
            dict(label="Show default", method="restyle", args=[{"visible": default}]),
            dict(label="Hide all", method="restyle",
                 args=[{"visible": [True if g is None else "legendonly" for g in groups]}]),
            dict(label="Show all", method="restyle", args=[{"visible": [True] * len(groups)}]),
        ])]
    layout = dict(
        title=dict(text="Embeddings and class regions (x: object not predicted in the class)", x=0.5,
                   xanchor="center", y=0.98, yref="container", yanchor="top"),
        margin=dict(t=110),
        legend=dict(groupclick="togglegroup", itemclick="toggle", itemdoubleclick="toggleothers"),
        hovermode="closest", width=1100, height=850, template="plotly_white",
    )
    if len(pairs) > 1:
        menus.append(dict(
            buttons=[dict(label=f"dimensions {a} × {b}", method="update", args=[{"x": px_, "y": py_}, axes(i)])
                     for i, ((a, b), (px_, py_)) in enumerate(zip(pairs, per_pair))],
            direction="down", x=0.0, xanchor="left", y=1.06, yanchor="bottom"))
    layout["updatemenus"] = menus
    fig.update_layout(**layout)
    fig.update_layout(**{k.replace(".", "_", 1).replace(".", "_"): v for k, v in axes(0).items()})
    return fig


def main(argv=None):
    from potemkin.pizza.data import preprocess
    from potemkin.pizza.train import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Pizzaiolo dataset directory (e.g. the validation split)")
    parser.add_argument("--out", required=True,
                        help="File to write: an image (e.g. val.png) or an interactive plot (val.html)")
    parser.add_argument("--dims", type=int, nargs=2, help="The two dimensions to project onto")
    parser.add_argument("--classes", nargs="+", default=list(DEFAULT_CLASSES),
                        help="Classes to show (for .html: classes shown initially, all others can be enabled)")
    parser.add_argument("--no-regions", action="store_true", help="Only plot the points")
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    matplotlib.use("Agg")
    model = load_checkpoint(args.checkpoint).to(args.device)
    data = preprocess(args.data, crop_size=args.crop_size)
    if args.out.endswith(".html"):
        fig = interactive_projection(model, data, dims=args.dims, visible=args.classes, device=args.device,
                                     show_regions=not args.no_regions)
        fig.write_html(args.out, include_plotlyjs=True)
    else:
        fig = plot_projection(model, data, dims=args.dims, classes=args.classes, device=args.device,
                              show_regions=not args.no_regions)
        fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
