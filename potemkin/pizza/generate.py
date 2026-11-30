"""Generate pizza image datasets with Pizzaiolo (https://github.com/SysReIC/pizzaiolo).

Pizzaiolo is not distributed as a package and loads its ontology and icons
from paths relative to its repository root. This module therefore works with a
local checkout (cloned on demand) and runs the generator from inside it.
Note that Pizzaiolo is licensed CC BY-NC 4.0.

Usage::

    python -m potemkin.pizza.generate --out data/pizza --train 100 --val 10 --test 30

creates ``data/pizza/{train,val,test}``, each a Pizzaiolo dataset with the
given number of pizzas per pizza type (all named pizzas + random pizzas).
"""

import argparse
import contextlib
import os
import random
import subprocess
import sys

import numpy as np

PIZZAIOLO_URL = "https://github.com/SysReIC/pizzaiolo.git"
PIZZAIOLO_COMMIT = "6c0bcb221a957c184012beaf103bebcde4b1f793"

NAMED_PIZZAS = [
    "American", "AmericanHot", "Cajun", "Capricciosa", "Fiorentina", "FourSeasons", "Giardiniera", "LaReine",
    "Mushroom", "Napoletana", "Parmense", "Siciliana", "SloppyGiuseppe", "Soho", "Veneziana",
]


def ensure_pizzaiolo(path: str) -> str:
    """Clone Pizzaiolo (pinned commit) to ``path`` unless it already exists."""
    path = os.path.abspath(path)
    if not os.path.exists(os.path.join(path, "libs", "pizzaiolo.py")):
        subprocess.run(["git", "clone", "--quiet", PIZZAIOLO_URL, path], check=True)
        subprocess.run(["git", "-C", path, "checkout", "--quiet", PIZZAIOLO_COMMIT], check=True)
    return path


@contextlib.contextmanager
def _inside(path):
    cwd = os.getcwd()
    sys.path.insert(0, path)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(cwd)
        sys.path.remove(path)


def cook(pizzaiolo_dir: str, out_dir: str, number_of_each: int, seed: int = 0,
         pizza_types=tuple(NAMED_PIZZAS) + (None,)):
    """Generate one dataset. ``None`` in ``pizza_types`` stands for random pizzas."""
    for module, package in (("cv2", "opencv-python"), ("sklearn", "scikit-learn")):
        try:
            __import__(module)
        except ImportError as e:
            raise ImportError(f"Pizzaiolo requires {package}. Install it with `pip install potemkin[pizza]`.") from e
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    pizzaiolo_dir = ensure_pizzaiolo(pizzaiolo_dir)
    with _inside(pizzaiolo_dir):
        from libs.pizzaiolo import Pizzaiolo

        random.seed(seed)
        np.random.seed(seed)
        pizzaiolo = Pizzaiolo()
        onto = pizzaiolo.getOntology()
        types = [None if t is None else getattr(onto, t) for t in pizza_types]
        pizzaiolo.cook(types, number_of_each=number_of_each, delivery_dir=out_dir)
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory (one subdirectory per split)")
    parser.add_argument("--pizzaiolo", default=os.path.join("data", "pizzaiolo"),
                        help="Path to a Pizzaiolo checkout (cloned if missing)")
    parser.add_argument("--train", type=int, default=100, help="Pizzas per type in the training split")
    parser.add_argument("--val", type=int, default=10, help="Pizzas per type in the validation split")
    parser.add_argument("--test", type=int, default=30, help="Pizzas per type in the test split")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    for offset, split in enumerate(("train", "val", "test")):
        n = getattr(args, split)
        if n > 0:
            path = cook(args.pizzaiolo, os.path.join(args.out, split), n, seed=args.seed + offset)
            print(f"{split}: {n * (len(NAMED_PIZZAS) + 1)} pizzas -> {path}")


if __name__ == "__main__":
    main()
