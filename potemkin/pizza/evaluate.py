"""Evaluate a trained pizza town model on a (freshly generated) Pizzaiolo dataset.

Usage::

    python -m potemkin.pizza.generate --out data/pizza_eval --train 0 --val 0 --test 30 --seed 1234
    python -m potemkin.pizza.evaluate --checkpoint model.pt --data data/pizza_eval/test --out results/

Reports

* precision/recall/F1 for every class (object classification) and every role
  (classification of ordered pairs of objects of the same pizza),
* the accuracy of the predicted named pizza type,
* how often the predictions violate the told subsumption and disjointness
  axioms between named classes of the ontology,
* whether the learned regions adhere to the semantics of the ontology (see
  :mod:`potemkin.pizza.congruence`).
"""

import argparse
import json
import os
import typing

import torch

from potemkin.pizza.data import PizzaDataset, collate, load_ontology, preprocess


def _f1_table(tp, fp, fn, names):
    rows = {}
    for i, name in enumerate(names):
        support = int(tp[i] + fn[i])
        p = tp[i] / (tp[i] + fp[i]) if tp[i] + fp[i] else 0.0
        r = tp[i] / support if support else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows[name] = dict(precision=float(p), recall=float(r), f1=float(f), support=support,
                          predicted=int(tp[i] + fp[i]))
    supported = [v["f1"] for v in rows.values() if v["support"] > 0]
    t, f_p, f_n = tp.sum(), fp.sum(), fn.sum()
    micro = float(2 * t / (2 * t + f_p + f_n)) if t + f_p + f_n else 0.0
    return dict(micro_f1=micro, macro_f1=float(sum(supported) / len(supported)) if supported else 0.0,
                per_label=rows)


@torch.no_grad()
def predict(model, data: dict, batch_size: int = 32, device="cpu"):
    """Crisp predictions for all objects and all pairs of objects of the same pizza."""
    model.eval()
    loader = torch.utils.data.DataLoader(PizzaDataset(data), batch_size=batch_size, collate_fn=collate)
    out = dict(embeddings=[], concepts=[], labels=[], roles=[], role_labels=[])
    for batch in loader:
        result = model(batch["crops"].to(device), batch["geoms"].to(device), batch["pairs"].to(device))
        out["embeddings"].append(result["embeddings"].cpu())
        out["concepts"].append(result["concepts"]["crisp_containment"].bool().cpu())
        out["labels"].append(batch["labels"])
        if "roles" in result:
            out["roles"].append(result["roles"]["crisp_containment"].bool().cpu())
            out["role_labels"].append(batch["pair_labels"])
    return {k: torch.cat(v) for k, v in out.items() if v}


def metrics(model, data: dict, ontology=None, batch_size: int = 32, device="cpu") -> typing.Tuple[dict, list]:
    pred = predict(model, data, batch_size, device)
    classes, roles = data["classes"], data["roles"]
    c_pred, c_true = pred["concepts"], pred["labels"]
    results = dict(
        concepts=_f1_table((c_pred & c_true).sum(0), (c_pred & ~c_true).sum(0), (~c_pred & c_true).sum(0), classes))
    if "roles" in pred:
        r_pred, r_true = pred["roles"], pred["role_labels"]
        results["roles"] = _f1_table((r_pred & r_true).sum(0), (r_pred & ~r_true).sum(0),
                                     (~r_pred & r_true).sum(0), roles)

    # Pizza-level evaluation: the first object of each pizza is the pizza itself.
    pizza_idx = data["offsets"][:-1]
    predictions = []
    named = None
    if ontology is not None:
        named = [classes.index(c) for c in ontology.named_subclasses("NamedPizza")]
    correct = total = 0
    for k, i in enumerate(pizza_idx.tolist()):
        predicted = [classes[j] for j in torch.nonzero(c_pred[i]).flatten().tolist()]
        row = dict(ref=data["refs"][k], type=data["types"][k], predicted_classes=predicted)
        if named is not None:
            predicted_named = sorted(classes[j] for j in named if c_pred[i, j])
            row["predicted_named"] = predicted_named
            if data["types"][k] != "None":
                total += 1
                correct += predicted_named == [data["types"][k]]
        predictions.append(row)
    if total:
        results["named_pizza_accuracy"] = correct / total

    if ontology is not None:
        index = {c: i for i, c in enumerate(classes)}
        violations = checks = 0
        per_axiom = {}
        for a, b in ontology.subsumptions():
            applicable = c_pred[:, index[a]]
            bad = int((applicable & ~c_pred[:, index[b]]).sum())
            violations, checks = violations + bad, checks + int(applicable.sum())
            if bad:
                per_axiom[f"{a} ⊑ {b}"] = bad
        for a, b in ontology.disjointness():
            bad = int((c_pred[:, index[a]] & c_pred[:, index[b]]).sum())
            violations, checks = violations + bad, checks + len(c_pred)
            if bad:
                per_axiom[f"{a} ⊓ {b} ⊑ ⊥"] = bad
        results["axiom_violations"] = dict(rate=violations / checks if checks else 0.0, violations=violations,
                                           checks=checks, per_axiom=per_axiom)
    return results, predictions


def summary(results: dict) -> str:
    lines = [f"concepts: micro-F1 {results['concepts']['micro_f1']:.3f}  macro-F1 {results['concepts']['macro_f1']:.3f}"]
    if "roles" in results:
        lines.append(f"roles:    micro-F1 {results['roles']['micro_f1']:.3f}  macro-F1 {results['roles']['macro_f1']:.3f}")
    if "named_pizza_accuracy" in results:
        lines.append(f"named pizza accuracy: {results['named_pizza_accuracy']:.3f}")
    if "axiom_violations" in results:
        v = results["axiom_violations"]
        lines.append(f"axiom violations: {v['violations']} / {v['checks']} ({v['rate']:.4f})")
    return "\n".join(lines)


def main(argv=None):
    from potemkin.pizza.congruence import congruence, congruence_summary
    from potemkin.pizza.train import load_checkpoint

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="Pizzaiolo dataset directory")
    parser.add_argument("--out", help="Directory for metrics.json, congruence.json and predictions.jsonl")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--crop-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)

    model = load_checkpoint(args.checkpoint).to(args.device)
    ontology = load_ontology(args.data)
    data = preprocess(args.data, ontology, crop_size=args.crop_size)
    if data["classes"] != model.classes or data["roles"] != model.roles:
        raise ValueError("The dataset's ontology does not match the model's classes/roles.")
    results, predictions = metrics(model, data, ontology, args.batch_size, args.device)
    print(summary(results))
    print("\nPer class (F1, support):")
    for name, row in results["concepts"]["per_label"].items():
        if row["support"]:
            print(f"  {name:28s} {row['f1']:.3f} {row['support']:6d}")
    if "roles" in results:
        print("Per role (F1, support):")
        for name, row in results["roles"]["per_label"].items():
            if row["support"]:
                print(f"  {name:28s} {row['f1']:.3f} {row['support']:6d}")
    congruence_results = congruence(model, data, ontology, device=args.device)
    print("\n" + congruence_summary(congruence_results))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "congruence.json"), "w") as f:
            json.dump(congruence_results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(args.out, "metrics.json"), "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
            for row in predictions:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
