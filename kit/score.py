"""The scoreboard (AGENT-BRIEF.md section 4). FROZEN after step 4: do not edit.

A prediction is {id, label, pred, confidence, ...}; pred is None for a failed row, which counts as wrong.
Usage: python3 score.py runs/r0001.json
"""
import json
import sys
from collections import Counter

FAILED = "(failed)"


def accuracy(predictions):
    return sum(p["pred"] == p["label"] for p in predictions) / len(predictions)


def macro_f1(predictions):
    """F1 per intent, averaged with equal weight over the intents that occur as label or prediction."""
    true = Counter(p["label"] for p in predictions)
    pred = Counter(p["pred"] for p in predictions if p["pred"])
    hits = Counter(p["label"] for p in predictions if p["pred"] == p["label"])
    labels = set(true) | set(pred)
    return sum(2 * hits[l] / (true[l] + pred[l]) for l in labels) / len(labels)


def confusion(predictions):
    """{true label: {predicted label: count}}"""
    table = {}
    for p in predictions:
        row = table.setdefault(p["label"], {})
        row[p["pred"] or FAILED] = row.get(p["pred"] or FAILED, 0) + 1
    return table


def top_pairs(predictions, k=5):
    """[(true, predicted, count)], most frequent first."""
    pairs = Counter((p["label"], p["pred"] or FAILED) for p in predictions if p["pred"] != p["label"])
    return [(t, q, n) for (t, q), n in sorted(pairs.items(), key=lambda x: (-x[1], x[0]))[:k]]


def worst(predictions, k=15):
    """Wrong rows, most confident first."""
    wrong = [p for p in predictions if p["pred"] != p["label"]]
    return sorted(wrong, key=lambda p: (-(p.get("confidence") or 0), p["id"]))[:k]


def score(predictions):
    return {"n": len(predictions), "failed": sum(p["pred"] is None for p in predictions),
            "accuracy": accuracy(predictions), "macro_f1": macro_f1(predictions),
            "confusion": confusion(predictions)}


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        run = json.load(f)
    rows = run["predictions"]
    result = score(rows)
    print(f"{run['id']} {run['version']} {run['split']}: accuracy {result['accuracy']:.1%}, "
          f"macro-F1 {result['macro_f1']:.3f}, failed {result['failed']} of {result['n']}")
    if run["split"] == "train":  # test errors are never shown: the test set is only a check
        for t, q, n in top_pairs(rows):
            print(f"  {n}x {t} -> {q}")
