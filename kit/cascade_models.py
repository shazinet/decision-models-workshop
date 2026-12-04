"""Two-model cascade: a cheap decision model first, the strong one only for rows where the cheap one is unsure.

Uses saved runs only and makes no API call. Every cost is measured: the cheap run's whole cost, plus the
strong run's cost for the rows sent to it (its tokens for those rows at its measured price per token).
Results go to cascade_models.json.

Usage: python3 cascade_models.py sweep <cheap train run> <strong train run>
       python3 cascade_models.py check-test <cheap test run> <strong test run>

Rule, fixed before looking: the cheapest T whose train accuracy is within 1 point of the best of
(strong model alone, any T).
"""
import json
import sys
from pathlib import Path

import score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cascade_models.json"
THRESHOLDS = [round(.30 + .05 * i, 2) for i in range(14)] + [.97, .99, 1.01]  # 1.01 = send every row
NOISE = 0.01


def load(run_id):
    return json.loads((ROOT / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))


def combine(cheap, strong, threshold):
    price = strong["cost_usd"] / strong["tokens_in"]  # measured USD per input token
    other = {p["id"]: p for p in strong["predictions"]}
    merged, sent, cost = [], 0, cheap["cost_usd"]
    for p in cheap["predictions"]:
        if p["pred"] and p["confidence"] >= threshold:
            merged.append(p)
        else:
            q = other[p["id"]]
            merged.append({**p, "pred": q["pred"]})
            sent += 1
            cost += q["tokens_in"] * price
    n = len(merged)
    return {"T": threshold, "sent": sent, "share": sent / n, "correct": sum(p["pred"] == p["label"] for p in merged),
            "accuracy": score.accuracy(merged), "macro_f1": score.macro_f1(merged), "cost_per_1000": cost / n * 1000}


def alone(run):
    return {"run": run["id"], "version": run["version"], "correct": sum(p["pred"] == p["label"] for p in run["predictions"]),
            "accuracy": run["accuracy"], "cost_per_1000": run["cost_per_1000"]}


def show(p):
    print(f"T {p['T']:.2f}  sent {p['sent']:3} ({p['share']:5.1%})  accuracy {p['accuracy']:.1%}  "
          f"${p['cost_per_1000']:.4f} per 1,000")


def main():
    command, cheap, strong = sys.argv[1], load(sys.argv[2]), load(sys.argv[3])
    assert cheap["split"] == strong["split"]
    if command == "sweep":
        assert cheap["split"] == "train"
        points = [combine(cheap, strong, t) for t in THRESHOLDS]
        target = max([p["correct"] for p in points] + [alone(strong)["correct"]])
        chosen = next(p for p in points if target - p["correct"] <= NOISE * len(cheap["predictions"]) + 1e-9)
        for p in points:
            show(p)
        print("Cheap alone:", alone(cheap), "\nStrong alone:", alone(strong), f"\nChosen T: {chosen['T']}")
        data = {"cheap_version": cheap["version"], "strong_version": strong["version"], "T": chosen["T"],
                "train": chosen, "points": points, "cheap_only": alone(cheap), "strong_only": alone(strong)}
    else:
        assert command == "check-test" and cheap["split"] == "test"
        data = json.loads(OUT.read_text(encoding="utf-8"))
        assert (cheap["version"], strong["version"]) == (data["cheap_version"], data["strong_version"])
        data["test"] = combine(cheap, strong, data["T"]) | {"cheap_only": alone(cheap), "strong_only": alone(strong)}
        show(data["test"])
        print("Strong alone on test:", alone(strong))
    OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
