"""Cascade: Jev first, the blind subagent for rows with Jev confidence below T (AGENT-BRIEF.md section 8).

Uses saved runs only and makes no API call. Results go to cascade.json, which the dashboard reads.

Usage: python3 cascade.py sweep <jev train run> <agent train run>
       python3 cascade.py prepare-test <jev test run> <batch name>      writes the test rows below T for a blind subagent
       python3 cascade.py check-test <jev test run> <agent test run>
"""
import csv
import io
import json
import math
import sys
from pathlib import Path

import agent_stage
import run as runner
import score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "cascade.json"
THRESHOLDS = [round(.5 + .05 * i, 2) for i in range(10)] + [.97, .99]
NOISE = 0.01  # the noise band from the tuning loop


def load(run_id):
    return json.loads((ROOT / "runs" / f"{run_id}.json").read_text(encoding="utf-8"))


def csv_chars(header, rows):
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return len(out.getvalue())


def agent_cost(version, rows):
    """Estimated subagent cost (section 5.3) of labelling only these rows: [(id, text, label given)]."""
    if not rows:
        return 0.0
    instructions = sum(len(f"- `{k}`: {v}\n") for k, v in version["descriptions"].items()) + 220
    batches = math.ceil(len(rows) / agent_stage.BATCH_SIZE)
    fixed = instructions + len(agent_stage.dispatch(agent_stage.BATCHES / "train_v008", 1))
    chars_in = batches * fixed + csv_chars(["id", "text"], [(i, t) for i, t, _ in rows])
    chars_out = csv_chars(["id", "label"], [(i, l or "") for i, _, l in rows])
    return (chars_in / 4 * version["prices"]["input"] + chars_out / 4 * version["prices"]["output"]) / 1e6


def combine(jev, agent, version, texts, threshold):
    labels = {p["id"]: p["pred"] for p in agent["predictions"]}
    merged, deferred = [], []
    for p in jev["predictions"]:
        if p["confidence"] >= threshold:
            merged.append(p)
        else:
            merged.append({**p, "pred": labels[p["id"]]})  # KeyError = blind label missing
            deferred.append((p["id"], texts[p["id"]], labels[p["id"]]))
    cost = jev["cost_usd"] + agent_cost(version, deferred)
    n = len(merged)
    return {"T": threshold, "deferred": len(deferred), "share": len(deferred) / n,
            "correct": sum(p["pred"] == p["label"] for p in merged), "accuracy": score.accuracy(merged),
            "macro_f1": score.macro_f1(merged), "cost_per_1000": cost / n * 1000}


def alone(run):
    return {k: run[k] for k in ("accuracy", "macro_f1", "cost_per_1000")} | {"run": run["id"]}


def show(p):
    print(f"T {p['T']:.2f}  sent on {p['deferred']:3} ({p['share']:.1%})  accuracy {p['accuracy']:.1%}  "
          f"macro-F1 {p['macro_f1']:.3f}  ${p['cost_per_1000']:.4f} per 1,000 (part estimated)")


def main():
    command = sys.argv[1]
    jev = load(sys.argv[2])
    texts = {r["id"]: r["text"] for r in runner.load_rows(jev["split"])}
    if command == "sweep":
        agent = load(sys.argv[3])
        assert jev["split"] == agent["split"] == "train"
        version = agent_stage.load_version(agent["version"])
        points = [combine(jev, agent, version, texts, t) for t in THRESHOLDS]
        best = max(p["correct"] for p in points)
        chosen = next(p for p in points if best - p["correct"] <= NOISE * len(jev["predictions"]) + 1e-9)
        for p in points:
            show(p)
        print("Jev only:", alone(jev), "\nAgent only:", alone(agent), f"\nChosen T: {chosen['T']}")
        data = {"jev_version": jev["version"], "agent_version": agent["version"], "T": chosen["T"], "points": points,
                "jev_only": alone(jev), "agent_only": alone(agent)}
    else:
        assert jev["split"] == "test"
        data = json.loads(OUT.read_text(encoding="utf-8"))
        assert jev["version"] == data["jev_version"]
        version = agent_stage.load_version(data["agent_version"])
        if command == "prepare-test":
            rows = [{"id": p["id"], "text": texts[p["id"]]} for p in jev["predictions"] if p["confidence"] < data["T"]]
            print(len(rows), "test rows below T", data["T"])
            for prompt in agent_stage.prepare(version, rows, sys.argv[3]):
                print(prompt, "\n---")
            return
        data["test"] = combine(jev, load(sys.argv[3]), version, texts, data["T"]) | {"jev_only": alone(jev)}
        show(data["test"])
        print("Jev only on test:", alone(jev))
    OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
