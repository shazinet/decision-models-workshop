"""Run a decision-model version on train or test and save it in runs/.

Usage: python3 run.py <version> <split> "<comment>"
"""
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import clients
import examples
import score

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
MAX_RUN_USD = 1.0
MAX_TOTAL_USD = 2.0


def load_rows(split):
    if split not in ("train", "test"):
        sys.exit("The split must be train or test. Only predict_final.py may read the final set.")
    with open(ROOT / "data" / f"{split}.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_runs():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS.glob("r[0-9]*.json"))]


def jev_spend():
    """Real money spent on saved runs (agent runs are estimates, not a bill)."""
    return sum(r["cost_usd"] for r in load_runs() if not r.get("cost_is_estimate"))


def save_run(run):
    """Give the run the next id, save it and rebuild the dashboard if there is one."""
    RUNS.mkdir(exist_ok=True)
    last = max((int(p.stem[1:]) for p in RUNS.glob("r[0-9]*.json")), default=0)
    run = {"id": f"r{last + 1:04d}", **run}
    with open(RUNS / f"{run['id']}.json", "x", encoding="utf-8") as f:
        json.dump(run, f, ensure_ascii=False, indent=1)
    if (ROOT / "build_dashboard.py").exists():
        subprocess.run([sys.executable, str(ROOT / "build_dashboard.py")], check=False)
    return run


def main():
    if len(sys.argv) != 4 or not sys.argv[3].strip():
        sys.exit(__doc__)
    version_id, split, comment = sys.argv[1:]
    version = json.loads((ROOT / "versions" / f"{version_id}.json").read_text(encoding="utf-8"))
    if version["engine"] != "jev":
        sys.exit("run.py only runs decision-model versions. Agent versions go through a blind subagent.")
    if set(version["options"]) != set(clients.load_intents()):
        sys.exit("The option names do not match data/intents.md.")
    rows = load_rows(split)
    filled = examples.templates(version, rows, split) if version.get("examples") else {}

    # Rough upper estimate: 3 characters per token, plus a fixed overhead per request.
    prompt = len(json.dumps([version["options"], version["instructions"], version["state_template"]]))
    tokens = sum((prompt + len(filled.get(r["id"], "")) + len(r["text"])) / 3 + 300 for r in rows)
    estimate = tokens * clients.PRICE_PER_M_INPUT / 1e6
    spent = jev_spend()
    if estimate > MAX_RUN_USD or spent + estimate > MAX_TOTAL_USD:
        sys.exit(f"Stopped: this run is estimated at ${estimate:.3f} and ${spent:.3f} is already spent. Ask the human.")

    stopped = None
    try:
        results = clients.decide_many([{"id": r["id"], "text": r["text"],
                                        **({"state_template": filled[r["id"]]} if filled else {})} for r in rows],
                                      version["options"], version["instructions"],
                                      version["state_template"], version["model"], version["route"])
    except clients.StopRun as error:
        stopped, results = str(error), error.partial or []
        if not results:
            sys.exit(f"STOPPED, nothing saved: {stopped}")
    by_id = {r["id"]: r for r in results}

    predictions = []
    for row in rows:
        r = by_id.get(row["id"], {"pred": None, "confidence": 0.0, "probabilities": {},
                                  "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0,
                                  "error": "not sent: the run was stopped"})
        p = {"id": row["id"], "label": row["label"], "pred": r["pred"], "confidence": r["confidence"],
             "probabilities": r["probabilities"], "tokens_in": r["tokens_in"]}
        if r["error"]:
            p["error"] = r["error"]
        predictions.append(p)

    cost = sum(r["cost_usd"] for r in results)
    run = {"version": version_id, "split": split, "comment": comment,
           "created_at": datetime.now().isoformat(timespec="seconds"), **score.score(predictions),
           "tokens_in": sum(r["tokens_in"] for r in results),
           "tokens_out": sum(r["tokens_out"] for r in results),
           "cost_usd": cost, "cost_per_1000": cost / len(rows) * 1000, "cost_is_estimate": False,
           "predictions": predictions}
    if stopped:
        run["aborted"] = stopped
    run = save_run(run)

    print(f"{run['id']} {version_id} {split}: accuracy {run['accuracy']:.1%}, macro-F1 {run['macro_f1']:.3f}, "
          f"failed {run['failed']}, cost ${cost:.5f} (${run['cost_per_1000']:.4f} per 1,000), "
          f"total Jev spend ${spent + cost:.4f}")
    if stopped:
        sys.exit(f"STOPPED EARLY, the scores above are not valid: {stopped}")


if __name__ == "__main__":
    main()
