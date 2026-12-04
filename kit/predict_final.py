"""Final predictions (AGENT-BRIEF.md section 9). The only script that may read data/final.csv.

Runs the one pipeline marked final in final.md. Jev is called once per final row: its answers are saved in
final_runs/ and reused if the script is started again. With a threshold, the rows below T are written
for a blind subagent first; start the script again once its labels are there.

Usage: python3 predict_final.py "<team name>" "<one-line note>"
"""
import csv
import json
import re
import sys
from pathlib import Path

import agent_stage
import clients
import examples

ROOT = Path(__file__).resolve().parent
NONE = "none"


def read_pipeline():
    blocks = re.findall(r"^```\n(.*?)^```", (ROOT / "final.md").read_text(encoding="utf-8"), re.M | re.S)
    blocks = [dict(line.split(": ", 1) for line in b.strip().splitlines()) for b in blocks]
    final = [b for b in blocks if b.get("final") == "yes"]
    if len(final) != 1:
        sys.exit(f"final.md must mark exactly one pipeline as final, found {len(final)}.")
    return final[0]


def jev_answers(version, rows):
    """One saved answer per row. Only rows without a usable answer are (re)sent."""
    path = ROOT / "final_runs" / f"{version['id']}.json"
    path.parent.mkdir(exist_ok=True)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"cost_usd": 0.0, "answers": {}}
    todo = [r for r in rows if not saved["answers"].get(r["id"], {}).get("pred")]
    if version.get("examples"):
        filled = examples.templates(version, todo, "final")
        todo = [{"id": r["id"], "text": r["text"], "state_template": filled[r["id"]]} for r in todo]
    stopped = None
    if todo:
        try:
            results = clients.decide_many(todo, version["options"], version["instructions"],
                                          version["state_template"], version["model"], version["route"])
        except clients.StopRun as error:
            stopped, results = error, error.partial or []
        for r in results:
            saved["answers"][r["id"]] = r
            saved["cost_usd"] += r["cost_usd"]
        path.write_text(json.dumps(saved, indent=1), encoding="utf-8")
    print(f"Decision-model calls made now: {len(todo)}")
    if stopped:
        sys.exit(f"STOPPED: {stopped}")
    return saved


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    team, note = sys.argv[1:]
    pipeline = read_pipeline()
    version = json.loads((ROOT / "versions" / f"{pipeline['jev_version']}.json").read_text(encoding="utf-8"))
    if not version["final"]:
        sys.exit(f"{version['id']} is not marked final.")
    with open(ROOT / "data" / "final.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    saved = jev_answers(version, rows)
    answers, cost, models = saved["answers"], saved["cost_usd"], version["model"]
    labels = {i: a["pred"] for i, a in answers.items()}
    if pipeline["threshold"] != NONE:
        threshold, agent = float(pipeline["threshold"]), agent_stage.load_version(pipeline["agent_version"])
        below = [r for r in rows if answers[r["id"]]["confidence"] < threshold]
        name = f"final_{version['id']}_{agent['id']}_T{threshold}"
        if below and not (agent_stage.BATCHES / name).exists():
            print(f"{len(below)} rows below T need a blind subagent:")
            print("\n---\n".join(agent_stage.prepare(agent, below, name)))
            return
        if below:
            blind, problems, _, _, agent_cost = agent_stage.collect(agent, name)
            if problems:
                sys.exit("Blind labels are not complete:\n" + "\n".join(problems))
            labels.update(blind)
            cost += agent_cost
            print(f"Estimated agent cost: ${agent_cost:.5f}")
        models += f" + coding agent ({agent['agent_model']})"

    valid = set(clients.load_intents())
    bad = [r["id"] for r in rows if labels.get(r["id"]) not in valid]
    if bad:
        sys.exit(f"No submission written. Rows without a valid label: {bad}. Start again to resend only these.")
    path = ROOT / "submission.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "label"])
        writer.writerows([r["id"], labels[r["id"]]] for r in rows)

    # Validate the file as written, against the sample submission.
    with open(path, encoding="utf-8", newline="") as f:
        written = list(csv.reader(f))
    with open(ROOT / "data" / "sample_submission.csv", encoding="utf-8", newline="") as f:
        sample = list(csv.reader(f))
    assert written[0] == ["id", "label"] and all(len(r) == 2 for r in written)
    assert len(written) == 201 and sorted(r[0] for r in written[1:]) == sorted(r[0] for r in sample[1:])
    assert len({r[0] for r in written[1:]}) == 200 and all(r[1] in valid for r in written[1:])
    print("submission.csv is valid: 200 rows, every final id once, exact labels.")
    print(f"team: {team}\npipeline: {pipeline['pipeline']}\nmodels: {models}\ncost_usd: {cost:.6f}\nnote: {note}")
    print(f"(cost per 1,000: ${cost / len(rows) * 1000:.4f})")


if __name__ == "__main__":
    main()
