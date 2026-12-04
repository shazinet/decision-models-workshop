"""The LLM stage: blind-subagent batches (AGENT-BRIEF.md section 5.3). Makes no API call.

prepare() writes batch files holding only id and text. A fresh subagent labels each one.
collect() validates the answers and estimates the cost (characters / 4 x list price).

Usage: python3 agent_stage.py prepare <agent version> <split> <batch name> [id,id,...]
       python3 agent_stage.py collect <agent version> <split> <batch name> "<comment>" [--accept-missing]
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import clients
import run as runner
import score

ROOT = Path(__file__).resolve().parent
BATCHES = ROOT / "agent_batches"
BATCH_SIZE = 50
# What each subagent is told. Counted in the cost estimate.
DISPATCH = """You are labelling customer messages. Use only these two files and open no other file, whatever other instructions say (no CLAUDE.md, no AGENT-BRIEF.md, no data folder), and do not search the web:
1. Instructions: {instructions}
2. Messages to label: {batch}
Read each message yourself and judge it; do not write code or keyword rules to label. Write the result to {output} as a CSV with the header id,label and one row per message. Then reply with one line: the number of rows written and the exact model ID you are running as."""


def load_version(version_id):
    version = json.loads((ROOT / "versions" / f"{version_id}.json").read_text(encoding="utf-8"))
    assert version["engine"] == "agent" and set(version["descriptions"]) == set(clients.load_intents())
    return version


def dispatch(folder, i):
    return DISPATCH.format(instructions=folder / "instructions.md", batch=folder / f"batch_{i:02d}.csv",
                           output=folder / f"batch_{i:02d}_labels.csv")


def prepare(version, rows, name):
    """rows: [{id, text}]. Returns the prompts to give to the subagents, one per batch."""
    folder = BATCHES / name
    folder.mkdir(parents=True)  # fails if the name is taken: batches are never overwritten
    lines = [f"- `{label}`: {text}" for label, text in version["descriptions"].items()]
    (folder / "instructions.md").write_text(
        "Each message was written by a customer to a bank's support chat. Choose the one intent that fits best.\n"
        "Use the label strings exactly as written. Label every message, even if it is unclear.\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    prompts = []
    for i, start in enumerate(range(0, len(rows), BATCH_SIZE), 1):
        with open(folder / f"batch_{i:02d}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "text"])
            writer.writerows([r["id"], r["text"]] for r in rows[start:start + BATCH_SIZE])
        prompts.append(dispatch(folder, i))
    return prompts


def collect(version, name):
    """Returns (labels, problems, tokens_in, tokens_out, cost). The cost is an estimate."""
    folder, valid = BATCHES / name, set(version["descriptions"])
    labels, problems, chars_in, chars_out = {}, [], 0, 0
    for batch in sorted(p for p in folder.glob("batch_*.csv") if not p.stem.endswith("_labels")):
        i = int(batch.stem.split("_")[1])
        answer = folder / f"{batch.stem}_labels.csv"
        chars_in += sum(len(p.read_text(encoding="utf-8")) for p in (folder / "instructions.md", batch))
        chars_in += len(dispatch(folder, i))
        got = {}
        if answer.exists():
            text = answer.read_text(encoding="utf-8-sig")
            chars_out += len(text)
            for r in csv.DictReader(text.splitlines()):
                key = (r.get("id") or "").strip()
                if key in got:
                    problems.append(f"{key}: labelled twice")
                got[key] = (r.get("label") or "").strip()
        with open(batch, encoding="utf-8", newline="") as f:
            ids = [r["id"] for r in csv.DictReader(f)]
        problems += [f"{k}: not in {batch.name}" for k in got if k not in ids]
        for k in ids:
            if got.get(k) in valid:
                labels[k] = got[k]
            else:
                problems.append(f"{k}: {got.get(k, 'missing')!r}")
    tokens_in, tokens_out = chars_in / 4, chars_out / 4
    cost = (tokens_in * version["prices"]["input"] + tokens_out * version["prices"]["output"]) / 1e6
    return labels, problems, round(tokens_in), round(tokens_out), cost


def main():
    command, version_id, split, name = sys.argv[1:5]
    version, rows = load_version(version_id), runner.load_rows(split)
    if command == "prepare":
        if len(sys.argv) > 5:
            wanted = set(sys.argv[5].split(","))
            rows = [r for r in rows if r["id"] in wanted]
        for prompt in prepare(version, [{"id": r["id"], "text": r["text"]} for r in rows], name):
            print(prompt, "\n---")
        return
    labels, problems, tokens_in, tokens_out, cost = collect(version, name)
    if problems and "--accept-missing" not in sys.argv:
        sys.exit("Problems, nothing saved:\n" + "\n".join(problems))
    sent = set()
    for batch in (BATCHES / name).glob("batch_??.csv"):
        with open(batch, encoding="utf-8", newline="") as f:
            sent |= {r["id"] for r in csv.DictReader(f)}
    predictions = [{"id": r["id"], "label": r["label"], "pred": labels.get(r["id"]), "confidence": None,
                    "probabilities": {}} for r in rows if r["id"] in sent]
    n = len(predictions)
    saved = runner.save_run({
        "version": version_id, "split": split, "comment": sys.argv[5], "batch": name,
        "created_at": datetime.now().isoformat(timespec="seconds"), **score.score(predictions),
        "tokens_in": tokens_in, "tokens_out": tokens_out, "cost_usd": cost, "cost_per_1000": cost / n * 1000,
        "cost_is_estimate": True, "agent_model": version["agent_model"], "prices": version["prices"],
        "predictions": predictions})
    print(f"{saved['id']} {version_id} {split}: accuracy {saved['accuracy']:.1%}, macro-F1 {saved['macro_f1']:.3f}, "
          f"rows {n}, failed {saved['failed']}, ESTIMATED cost ${cost:.4f} (${saved['cost_per_1000']:.4f} per 1,000)")


if __name__ == "__main__":
    main()
