"""Save a new decision-model version: a copy of a parent with some fields changed (AGENT-BRIEF.md section 6).

Usage: python3 new_version.py <new id> <parent id> '<json: comment, and any of options, instructions, state_template, model, route, examples>'
Options given are merged into the parent's. An existing version is never overwritten.
"""
import json
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent / "versions"
new, parent, changes = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
version = json.loads((folder / f"{parent}.json").read_text(encoding="utf-8"))
assert changes.get("comment") and set(changes) <= {"comment", "options", "instructions", "state_template", "model", "route", "examples"}
assert set(changes.get("options", {})) <= set(version["options"]), "unknown label"
options = {**version["options"], **changes.pop("options", {})}
version.update(changes, id=new, parent=parent, options=options, final=False)
with open(folder / f"{new}.json", "x", encoding="utf-8") as f:
    json.dump(version, f, ensure_ascii=False, indent=1)
