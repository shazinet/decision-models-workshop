# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A workshop kit, in `kit/`, for classifying bank-support messages into 10 intents with a decision model (Jev by TypeSafe), optionally cascading low-confidence rows to a blind subagent. Predictions go to a leaderboard.

**Read `kit/AGENT-BRIEF.md` in full before doing any work.** It is the spec: rules, API contracts, file formats, and leaderboard fields. `GUIDE.md` and `guide.html` are the participant's steps, `PROMPTS.md` holds the prompt for each step, and `SETUP-KEYS.md` covers accounts and cost.

The kit ships with docs and data only. The scripts are written during the workshop, one step at a time, so check what exists in `kit/` before assuming a script is there.

The human is not an engineer: explain results in plain words with a small table, and don't paste long code into chat.

## Commands

Run from `kit/`. Python 3 standard library only; there is nothing to install, build or lint. These are the interfaces the brief specifies:

```bash
python3 run.py <version> <split> "<comment>"   # split: train | test; calls Jev (paid) and rebuilds the dashboard
python3 build_dashboard.py                     # regenerates dashboard.html
python3 cascade.py                             # threshold sweep over existing runs and blind labels
python3 predict_final.py                       # final predictions; only when the human asks
```

## How the pieces fit

- `versions/vNNN.json` (a prompt: framing, question, option descriptions) → `run.py`, using `clients.py` → `runs/rNNNN.json` (every prediction, tokens, cost) → `score.py` metrics → `dashboard.html`.
- Versions are immutable once saved. Any change is a new version with a `parent` and a comment.
- `cascade.py` joins a Jev run with blind-subagent labels on the same split. Jev's answer is kept when `confidence >= T`; the other rows use the subagent's label. Only Jev produces a confidence.
- `final.md` names the one final pipeline, which `predict_final.py` reads to produce `submission.csv`.

## Constraints that are easy to break

- **Data boundaries**: tune on `train.csv` only. Use `test.csv` only to confirm gains, never reading its errors to edit prompts or taking examples from it. Only `predict_final.py` may open `final.csv`, so avoid globs such as `data/*.csv` in shell commands. (Prompt 1 asks to show its first 3 rows; that is the one exception.)
- **Frozen evaluator**: after step 4, don't change `score.py` or `data/`.
- **Blind labelling**: never label messages in the main conversation. Use a fresh subagent per batch of 25–50 rows, given only ids, texts and intent descriptions (plus optional train examples that are not in the batch). Never use a `fork` subagent for this, because it inherits a context that has seen the labels. Keep labelled examples and tuning findings out of this file, since subagents may load it.
- **No outside labels**: don't search for or download the source dataset.
- **Keys**: they live in `kit/.env` only. Never print them or ask for them in chat, and list `.env` in `.gitignore`.
- **Spending**: ask before any single run estimated above $1, or before passing $2 in total. Don't retry insufficient-credit errors.
- **Cost reporting**: Jev's cost is measured; the subagent's cost is estimated with the rule in brief §5.3 and must be labelled as an estimate everywhere.
- **Submission**: the human submits. Attempts are limited to 5 per team.
