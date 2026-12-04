# Final pipeline

The block below is read by `predict_final.py`. Exactly one pipeline is marked final. It matches the current `submission.csv`.

```
final: yes
pipeline: decision model only
jev_version: v009
threshold: none
agent_version: none
```

(`jev_version` is the name of the decision-model version. v009 runs Mammoth 1 with the plain descriptions, not Jev. It was chosen over v012 after the workshop: simpler, slightly cheaper, and one message better on test.)

## Our approach in 2 sentences

We first tuned the Jev decision model, but our separate test set showed that its 7-point gain on train was worth only half a point on new messages. We then tried another decision model, Mammoth 1, an idea we took from the public leaderboard, and with the plain intent descriptions it scored 93.5% on our test set at $0.028 per 1,000 decisions.

## Submissions

| # | File | Pipeline | Train | Test | Cost of the 200 final rows | Per 1,000 | Leaderboard |
|---|---|---|---|---|---|---|---|
| 1 | `submission_1_jev_v004.csv` | Jev 1.14.0, tuned descriptions (v004) | 89.5% | 84.5% | $0.006341 | $0.0317 | 86.5%, rank 17 of 18 entries |
| 2 | `submission_2_mammoth_v009.csv` | Mammoth 1, plain descriptions (v009) | 93.0% | 93.5% | $0.005637 | $0.0282 | **93.5%, rank 2**; 2nd on the best-accuracy and best-value podiums, on the efficient frontier |
| 3 | `submission_3_mammoth_v012.csv` | Mammoth 1, card delivery descriptions reworded (v012) | 95.0% | 93.0% | $0.005957 | $0.0298 | Not uploaded |

- All three use a decision model only. Every cost above is measured (Jev: tokens × price; Mammoth: the cost OpenRouter reports), so nothing in it is an estimate.
- The train figure for Jev v004 is run r0011; its two runs average 89.25%.
- v012 differs from v009 on 1 of the 200 final rows. It is not proven better than v009: higher on train, one message lower on test.
- Final rank: 2nd of 18 entries from 9 teams. We tied the leader (CodePunks, also Mammoth 1) on accuracy and cost; they submitted first. Source: the organisers' export of all submissions.
- The top four entries on the final board were all a single decision model, with no general-purpose AI in the loop.

## What we tried that did not make it

| Pipeline | Train | Test | Cost per 1,000 |
|---|---|---|---|
| Jev v004 + blind agent below T = 0.55 | 89.5% | 84.0% | $0.0536 on train, $0.0515 on test (includes an estimate) |
| Jev v004 + blind agent below T = 0.70 | 90.5% | not checked | $0.0705 (includes an estimate) |
| Coding agent only (v008, blind) | 90.5% | not checked | $0.2535 (estimate) |

The agent part is an estimate by the rule in `AGENT-BRIEF.md` section 5.3: characters / 4 = tokens, at the public list price of Claude Opus 5.5 (`claude-opus-5-5`), $4 per 1M input and $20 per 1M output tokens.

## Honest notes

- The final set was predicted three times, once per submitted pipeline, not once. The idea for the second pipeline came from another team's leaderboard score; we checked it on our own train and test sets before using it.
- The test set was used as a check for 6 decision-model versions (v001, v002, v003, v004, v009, v012) and one cascade, so its scores are slightly optimistic.
- Mammoth 1 may have seen this public dataset in its training. That is a guess, but it means its score could be lower on private data.
- Total API spend was about $0.17.

## After the workshop

Two experiments based on the final leaderboard, run on 2026-12-04. Neither was submitted, the final set was not predicted again, and the final pipeline above is unchanged.

| Pipeline | Train | Test | Cost per 1,000 |
|---|---|---|---|
| Mammoth 1 alone (v009, submitted) | 93.0% (r0018) | 93.5% (r0019) | $0.0282 |
| Mammoth 1 + the 6 most similar train messages as examples (v016) | 92.5% (r0029) | not checked | $0.0433 |
| Perplexity Decider 1.2 alone (v017) | 84.5% (r0030) | 87.5% (r0031) | $0.0052 |
| Perplexity first, Mammoth 1 when Perplexity's confidence is below 0.85 | 92.5% (30% of rows sent) | 94.0% (28% sent) | $0.0136 on train, $0.0131 on test |

- **Examples did not help Mammoth.** Showing the most similar labelled train messages fixed 2 train messages and broke 3, all in the same confused pairs, at 1.5 times the cost. It failed the rule fixed beforehand (a train gain above 1 point), so it was not checked on test. Examples come from `train.csv` only, and a train message is never shown as its own example (`examples.py`).
- **The cascade halves the cost at the same accuracy.** The cutoff was chosen on train by a rule fixed beforehand: the cheapest cutoff within 1 point of the best train accuracy (`cascade_models.py`, result in `cascade_models.json`). On test, 94.0% vs 93.5% is a difference of one message, within noise. Raising or lowering the cutoff trades cost for accuracy. CodePunks' version of this cascade sent fewer rows to Mammoth: $0.0069 per 1,000, but 91.0% on the final set.
- Every cost here is measured, with nothing estimated. The three runs cost about $0.011. The test set has now been used as a check 8 times, so its scores are slightly optimistic.
