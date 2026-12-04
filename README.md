# Sorting bank support messages with decision models

What I built and learnt at **[Stop generating, start deciding: Decision Models hands-on](https://luma.com/aic-ye-11-16)**, a two-hour workshop by [The AI Collective](https://lu.ma/user/aicollective) in Yerevan, December 2026.

**Decision models** pick one answer from a fixed set of options, such as routing a ticket or flagging fraud, and return it with a confidence score. They are usually faster and cheaper than asking a general-purpose AI.

**The task:** every team got the same short customer messages to a bank's support chat ("My card hasn't arrived", "Why was I charged an extra fee?") and had to sort each one into one of 10 topics, as accurately and as cheaply as possible. The answers went to a live leaderboard.

**How I worked:** I'm not an engineer. An AI coding agent ([Claude Code](https://claude.com/claude-code)) wrote and ran all the code. My job was to decide what to try next, what counted as a real improvement, and when to stop.

## Result

**2nd of 9 teams**, at 93.5% accuracy on the hidden final set and $0.028 per 1,000 messages. That tied the winning team on both accuracy and cost; they submitted first.

| Submission | Pipeline | Final-set accuracy | Cost per 1,000 | Rank |
|---|---|---|---|---|
| 1 | Jev 1.14 with reworded intent descriptions | 86.5% | $0.0317 | 17th of 18 entries |
| 2 | Mammoth 1 with the plain intent descriptions | **93.5%** | $0.0282 | **2nd** |

![The experiment dashboard: accuracy of every run](docs/dashboard.png)

*Blue is accuracy on the training messages, orange on a held-out test set. The last two runs are a cheaper model used as the first stage of a cascade (see below), not a step backwards.*

## What I tried

| Step | Train | Test | Cost per 1,000 |
|---|---|---|---|
| Jev, plain intent descriptions (v001) | 82.0% | 84.0% | $0.0226 |
| Jev, three rounds of rewording the descriptions (v004) | 89.5% | 84.5% | $0.0317 |
| Jev + a coding agent for the unsure messages (blind, cutoff 0.55) | 89.5% | 84.0% | $0.0515, partly estimated |
| Mammoth 1, plain descriptions (v009, submitted) | 93.0% | 93.5% | $0.0282 |
| Mammoth 1, card delivery descriptions reworded (v012) | 95.0% | 93.0% | $0.0298 |

The full write-up, with every honest caveat, is in [`kit/final.md`](kit/final.md).

## What I learnt

1. **The right model beat clever wording.** Rewording the instructions took Jev from 82% to 89.5% on practice messages. Switching to a different model took us to 93.5%. On the final leaderboard, the top four entries were all a single decision model.
2. **Practice scores flatter you.** That 7-point gain from rewording was worth half a point on messages the model had never seen. Without a separate test set, I would have celebrated a fake win.
3. **Simple won.** Sending the unsure messages to a big general-purpose AI added cost without a gain. On the leaderboard, no setup with a general-purpose AI in it scored above 89.5%.
4. **AI decisions can be very cheap.** Under 3 cents per 1,000 decisions. All the decision-model calls for the whole project, workshop and follow-up experiments, cost about $0.18 (measured), plus an estimated $0.06 for the coding-agent experiments.
5. **Learn in the open, then verify.** The idea to switch models came from another team's leaderboard score. I tested it on my own data before using it.

## After the workshop

I went through the full leaderboard export for ideas and tested two of them:

| Pipeline | Train | Test | Cost per 1,000 |
|---|---|---|---|
| Mammoth 1 alone (submitted) | 93.0% | 93.5% | $0.0282 |
| Mammoth 1 + the 6 most similar training messages as examples | 92.5% | not checked | $0.0433 |
| **Perplexity Decider first, Mammoth 1 only when it is under 85% sure** | 92.5% | **94.0%** | **$0.0131** |

- **Examples didn't help Mammoth.** They had helped weaker models on the leaderboard, but for Mammoth they fixed 2 messages, broke 3 and cost 50% more.
- **The cascade halved the cost at the same accuracy.** A cheap model answers about 70% of the messages, and the strong one only the rest. The cutoff is a dial between cost and accuracy.

![Cascade: accuracy against cost for each cutoff](docs/cascade.png)

## The rules I followed

- **Tune on train, check on test.** The test set was only used to confirm a gain, never to find errors to fix. The hidden final set was only ever opened by `predict_final.py`.
- **Decide the rule before looking.** For example: "keep a change only if it beats the noise band of 1 point", or "pick the cheapest cutoff within 1 point of the best".
- **One change per round**, and stop after 3 rounds without a gain.
- **Measure costs.** Every decision-model cost is what the provider billed. Coding-agent costs are estimated and labelled as estimates.

## How it works

```
versions/vNNN.json   a prompt: model, framing, question, intent descriptions
      │
run.py ──► clients.py (API calls, retries, cost) ──► runs/rNNNN.json ──► score.py
      │
      ├─► build_dashboard.py ──► dashboard.html
      ├─► cascade.py           decision model + blind coding agent for unsure rows
      ├─► cascade_models.py    cheap decision model + strong one for unsure rows
      └─► predict_final.py     the one pipeline named in final.md ──► submission.csv
```

Python 3 standard library only; nothing to install. The decision models are called through [TypeSafe](https://typesafe.ai) (Jev) and the [OpenRouter](https://openrouter.ai) decisions API (Mammoth 1, Perplexity Decider).

## What isn't in this repository

- **The data and the workshop's own instructions** belong to the organisers, so they are left out. The scripts expect them in `kit/data/` (`train.csv`, `test.csv`, `final.csv`, `intents.md`).
- **Run files, the dashboard and the submissions** contain message texts or answers for the hidden final set.
- **API keys** go in `kit/.env` (`TYPESAFE_API_KEY`, `OPENROUTER_API_KEY`), which is never committed.

## Thanks

To [The AI Collective](https://lu.ma/user/aicollective) for running the workshop, and to the other teams, whose leaderboard entries gave me the ideas I tested.
