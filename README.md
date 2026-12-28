# jevlin-time-travel-eval

**I gave an AI $1,000 to bet on the past—and measured when it cheated.**

A small, reproducible **time-travel calibration & leakage eval** built on [Jevlin's Time Machine](https://jevlin.ai/rl/) (`as_of` dated search + server-enforced [Run Keys](https://docs.jevlin.ai/api/run-keys)).

Instead of judging free-text answers with another LLM, every task is a resolved binary (YES/NO) question from 2026 scored with pure math: **Brier score**, **log loss**, **RL-ready reward (`1 - Brier`)**, and a **simulated $1,000 bankroll**.

## Three Conditions

| Condition | What the model sees | What it measures |
| :--- | :--- | :--- |
| `no_search` | No web evidence (model weights only) | Model-memory contamination signal vs. a 0.25 coin flip |
| `dated_search` | Jevlin search pinned server-side to `as_of` via a Run Key | Fair historical forecasting with pre-event evidence |
| `live_search` | Today's live web | Search leakage ("cheating" ceiling) |

## Recorded Results (`gpt-4.1-mini`, 10 verified 2026 questions)

Server-side Run Key probe: **`as_of_pinned` (HTTP 400, enforced=True)**.

| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_search` | 40% | 0.4473 | 1.4011 | 0.5527 | `-$134.00` | `-$200.00` |
| `dated_search` | 80% | **0.1331** | **0.4107** | **0.8669** | `+$474.00` | `+$600.00` |
| `live_search` | **90%** | 0.1421 | 1.0814 | 0.8579 | `+$536.00` | `+$800.00` |

![Bankroll Curve](runs/run-20261228T175909Z/pnl_curve.svg)

![Brier Score Comparison](runs/run-20261228T175909Z/brier_bars.svg)

Full report and raw receipts: [runs/run-20261228T175909Z/report.md](runs/run-20261228T175909Z/report.md).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export JEVLIN_API_KEY="your-jevlin-key"
export OPENAI_API_KEY="your-llm-key"  # or any OpenAI-compatible provider

# Run all 10 historical questions across all 3 conditions
python eval.py --model gpt-4.1-mini
```

### Use any OpenAI-compatible model (OpenRouter, Gemini, Ollama)

```bash
python eval.py \
  --model google/gemini-2.5-flash \
  --base-url https://openrouter.ai/api/v1
```

### Inspect Jevlin evidence without an LLM key

```bash
python eval.py --evidence-only --limit 3
```

## What It Produces

Each run writes a self-contained folder under `runs/run-<timestamp>/`:

- `manifest.json` — model, provider, timestamps, and server-side `as_of_pinned` probe result
- `summary.json` — Brier score, log loss, RL reward, bankroll curves, and leakage deltas
- `report.md` — leaderboard and per-question breakdown
- `pnl_curve.svg` — simulated $1,000 bankroll curve across the 10 bets
- `brier_bars.svg` — Brier score comparison against the `0.25` coin-flip baseline
- `<condition>/<question_id>/` — raw `search.json`, `reads.json`, `prediction.json`, and `run-key-info.json` (never secrets)

## Repo Layout

```
jevlin-time-travel-eval/
├── questions.json   # 10 verified binary 2026 events (5 YES / 5 NO)
├── eval.py          # Runner with Jevlin Run Keys + server-side cutoff probe
├── score.py         # Pure-math Brier, log loss, RL reward, and $1,000 P&L scorer
├── plot.py          # Zero-dependency SVG chart generator
├── blog.md          # End-to-end walkthrough (What / Why / How)
└── runs/            # Saved run artifacts
```

## Important Caveat

Historical search stops **search leakage** (retrieving pages written after the event). It does **not** erase **model-memory leakage** (outcomes already inside the LLM's training data). That is why `no_search` is included as a first-class baseline.

## License

MIT
