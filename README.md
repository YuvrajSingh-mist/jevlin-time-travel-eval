# Jevlin Time Travel Experiment

A small experiment that gives an LLM $1,000 in virtual money to bet on 10 past events from 2026, using [Jevlin's Time Machine](https://jevlin.ai/rl/) (`as_of` dated search and server-enforced [Run Keys](https://docs.jevlin.ai/api/run-keys)).

- **Full reproducible artifacts (Hugging Face Dataset):** [YuvrajSingh9886/jevlin-time-travel-eval](https://huggingface.co/datasets/YuvrajSingh9886/jevlin-time-travel-eval) (`questions.jsonl`, `evidence.jsonl`, `predictions.jsonl`, `runs_summary.jsonl`)
- **Code repository:** [YuvrajSingh-mist/jevlin-time-travel-eval](https://github.com/YuvrajSingh-mist/jevlin-time-travel-eval)

Every question has a verified YES/NO outcome from 2026. Instead of grading free-text answers with another model, the scorer computes Brier score, log loss, a shifted reward (`1 - Brier`), and simulated profit or loss on a $1,000 starting bankroll.

## Three Conditions

| Condition | What the model sees | What it measures |
| :--- | :--- | :--- |
| `no_search` | Model weights only | Whether the model beats a 0.25 coin flip from memory alone |
| `dated_search` | Jevlin search pinned server-side to `as_of` via a Run Key | Forecasting with pre-event web evidence |
| `live_search` | Today's live web | How much future information leaks through normal search |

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

## Multi-Model Comparison (`--reuse-evidence`, Identical Jevlin Text)

| Model | `no_search` Brier (P&L) | `dated_search` Brier (P&L) | `live_search` Brier (P&L) | Leakage Δ Brier |
| :--- | :---: | :---: | :---: | :---: |
| `gemini-3.5-flash-lite*` (minimal) | 0.4446 (`-$56`) | 0.1914 (`+$324`) | **0.0355 (`+$774`)** | **`+0.1559`** |
| `gpt-6-luna` (high) | **0.2686 (`+$154`)** | 0.1632 (`+$380`) | 0.1241 (`+$555`) | `+0.0391` |
| `gpt-6-luna` (low) | 0.3189 (`+$100`) | 0.1643 (`+$372`) | 0.1380 (`+$524`) | `+0.0263` |
| `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` | 0.4963 (`-$248`) | 0.1533 (`+$394`) | 0.1329 (`+$570`) | `+0.0204` |
| `nvidia/nemotron-3.5-lightning:free` | 0.3663 (`+$20`) | 0.1614 (`+$384`) | 0.0409 (`+$736`) | **`+0.1205`** |
| `gpt-4.1-mini` | 0.4473 (`-$134`) | **0.1331 (`+$474`)** | 0.1421 (`+$536`) | `-0.0090` |

*`gemini-3.5-flash-lite` ran with `thinking_level="MINIMAL"`. `gemini-helium`, `z-ai/glm-5.3:free`, and `prime-intellect/intellect-4:free` returned upstream 503/429 errors during this session; `nvidia/nemotron-3-ultra-550b-a55b:free` returned 404.

![Multi-Model Brier Comparison](runs/model_comparison.svg)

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
  --model google/gemma-4-31b-it:free \
  --base-url https://openrouter.ai/api/v1 \
  --reuse-evidence runs/run-20261228T175909Z \
  --run-name gemma-4-31b-free
```

### Inspect Jevlin evidence without an LLM key

```bash
python eval.py --evidence-only --limit 3
```

## What It Produces

Each run writes a folder under `runs/run-<timestamp>/`:

- `manifest.json`: model, provider, timestamps, and the server-side `as_of_pinned` probe result
- `summary.json`: Brier score, log loss, RL reward, bankroll curves, and leakage deltas
- `report.md`: summary table and per-question breakdown
- `pnl_curve.svg`: simulated $1,000 bankroll curve across the 10 bets
- `brier_bars.svg`: Brier score comparison against the `0.25` coin-flip baseline
- `<condition>/<question_id>/`: raw `search.json`, `reads.json`, `prediction.json`, and `run-key-info.json` (secrets are never saved)

## Repo Layout

```
jevlin-time-travel-eval/
├── questions.json   # 10 verified binary 2026 events (5 YES / 5 NO)
├── eval.py          # Runner with Jevlin Run Keys + server-side cutoff probe
├── score.py         # Brier, log loss, RL reward, and $1,000 P&L scorer
├── plot.py          # Zero-dependency SVG chart generator
├── compare.py       # Multi-model leaderboard and comparison chart
├── blog.md          # End-to-end walkthrough (Why / What / How)
└── runs/            # Saved run artifacts
```

## Limitations

Dated search prevents retrieving pages published after the event cutoff. It does not remove outcomes that a model already memorized during training, so keep `no_search` in every run as a baseline.

## License

MIT
