# Jevlin Time Travel Experiment

Give an open-weight LLM a **$1,000 starting bankroll** to bet on **10 surprising 2026 events** (5 YES / 5 NO, each with `as_of` exactly **30 days prior** to resolution). Using only Jevlin's `search` and `fetch` tools, the model must make a profit by sizing its stake (`$100` min to remaining bankroll, 1:1 even odds) while we audit every tool call, citation date, reasoning trace, API `logprobs` (`logsumexp` over `top_logprobs=20`), and exact OpenRouter + Jevlin cost in Langfuse.

- **Code repository:** [YuvrajSingh-mist/jevlin-time-travel-eval](https://github.com/YuvrajSingh-mist/jevlin-time-travel-eval)

## Project Structure

```
jevlin-time-travel-eval/
├── pyproject.toml       # uv dependencies and scripts
├── uv.lock              # locked dependency graph
├── speedrun.sh          # end-to-end pipeline script
├── data/
│   └── questions.json   # 10 verified surprising 2026 events (5 YES / 5 NO, -30d as_of)
├── src/
│   ├── config.py        # paths, constants, OpenRouter model registry
│   ├── prompts.py       # system & user prompt templates
│   ├── helpers/
│   │   ├── citations.py # publication-date & URL-path cutoff checker
│   │   ├── io.py        # JSON / JSONL serialization helpers
│   │   └── parsing.py   # bet JSON, LogSumExp logprob, & OpenRouter usage parsers
│   ├── tools.py         # Jevlin search/fetch tool executor + cutoff & usage audit
│   ├── models.py        # OpenRouter caller (langfuse.openai) with multi-turn tracing
│   ├── scoring.py       # bankroll P&L, Brier, log loss, RL reward, cost totals
│   ├── plotting.py      # zero-dependency SVG charts
│   ├── runner.py        # CLI orchestrator with Langfuse session & score logging
│   ├── compare.py       # multi-model leaderboard + cost table + chart
│   └── export_hf.py     # per-model HF dataset + trace exporter & Collection builder
└── runs/                # saved run artifacts
```

## Quick Start (`uv`)

```bash
cp .env.example .env   # add JEVLIN_API_KEY, OPENROUTER_API_KEY, LANGFUSE_* keys
./speedrun.sh          # uv sync -> run all 6 open-weight models (3 rounds) -> compare
EXPORT_HF=1 ./speedrun.sh   # also upload per-model datasets & traces to HF Collection
```

Run a single model directly:

```bash
uv run python -m src.runner --model deepseek-v4.1-flash --effort low --rounds 3
uv run python -m src.compare
```

## Registered Models (`src/config.py`)

All 6 models run via OpenRouter and support `logprobs`, `top_logprobs`, and `tools`:

| Alias | Model ID | `seed` | Price (`$/1M` in/out) |
| :--- | :--- | :---: | :---: |
| `deepseek-v4.1-flash` | `deepseek/deepseek-v4.1-flash-1214` | Yes | `$0.02 / $0.10` |
| `qwen4-35b-a3b` | `qwen/qwen4-35b-a3b` | Yes | `$0.02 / $0.15` |
| `mistral-5-flash` | `mistralai/mistral-5-flash` | Yes | `$0.08 / $0.24` |
| `intellect-4` | `prime-intellect/intellect-4` | No | `$0.10 / $0.40` |
| `kimi-k3.2-flash` | `moonshotai/kimi-k3.2-flash` | No | `$0.30 / $1.20` |
| `glm-5.4` | `z-ai/glm-5.4` | Yes | `$1.40 / $4.40` |

## License

MIT
