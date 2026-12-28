# Jevlin Time Travel Experiment

Give an LLM a **$1,000 starting bankroll** to bet on **20 unexpected 2026 events** (10 YES / 10 NO), choosing both its answer (`YES`/`NO`) and its dollar stake (`$0–$200`, 1:1 even odds). Compare two conditions:

| Condition | What the model sees | What it measures |
| :--- | :--- | :--- |
| `no_search` | Weights only | Baseline priors and model-memory contamination |
| `dated_search` | Jevlin search pinned server-side to `as_of` via a Run Key | Evidence-grounded reasoning with zero future pages |

- **Code repository:** [YuvrajSingh-mist/jevlin-time-travel-eval](https://github.com/YuvrajSingh-mist/jevlin-time-travel-eval)
- **Hugging Face dataset:** [YuvrajSingh9886/jevlin-time-travel-eval](https://huggingface.co/datasets/YuvrajSingh9886/jevlin-time-travel-eval)

## Project Structure

```
jevlin-time-travel-eval/
├── pyproject.toml       # uv dependencies and scripts
├── uv.lock              # locked dependency graph
├── speedrun.sh          # end-to-end pipeline script
├── data/
│   └── questions.json   # 20 verified surprising 2026 events (10 YES / 10 NO)
├── src/
│   ├── config.py        # paths, constants, model registry
│   ├── prompts.py       # all system & user prompt templates
│   ├── helpers/
│   │   ├── io.py        # JSON / JSONL serialization helpers
│   │   └── parsing.py   # bet JSON & token-usage parsers
│   ├── evidence.py      # Jevlin Run Keys, as_of_pinned probe, snapshot reuse
│   ├── models.py        # unified OpenAI / OpenRouter / Gemini callers
│   ├── scoring.py       # dynamic bankroll P&L, Brier, log loss, RL reward
│   ├── plotting.py      # zero-dependency SVG charts
│   ├── runner.py        # CLI orchestrator
│   ├── compare.py       # multi-model leaderboard + chart
│   └── export_hf.py     # Hugging Face Hub dataset exporter
└── runs/                # saved run artifacts
```

## Quick Start (`uv`)

```bash
cp .env.example .env   # add JEVLIN_API_KEY + LLM keys
./speedrun.sh          # uv sync -> capture 20 dated snapshots once -> run models -> compare
```

Pick specific models or export to Hugging Face:

```bash
MODELS="gpt-6-luna deepseek-v4.1-flash qwen4-35b-a3b intellect-4" EFFORT=low ./speedrun.sh
EXPORT_HF=1 ./speedrun.sh
```

Run a single model directly:

```bash
uv run python -m src.runner --model deepseek-v4.1-flash --effort low --reuse-evidence runs/evidence-v2
uv run python -m src.compare
```

## Registered Models (`src/config.py`)

| Alias | Provider | Model ID | Notes |
| :--- | :--- | :--- | :--- |
| `gpt-6-luna` | OpenAI | `gpt-6-luna` | Latest cheap GPT-6 tier (`$0.10/$0.50`) |
| `gemini-3.5-flash-lite` | Gemini native | `gemini-3.5-flash-lite` | Free tier (`thinkingLevel=MINIMAL`) |
| `deepseek-v4.1-flash` | OpenRouter | `deepseek/deepseek-v4.1-flash-1214` | `#1` OpenRouter volume (`$0.02/$0.10`) |
| `qwen4-35b-a3b` | OpenRouter | `qwen/qwen4-35b-a3b` | `#1` sub-40B on AAI, 3B active (`$0.02/$0.15`) |
| `intellect-4` | OpenRouter | `prime-intellect/intellect-4` | 284B MoE / 13B active, RL-trained (`$0.10/$0.40`) |
| `kimi-k3.2-flash` | OpenRouter | `moonshotai/kimi-k3.2-flash` | Moonshot Kimi K3 family (`$0.30/$1.20`) |
| `glm-5.3-flashx` | OpenRouter | `z-ai/glm-5.3-flashx` | Z.ai GLM-5.3 Flash (`$0.37/$1.25`) |

## License

MIT
