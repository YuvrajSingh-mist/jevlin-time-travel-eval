#!/usr/bin/env bash
set -euo pipefail

# Jevlin Time Travel Experiment — end-to-end pipeline
# Usage:
#   ./speedrun.sh                    # sync deps, run all 6 open-weight models (3 rounds each), compare
#   EXPORT_HF=1 ./speedrun.sh        # also upload each model's dataset + traces to HF and group in a Collection
#   MODELS="deepseek-v4.1-flash qwen4-35b-a3b" ./speedrun.sh

MODELS="${MODELS:-deepseek-v4.1-flash qwen4-35b-a3b intellect-4 kimi-k3.2-flash glm-5.4 muse-glimmer-1.5}"
EFFORT="${EFFORT:-low}"
ROUNDS="${ROUNDS:-3}"
EXPORT_HF="${EXPORT_HF:-0}"

echo "=== 1. Syncing dependencies with uv ==="
uv sync

echo "=== 2. Running models: $MODELS (effort=$EFFORT, rounds=$ROUNDS) ==="
for model in $MODELS; do
  safe_name="$(echo "$model" | tr '/' '-' | tr ':' '-')-${EFFORT}-r${ROUNDS}"
  echo "--- Running $model -> runs/$safe_name ---"
  uv run python -m src.runner \
    --model "$model" \
    --effort "$EFFORT" \
    --rounds "$ROUNDS" \
    --run-name "$safe_name"
done

echo "=== 3. Building multi-model comparison ==="
uv run python -m src.compare

if [ "$EXPORT_HF" = "1" ]; then
  echo "=== 4. Exporting per-model datasets & traces to HF Collection ==="
  uv run python -m src.export_hf
fi

echo "=== Done! See runs/comparison.md and runs/model_comparison.svg ==="
