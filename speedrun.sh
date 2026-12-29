#!/usr/bin/env bash
set -euo pipefail

# Jevlin Time Travel Experiment — end-to-end pipeline
# Usage:
#   ./speedrun.sh                    # sync deps, capture 20 dated snapshots once, run default models, compare
#   EXPORT_HF=1 ./speedrun.sh        # also upload artifacts to Hugging Face Hub
#   MODELS="gpt-6-luna deepseek-v4.1-flash qwen4-35b-a3b" ./speedrun.sh

EVIDENCE_DIR="${EVIDENCE_DIR:-runs/evidence-v2}"
MODELS="${MODELS:-deepseek-v4.1-flash qwen4-35b-a3b intellect-4 kimi-k3.2-flash glm-5.4 mistral-5-flash}"
EFFORT="${EFFORT:-low}"
EXPORT_HF="${EXPORT_HF:-0}"

echo "=== 1. Syncing dependencies with uv ==="
uv sync

if [ ! -f "$EVIDENCE_DIR/manifest.json" ]; then
  echo "=== 2. Capturing dated Jevlin evidence (20 questions, Run Key pinned) ==="
  uv run python -m src.runner \
    --evidence-only \
    --conditions dated_search \
    --run-name "$(basename "$EVIDENCE_DIR")"
else
  echo "=== 2. Reusing existing dated Jevlin evidence: $EVIDENCE_DIR ==="
fi

echo "=== 3. Running models: $MODELS (effort=$EFFORT) ==="
for model in $MODELS; do
  safe_name="$(echo "$model" | tr '/' '-' | tr ':' '-')-${EFFORT}-v2"
  echo "--- Running $model -> runs/$safe_name ---"
  uv run python -m src.runner \
    --model "$model" \
    --effort "$EFFORT" \
    --reuse-evidence "$EVIDENCE_DIR" \
    --run-name "$safe_name"
done

echo "=== 4. Building multi-model comparison ==="
uv run python -m src.compare

if [ "$EXPORT_HF" = "1" ]; then
  echo "=== 5. Exporting dataset to Hugging Face Hub ==="
  uv run python -m src.export_hf --evidence-dir "$EVIDENCE_DIR"
fi

echo "=== Done! See runs/comparison.md and runs/model_comparison.svg ==="
