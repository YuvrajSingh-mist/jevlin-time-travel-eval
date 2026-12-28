"""Export all saved questions, Jevlin evidence, model predictions, and run summaries to Hugging Face Hub."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
EVIDENCE_RUN = RUNS_DIR / "run-20261228T175909Z"
OUT_DIR = ROOT / "hf_dataset"
REPO_ID = "YuvrajSingh9886/jevlin-time-travel-eval"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads((ROOT / "questions.json").read_text(encoding="utf-8"))
    write_jsonl(OUT_DIR / "questions.jsonl", questions)

    # 1. Export exact Jevlin evidence snapshots (dated_search + live_search) — no secrets.
    evidence_rows: list[dict[str, Any]] = []
    for cond in ("dated_search", "live_search"):
        for q in questions:
            q_dir = EVIDENCE_RUN / cond / q["id"]
            if not q_dir.is_dir():
                continue
            search_json = json.loads((q_dir / "search.json").read_text(encoding="utf-8")) if (q_dir / "search.json").exists() else {}
            reads_json = json.loads((q_dir / "reads.json").read_text(encoding="utf-8")) if (q_dir / "reads.json").exists() else {}
            rk_info = json.loads((q_dir / "run-key-info.json").read_text(encoding="utf-8")) if (q_dir / "run-key-info.json").exists() else {}
            evidence_rows.append({
                "question_id": q["id"],
                "condition": cond,
                "as_of": q["as_of"],
                "search_query": q["search_query"],
                "search_results": search_json,
                "page_reads": reads_json,
                "run_key_metadata": rk_info,
            })
    write_jsonl(OUT_DIR / "evidence.jsonl", evidence_rows)

    # 2. Export every prediction, raw response, reasoning trace, usage, and score across completed runs.
    pred_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        m_path = run_dir / "manifest.json"
        s_path = run_dir / "summary.json"
        if not (m_path.exists() and s_path.exists()):
            continue
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if manifest.get("mode") != "llm_eval" or not manifest.get("complete"):
            continue
        summary = json.loads(s_path.read_text(encoding="utf-8"))
        for cond, cdata in summary.get("conditions", {}).items():
            metrics = cdata.get("metrics", {})
            summary_rows.append({
                "run_name": run_dir.name,
                "model": manifest.get("model"),
                "reasoning_effort": manifest.get("reasoning_effort"),
                "seed": manifest.get("seed"),
                "system_prompt_sha256": manifest.get("system_prompt_sha256"),
                "provider": manifest.get("provider"),
                "condition": cond,
                "accuracy": metrics.get("accuracy"),
                "mean_brier": metrics.get("mean_brier"),
                "mean_log_loss": metrics.get("mean_log_loss"),
                "mean_reward": metrics.get("mean_reward"),
                "total_pnl_weighted": metrics.get("total_pnl_weighted"),
                "total_pnl_flat": metrics.get("total_pnl_flat"),
                "reused_evidence_from": manifest.get("reused_evidence_from"),
                "recorded_at": manifest.get("recorded_at"),
            })
            for qrow in cdata.get("questions", []):
                p_path = run_dir / cond / qrow["id"] / "prediction.json"
                r_path = run_dir / cond / qrow["id"] / "raw_response.txt"
                p_raw = json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else {}
                raw_txt = r_path.read_text(encoding="utf-8") if r_path.exists() else ""
                pred_rows.append({
                    "run_name": run_dir.name,
                    "model": manifest.get("model"),
                    "resolved_model": p_raw.get("resolved_model"),
                    "reasoning_effort": manifest.get("reasoning_effort"),
                    "seed": p_raw.get("seed", manifest.get("seed")),
                    "system_prompt_sha256": manifest.get("system_prompt_sha256"),
                    "condition": cond,
                    "question_id": qrow["id"],
                    "domain": qrow["domain"],
                    "as_of": qrow["as_of"],
                    "resolved_at": qrow["resolved_at"],
                    "outcome": qrow["outcome"],
                    "probability": qrow["probability"],
                    "bet_side": qrow["bet_side"],
                    "correct": qrow["correct"],
                    "brier": qrow["brier"],
                    "log_loss": qrow["log_loss"],
                    "reward": qrow["reward"],
                    "flat_pnl": qrow["flat_pnl"],
                    "weighted_pnl": qrow["weighted_pnl"],
                    "reasoning": qrow["reasoning"],
                    "citations": qrow["citations"],
                    "raw_response": raw_txt.strip(),
                    "usage": p_raw.get("usage", {}),
                    "searches": qrow.get("searches", 0),
                    "reads": qrow.get("reads", 0),
                })

    write_jsonl(OUT_DIR / "predictions.jsonl", pred_rows)
    write_jsonl(OUT_DIR / "runs_summary.jsonl", summary_rows)

    # 3. Dataset Card
    card = f"""---
license: mit
task_categories:
  - question-answering
tags:
  - evals
  - calibration
  - forecasting
  - brier-score
  - jevlin
  - time-travel-search
  - agentic-rl
---

# Jevlin Time Travel Experiment

Complete, reproducible artifacts for the **Jevlin Time Travel Experiment**, testing time-locked calibration and search leakage with [Jevlin Time Machine](https://jevlin.ai/rl/) (`as_of` dated search and server-enforced Run Keys).

- **Code repository:** [YuvrajSingh-mist/jevlin-time-travel-eval](https://github.com/YuvrajSingh-mist/jevlin-time-travel-eval)
- **Blog post:** [yuvrajsingh.io/posts/jevlin-time-travel-eval](https://yuvrajsingh.io/posts/jevlin-time-travel-eval/)

## Files

| File | Rows | Description |
| :--- | ---: | :--- |
| `questions.jsonl` | {len(questions)} | 10 resolved binary (YES/NO) events from 2026 (5 YES, 5 NO) |
| `evidence.jsonl` | {len(evidence_rows)} | Exact Jevlin `dated_search` and `live_search` payloads plus `run_key_metadata` (no secrets) |
| `predictions.jsonl` | {len(pred_rows)} | Every model prediction, raw response, reasoning trace, citations, token usage, and pure-math scores |
| `runs_summary.jsonl` | {len(summary_rows)} | Per-run, per-condition summary metrics (accuracy, Brier, log loss, RL reward, weighted/flat P&L) |

## Reproducibility Notes

- All multi-model comparisons replay the exact same saved Jevlin evidence (`evidence.jsonl`) via `--reuse-evidence`.
- Server-side cutoff enforcement was verified with a conflicting `as_of + 1s` probe returning `as_of_pinned` (HTTP 400).
- All minted Run Keys were revoked after use; no API keys or secrets appear anywhere in this dataset.
- `gemini-3.5-flash-lite` ran with `thinking_level="MINIMAL"`. `gpt-6-luna` runs include `low` and `high` reasoning effort with `seed=42`.
"""
    (OUT_DIR / "README.md").write_text(card, encoding="utf-8")

    # 4. Upload to Hugging Face Hub
    api = HfApi()
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(OUT_DIR),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload complete reproducible Jevlin time-travel eval artifacts",
    )
    print(f"UPLOADED: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Counts: questions={len(questions)}, evidence={len(evidence_rows)}, predictions={len(pred_rows)}, summaries={len(summary_rows)}")


if __name__ == "__main__":
    main()
