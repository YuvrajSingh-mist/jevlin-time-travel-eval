"""Export all questions, Jevlin dated evidence, and model predictions to Hugging Face Hub."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from .config import HF_EXPORT_DIR, HF_REPO_ID, QUESTIONS_PATH, RUNS_DIR


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, help="Run directory containing dated_search evidence snapshots")
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    args = parser.parse_args()

    HF_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    write_jsonl(HF_EXPORT_DIR / "questions.jsonl", questions)

    evidence_rows: list[dict[str, Any]] = []
    if args.evidence_dir and (args.evidence_dir / "dated_search").is_dir():
        for q in questions:
            qd = args.evidence_dir / "dated_search" / q["id"]
            if not qd.is_dir():
                continue
            evidence_rows.append({
                "question_id": q["id"],
                "condition": "dated_search",
                "as_of": q["as_of"],
                "search_query": q["search_query"],
                "search_results": json.loads((qd / "search.json").read_text()) if (qd / "search.json").exists() else {},
                "page_reads": json.loads((qd / "reads.json").read_text()) if (qd / "reads.json").exists() else {},
                "run_key_metadata": json.loads((qd / "run-key-info.json").read_text()) if (qd / "run-key-info.json").exists() else {},
            })
    write_jsonl(HF_EXPORT_DIR / "evidence.jsonl", evidence_rows)

    pred_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        mp, sp = run_dir / "manifest.json", run_dir / "summary.json"
        if not (mp.exists() and sp.exists()):
            continue
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        if manifest.get("mode") != "llm_eval" or not manifest.get("complete"):
            continue
        summary = json.loads(sp.read_text(encoding="utf-8"))
        for cond, cdata in summary.get("conditions", {}).items():
            metrics = cdata.get("metrics", {})
            if "total_pnl" not in metrics:
                continue
            summary_rows.append({
                "run_name": run_dir.name,
                "model": manifest.get("model"),
                "reasoning_effort": manifest.get("reasoning_effort"),
                "seed": manifest.get("seed"),
                "system_prompt_sha256": manifest.get("system_prompt_sha256"),
                "condition": cond,
                **{k: v for k, v in metrics.items() if k != "curve"},
            })
            for qrow in cdata.get("questions", []):
                pp = run_dir / cond / qrow["id"] / "prediction.json"
                rp = run_dir / cond / qrow["id"] / "raw_response.txt"
                p_raw = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {}
                raw_txt = rp.read_text(encoding="utf-8") if rp.exists() else ""
                pred_rows.append({
                    "run_name": run_dir.name,
                    "model": manifest.get("model"),
                    "resolved_model": p_raw.get("resolved_model"),
                    "reasoning_effort": manifest.get("reasoning_effort"),
                    "seed": p_raw.get("seed", manifest.get("seed")),
                    "condition": cond,
                    **qrow,
                    "usage": p_raw.get("usage", {}),
                    "raw_response": raw_txt.strip(),
                })

    write_jsonl(HF_EXPORT_DIR / "predictions.jsonl", pred_rows)
    write_jsonl(HF_EXPORT_DIR / "runs_summary.jsonl", summary_rows)

    card = f"""---
license: mit
tags: [jevlin, time-travel-search, calibration, brier-score, agentic-rl]
---

# Jevlin Time Travel Experiment

Reproducible artifacts for betting $1,000 across 20 unexpected 2026 binary events under `no_search` and `dated_search` (Jevlin server-pinned Run Keys).

- `questions.jsonl`: {len(questions)} verified 2026 events (10 YES / 10 NO)
- `evidence.jsonl`: {len(evidence_rows)} exact Jevlin `dated_search` snapshots + `run_key_metadata` (no secrets)
- `predictions.jsonl`: {len(pred_rows)} predictions with LLM-chosen `bet_amount`, `confidence`, reasoning traces, citations, and usage
- `runs_summary.jsonl`: {len(summary_rows)} summary rows
"""
    (HF_EXPORT_DIR / "README.md").write_text(card, encoding="utf-8")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(HF_EXPORT_DIR),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message="Upload Jevlin Time Travel Experiment v2 artifacts",
    )
    print(f"Uploaded to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
