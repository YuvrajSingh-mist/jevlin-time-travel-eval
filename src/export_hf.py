"""Export each model's full run artifacts (including traces & costs) to its own HF dataset and group them in a Collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
from typing import Any

from huggingface_hub import HfApi

from .config import HF_EXPORT_DIR, RUNS_DIR
from .helpers import write_jsonl

HF_NAMESPACE = "YuvrajSingh9886"
COLLECTION_TITLE = "Jevlin Time Travel Eval"
COLLECTION_DESC = (
    "Per-model datasets for the Jevlin Time Travel Experiment: forecasting 10 resolved 2026 binary events "
    "under no_search vs. agentic dated_search with API logprobs, cutoff auditing, full reasoning traces, "
    "Langfuse telemetry links, and exact OpenRouter + Jevlin spending."
)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")


def _collect_run_rows(run_dir: Path, manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pred_rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    q_path = run_dir / "questions.json"
    questions = json.loads(q_path.read_text(encoding="utf-8")) if q_path.exists() else []
    q_by_id = {q["id"]: q for q in questions}

    for cond in manifest.get("conditions", []):
        cond_dir = run_dir / cond
        if not cond_dir.is_dir():
            continue
        round_dirs = sorted(d for d in cond_dir.iterdir() if d.is_dir() and d.name.startswith("round_"))
        targets = round_dirs if round_dirs else [cond_dir]
        for rd in targets:
            rnd = int(rd.name.split("_")[1]) if rd.name.startswith("round_") else 1
            for qd in sorted(d for d in rd.iterdir() if d.is_dir()):
                pp = qd / "prediction.json"
                if not pp.exists():
                    continue
                pred = json.loads(pp.read_text(encoding="utf-8"))
                rp = qd / "raw_response.txt"
                tp = qd / "trace.json"
                q = q_by_id.get(qd.name, {})
                pred_rows.append({
                    "run_name": run_dir.name,
                    "model": manifest.get("model"),
                    "resolved_model": pred.get("resolved_model"),
                    "reasoning_effort": manifest.get("reasoning_effort"),
                    "seed": pred.get("seed", manifest.get("seed")),
                    "condition": cond,
                    "round": rnd,
                    "question_id": qd.name,
                    "domain": q.get("domain"),
                    "as_of": q.get("as_of"),
                    "resolved_at": q.get("resolved_at"),
                    "outcome": q.get("outcome"),
                    **pred,
                    "raw_response": rp.read_text(encoding="utf-8").strip() if rp.exists() else "",
                })
                if tp.exists():
                    trace = json.loads(tp.read_text(encoding="utf-8"))
                    trace_rows.append({
                        "run_name": run_dir.name,
                        "model": manifest.get("model"),
                        "condition": cond,
                        "round": rnd,
                        "langfuse_trace_id": pred.get("langfuse_trace_id"),
                        "langfuse_trace_url": pred.get("langfuse_trace_url"),
                        **trace,
                    })
    return pred_rows, trace_rows


def _build_card(run_dir: Path, manifest: dict[str, Any], summary: dict[str, Any], n_preds: int, n_traces: int) -> str:
    costs = summary.get("costs", {})
    lines = [
        "---",
        "license: mit",
        "tags: [jevlin, time-travel-search, calibration, brier-score, agentic-rl, langfuse]",
        "---",
        "",
        f"# Jevlin Time Travel Eval — `{manifest.get('model')}`",
        "",
        f"- **Run:** `{run_dir.name}` · **Effort:** `{manifest.get('reasoning_effort') or 'default'}` · **Seed:** `{manifest.get('seed')}` · **Rounds:** `{manifest.get('rounds', 1)}`",
        f"- **Questions:** `{manifest.get('num_questions')}` · **Predictions:** `{n_preds}` · **Traces:** `{n_traces}`",
        f"- **OpenRouter Cost:** `${costs.get('openrouter_cost_usd', 0.0):.6f}` (`{costs.get('openrouter_total_tokens', 0):,}` tokens)",
        f"- **Jevlin Cost:** `${costs.get('jevlin_cost_usd', 0.0):.6f}` (`{costs.get('jevlin_searches', 0)}` searches / `{costs.get('jevlin_fetches', 0)}` fetches)",
        f"- **Total Cost:** **`${costs.get('total_cost_usd', 0.0):.6f}`**",
        "",
        "## Artifacts",
        "",
        "- `questions.jsonl`: question set with `as_of` cutoffs and verified outcomes",
        "- `predictions.jsonl`: every prediction with `p_yes_logprob`, `bet_amount`, `reasoning`, `reasoning_traces`, `citations`, `citation_audit`, `cutoff_violations`, `tool_calls`, `usage`, `jevlin_usage`, and Langfuse links",
        "- `traces.jsonl`: full per-turn reasoning and tool-call audit traces (`trace.json`)",
        "- `summary.json`, `manifest.json`, `report.md`, `pnl_curve.svg`, `brier_bars.svg`",
        "",
    ]
    return "\n".join(lines)


def _export_one_run(api: HfApi, run_dir: Path, namespace: str, dry_run: bool) -> str | None:
    mp, sp = run_dir / "manifest.json", run_dir / "summary.json"
    if not (mp.exists() and sp.exists()):
        return None
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if manifest.get("mode") != "llm_eval" or not manifest.get("complete"):
        return None
    summary = json.loads(sp.read_text(encoding="utf-8"))

    repo_id = f"{namespace}/jevlin-time-travel-{_slug(run_dir.name)}"
    stage_dir = HF_EXPORT_DIR / _slug(run_dir.name)
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    q_path = run_dir / "questions.json"
    if q_path.exists():
        write_jsonl(stage_dir / "questions.jsonl", json.loads(q_path.read_text(encoding="utf-8")))
    pred_rows, trace_rows = _collect_run_rows(run_dir, manifest)
    write_jsonl(stage_dir / "predictions.jsonl", pred_rows)
    write_jsonl(stage_dir / "traces.jsonl", trace_rows)

    for fname in ("summary.json", "manifest.json", "report.md", "pnl_curve.svg", "brier_bars.svg"):
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, stage_dir / fname)

    (stage_dir / "README.md").write_text(
        _build_card(run_dir, manifest, summary, len(pred_rows), len(trace_rows)),
        encoding="utf-8",
    )

    if dry_run:
        print(f"[dry-run] Prepared {repo_id}: {len(pred_rows)} preds, {len(trace_rows)} traces -> {stage_dir}")
        return repo_id

    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=f"Upload artifacts and traces for {run_dir.name}",
    )
    print(f"Uploaded https://huggingface.co/datasets/{repo_id} ({len(pred_rows)} preds, {len(trace_rows)} traces)")
    return repo_id


def _ensure_collection(api: HfApi, namespace: str, repo_ids: list[str], title: str) -> str:
    col = None
    for existing in api.list_collections(owner=namespace):
        if existing.title == title:
            col = existing
            break
    if col is None:
        col = api.create_collection(title=title, namespace=namespace, description=COLLECTION_DESC, exists_ok=True)
    for rid in repo_ids:
        api.add_collection_item(collection_slug=col.slug, item_id=rid, item_type="dataset", exists_ok=True)
    url = f"https://huggingface.co/collections/{col.slug}"
    print(f"Collection ready: {url} ({len(repo_ids)} datasets)")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Export only this run directory instead of all completed runs")
    parser.add_argument("--namespace", default=HF_NAMESPACE)
    parser.add_argument("--collection-title", default=COLLECTION_TITLE)
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally without uploading to HF Hub")
    args = parser.parse_args()

    api = HfApi()
    targets = [args.run_dir] if args.run_dir else sorted(d for d in RUNS_DIR.iterdir() if d.is_dir())
    uploaded: list[str] = []
    for rd in targets:
        rid = _export_one_run(api, rd, args.namespace, args.dry_run)
        if rid:
            uploaded.append(rid)

    if uploaded and not args.dry_run:
        _ensure_collection(api, args.namespace, uploaded, args.collection_title)
    elif not uploaded:
        print("No completed llm_eval runs found to export.")


if __name__ == "__main__":
    main()
