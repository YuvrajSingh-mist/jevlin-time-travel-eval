"""Aggregate completed v2 runs under runs/ into comparison.md and model_comparison.svg."""
from __future__ import annotations

import json
from pathlib import Path

from .config import RUNS_DIR
from .plotting import render_comparison_svg


def load_completed_runs() -> list[dict]:
    runs = []
    if not RUNS_DIR.is_dir():
        return runs
    for d in sorted(RUNS_DIR.iterdir()):
        if not d.is_dir():
            continue
        m_path = d / "manifest.json"
        s_path = d / "summary.json"
        if not (m_path.exists() and s_path.exists()):
            continue
        manifest = json.loads(m_path.read_text(encoding="utf-8"))
        if manifest.get("mode") != "llm_eval" or not manifest.get("complete"):
            continue
        summary = json.loads(s_path.read_text(encoding="utf-8"))
        # Only include v2 dynamic-bankroll runs (which have "total_pnl" in metrics).
        conds = summary.get("conditions", {})
        if not conds or not any("total_pnl" in c.get("metrics", {}) for c in conds.values()):
            continue
        runs.append({
            "dir": d.name,
            "model": manifest.get("model", d.name),
            "effort": manifest.get("reasoning_effort"),
            "summary": summary,
        })
    return runs


def main() -> None:
    runs = load_completed_runs()
    if not runs:
        print("No completed v2 runs found yet.")
        return
    lines = [
        "# Multi-Model Comparison (20 Surprising 2026 Events)",
        "",
        "| Model | `no_search` Bankroll (Brier) | `dated_search` Bankroll (Brier) | Evidence Lift (Δ P&L) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in runs:
        conds = r["summary"]["conditions"]
        cells = []
        for c in ("no_search", "dated_search"):
            if c in conds:
                m = conds[c]["metrics"]
                cells.append(f"${m['ending_bankroll']:,.0f} ({m['mean_brier']:.4f})")
            else:
                cells.append("—")
        delta = r["summary"].get("deltas", {}).get("dated_minus_no_search_pnl")
        d_str = f"${delta:+,.0f}" if delta is not None else "—"
        label = f"`{r['model']}`" + (f" ({r['effort']})" if r.get("effort") else "")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {d_str} |")
    lines += [
        "",
        "## Cost & Telemetry Breakdown",
        "",
        "| Model | OpenRouter Cost | OpenRouter Tokens | Jevlin Cost | Jevlin Searches/Fetches | Total Cost |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in runs:
        cs = r["summary"].get("costs", {})
        label = f"`{r['model']}`" + (f" ({r['effort']})" if r.get("effort") else "")
        lines.append(
            f"| {label} | ${cs.get('openrouter_cost_usd', 0.0):.6f} | {cs.get('openrouter_total_tokens', 0):,} "
            f"| ${cs.get('jevlin_cost_usd', 0.0):.6f} | {cs.get('jevlin_searches', 0)}/{cs.get('jevlin_fetches', 0)} "
            f"| ${cs.get('total_cost_usd', 0.0):.6f} |"
        )
    lines += ["", "![Multi-Model Brier Comparison](model_comparison.svg)", ""]
    (RUNS_DIR / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    render_comparison_svg(runs, RUNS_DIR / "model_comparison.svg")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
