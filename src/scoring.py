"""Pure-math scoring: bankroll P&L, accuracy, ROI, and cost/telemetry totals."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

from .config import CONDITIONS, QUESTIONS_PATH, STARTING_BANKROLL


def score_bet(pred: dict[str, Any], outcome: bool) -> dict[str, Any]:
    """Score a YES/NO bet on 1:1 even odds."""
    side = str(pred["prediction"]).upper()
    stake = float(pred["bet_amount"])
    correct = (side == "YES") == bool(outcome)
    return {
        "prediction": side,
        "bet_amount": round(stake, 2),
        "outcome": bool(outcome),
        "correct": correct,
        "passed": stake == 0.0,
        "pnl": round(0.0 if stake == 0.0 else (stake if correct else -stake), 2),
    }


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "variance": 0.0, "std": 0.0}
    mean = statistics.fmean(values)
    var = statistics.variance(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "variance": round(var, 6), "std": round(math.sqrt(var), 4)}


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    bankroll, wagered, curve = STARTING_BANKROLL, 0.0, [STARTING_BANKROLL]
    for r in rows:
        wagered += r["bet_amount"]
        bankroll += r["pnl"]
        curve.append(round(bankroll, 2))
    n = len(rows)
    pnl = bankroll - STARTING_BANKROLL
    return {
        "n": n,
        "bets_placed": sum(not r["passed"] for r in rows),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 4),
        "ending_bankroll": round(bankroll, 2),
        "total_pnl": round(pnl, 2),
        "total_wagered": round(wagered, 2),
        "roi_on_wagered": round(pnl / wagered, 4) if wagered else 0.0,
        "curve": curve,
    }


def _collect_round(run_dir: Path, cond: str, questions: list[dict[str, Any]], round_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for q in questions:
        pp = round_dir / q["id"] / "prediction.json"
        if not pp.exists():
            continue
        pred = json.loads(pp.read_text(encoding="utf-8"))
        row = score_bet(pred, q["outcome"])
        row.update({k: q[k] for k in ("id", "domain", "as_of", "resolved_at")})
        row.update({k: pred.get(k, d) for k, d in (("reasoning", ""), ("citations", []), ("usage", {}), ("jevlin_usage", {}), ("cutoff_violations", 0))})
        rows.append(row)
    return rows


def _sum_costs(rows: list[dict[str, Any]]) -> dict[str, Any]:
    or_costs = [float(r["usage"]["cost_usd"]) for r in rows if (r.get("usage") or {}).get("cost_usd") is not None]
    jv_micros = [int(r["jevlin_usage"].get("cost_micros", 0)) for r in rows if r.get("jevlin_usage")]
    or_usd = round(sum(or_costs), 6) if or_costs else 0.0
    jv_usd = round(sum(jv_micros) / 1_000_000, 6)
    return {
        "openrouter_cost_usd": or_usd,
        "jevlin_cost_micros": sum(jv_micros),
        "jevlin_cost_usd": jv_usd,
        "total_cost_usd": round(or_usd + jv_usd, 6),
        "openrouter_prompt_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in rows),
        "openrouter_completion_tokens": sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in rows),
        "openrouter_total_tokens": sum(int((r.get("usage") or {}).get("total_tokens", 0)) for r in rows),
        "jevlin_searches": sum(int((r.get("jevlin_usage") or {}).get("searches", 0)) for r in rows),
        "jevlin_fetches": sum(int((r.get("jevlin_usage") or {}).get("fetches", 0)) for r in rows),
        "jevlin_cache_hits": sum(int((r.get("jevlin_usage") or {}).get("cache_hits", 0)) for r in rows),
        "jevlin_latency_ms": sum(int((r.get("jevlin_usage") or {}).get("latency_ms", 0)) for r in rows),
    }


def compute_summary(run_dir: Path) -> dict[str, Any]:
    q_path = run_dir / "questions.json"
    questions = json.loads((q_path if q_path.exists() else QUESTIONS_PATH).read_text(encoding="utf-8"))

    conditions: dict[str, Any] = {}
    total_rows: list[dict[str, Any]] = []
    for cond in CONDITIONS:
        cond_dir = run_dir / cond
        if not cond_dir.is_dir():
            continue
        round_dirs = sorted(d for d in cond_dir.iterdir() if d.is_dir() and d.name.startswith("round_"))
        if round_dirs:
            all_round_rows = [_collect_round(run_dir, cond, questions, rd) for rd in round_dirs]
            per_round = [summarize_condition(rr) for rr in all_round_rows]
            per_round = [r for r in per_round if r]
            if not per_round:
                continue
            flat_rows = [row for rr in all_round_rows for row in rr]
            total_rows.extend(flat_rows)
            metrics = {
                **per_round[0],
                "rounds": len(per_round),
                "total_bets": len(flat_rows),
                "accuracy": round(sum(r["correct"] for r in flat_rows) / len(flat_rows), 4),
                "ending_bankroll": round(_stats([r["ending_bankroll"] for r in per_round])["mean"], 2),
                "total_pnl": round(_stats([r["total_pnl"] for r in per_round])["mean"], 2),
                "pnl_stats": _stats([r["total_pnl"] for r in per_round]),
                "costs": _sum_costs(flat_rows),
            }
            conditions[cond] = {
                "metrics": metrics,
                "rounds": per_round,
                "questions": all_round_rows[0],
            }
        else:
            rows = _collect_round(run_dir, cond, questions, cond_dir)
            if rows:
                total_rows.extend(rows)
                m = summarize_condition(rows)
                m["costs"] = _sum_costs(rows)
                conditions[cond] = {"metrics": m, "questions": rows}

    summary = {"conditions": conditions, "costs": _sum_costs(total_rows)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
