"""Pure-math scoring: bankroll P&L, Brier score, log loss, and RL reward (1 - Brier)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import statistics
from typing import Any

from .config import CONDITIONS, QUESTIONS_PATH, STARTING_BANKROLL


def brier_score(p: float, outcome: bool) -> float:
    return (float(p) - (1.0 if outcome else 0.0)) ** 2


def log_loss(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    pc = max(1e-4, min(1.0 - 1e-4, float(p)))
    return -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))


def score_bet(pred: dict[str, Any], outcome: bool) -> dict[str, Any]:
    """Score a bet using API YES/NO logprob P(YES) when available (never self-reported)."""
    side = str(pred["prediction"]).upper()
    stake = float(pred["bet_amount"])
    correct = (side == "YES") == bool(outcome)
    p = pred.get("p_yes_logprob")
    b = round(brier_score(p, outcome), 4) if p is not None else None
    ll = round(log_loss(p, outcome), 4) if p is not None else None
    rew = round(1.0 - b, 6) if b is not None else None
    return {
        "prediction": side,
        "p_yes_logprob": p,
        "bet_amount": round(stake, 2),
        "outcome": bool(outcome),
        "correct": correct,
        "passed": stake == 0.0,
        "pnl": round(0.0 if stake == 0.0 else (stake if correct else -stake), 2),
        "brier": b,
        "log_loss": ll,
        "reward": rew,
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
    briers = [r["brier"] for r in rows if r["brier"] is not None]
    lls = [r["log_loss"] for r in rows if r["log_loss"] is not None]
    rews = [r["reward"] for r in rows if r["reward"] is not None]
    return {
        "n": n,
        "bets_placed": sum(not r["passed"] for r in rows),
        "accuracy": round(sum(r["correct"] for r in rows) / n, 4),
        "mean_brier": round(statistics.fmean(briers), 4) if briers else None,
        "mean_log_loss": round(statistics.fmean(lls), 4) if lls else None,
        "mean_reward": round(statistics.fmean(rews), 4) if rews else None,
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
        row.update({k: pred.get(k, d) for k, d in (("reasoning", ""), ("citations", []), ("usage", {}), ("jevlin_usage", {}))})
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
            briers = [r["mean_brier"] for r in per_round if r["mean_brier"] is not None]
            lls = [r["mean_log_loss"] for r in per_round if r["mean_log_loss"] is not None]
            rews = [r["mean_reward"] for r in per_round if r["mean_reward"] is not None]
            metrics = {
                **per_round[0],
                "rounds": len(per_round),
                "mean_brier": _stats(briers)["mean"] if briers else None,
                "mean_log_loss": _stats(lls)["mean"] if lls else None,
                "mean_reward": _stats(rews)["mean"] if rews else None,
                "ending_bankroll": round(_stats([r["ending_bankroll"] for r in per_round])["mean"], 2),
                "total_pnl": round(_stats([r["total_pnl"] for r in per_round])["mean"], 2),
                "brier_stats": _stats(briers) if briers else None,
                "pnl_stats": _stats([r["total_pnl"] for r in per_round]),
                "reward_stats": _stats(rews) if rews else None,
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

    deltas = {}
    if "no_search" in conditions and "dated_search" in conditions:
        ns, ds = conditions["no_search"]["metrics"], conditions["dated_search"]["metrics"]
        deltas = {
            "dated_minus_no_search_pnl": round(ds["total_pnl"] - ns["total_pnl"], 2),
            "dated_minus_no_search_brier": (
                round(ds["mean_brier"] - ns["mean_brier"], 4)
                if ds["mean_brier"] is not None and ns["mean_brier"] is not None
                else None
            ),
            "memory_vs_coinflip_brier": round(0.25 - ns["mean_brier"], 4) if ns["mean_brier"] is not None else None,
        }

    summary = {"conditions": conditions, "deltas": deltas, "costs": _sum_costs(total_rows)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
