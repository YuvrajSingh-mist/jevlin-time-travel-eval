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
    p, side, stake = float(pred["confidence"]), str(pred["prediction"]).upper(), float(pred["bet_amount"])
    correct = (side == "YES") == bool(outcome)
    b = brier_score(p, outcome)
    return {
        "prediction": side,
        "confidence": round(p, 4),
        "bet_amount": round(stake, 2),
        "outcome": bool(outcome),
        "correct": correct,
        "passed": stake == 0.0,
        "pnl": round(0.0 if stake == 0.0 else (stake if correct else -stake), 2),
        "brier": round(b, 4),
        "log_loss": round(log_loss(p, outcome), 4),
        "reward": round(1.0 - b, 6),
    }


def roc_auc(rows: list[dict[str, Any]]) -> float | None:
    """Threshold-free ROC AUC computed via pairwise Mann-Whitney U statistic."""
    pos = [r["confidence"] for r in rows if r["outcome"]]
    neg = [r["confidence"] for r in rows if not r["outcome"]]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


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
        "roc_auc": roc_auc(rows),
        "mean_brier": round(sum(r["brier"] for r in rows) / n, 4),
        "mean_log_loss": round(sum(r["log_loss"] for r in rows) / n, 4),
        "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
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
        row.update({k: pred.get(k, d) for k, d in (("reasoning", ""), ("citations", []), ("searches", 0), ("reads", 0))})
        rows.append(row)
    return rows


def compute_summary(run_dir: Path) -> dict[str, Any]:
    q_path = run_dir / "questions.json"
    questions = json.loads((q_path if q_path.exists() else QUESTIONS_PATH).read_text(encoding="utf-8"))

    conditions: dict[str, Any] = {}
    for cond in CONDITIONS:
        cond_dir = run_dir / cond
        if not cond_dir.is_dir():
            continue
        round_dirs = sorted(d for d in cond_dir.iterdir() if d.is_dir() and d.name.startswith("round_"))
        if round_dirs:
            per_round = [summarize_condition(_collect_round(run_dir, cond, questions, rd)) for rd in round_dirs]
            per_round = [r for r in per_round if r]
            if not per_round:
                continue
            metrics = {
                **per_round[0],
                "rounds": len(per_round),
                "mean_brier": _stats([r["mean_brier"] for r in per_round])["mean"],
                "mean_log_loss": _stats([r["mean_log_loss"] for r in per_round])["mean"],
                "mean_reward": _stats([r["mean_reward"] for r in per_round])["mean"],
                "ending_bankroll": round(_stats([r["ending_bankroll"] for r in per_round])["mean"], 2),
                "total_pnl": round(_stats([r["total_pnl"] for r in per_round])["mean"], 2),
                "brier_stats": _stats([r["mean_brier"] for r in per_round]),
                "pnl_stats": _stats([r["total_pnl"] for r in per_round]),
                "reward_stats": _stats([r["mean_reward"] for r in per_round]),
                "auc_stats": _stats([r["roc_auc"] for r in per_round if r["roc_auc"] is not None]),
            }
            conditions[cond] = {
                "metrics": metrics,
                "rounds": per_round,
                "questions": _collect_round(run_dir, cond, questions, round_dirs[0]),
            }
        else:
            rows = _collect_round(run_dir, cond, questions, cond_dir)
            if rows:
                conditions[cond] = {"metrics": summarize_condition(rows), "questions": rows}

    deltas = {}
    if "no_search" in conditions and "dated_search" in conditions:
        ns, ds = conditions["no_search"]["metrics"], conditions["dated_search"]["metrics"]
        deltas = {
            "dated_minus_no_search_pnl": round(ds["total_pnl"] - ns["total_pnl"], 2),
            "dated_minus_no_search_brier": round(ds["mean_brier"] - ns["mean_brier"], 4),
            "memory_vs_coinflip_brier": round(0.25 - ns["mean_brier"], 4),
        }

    summary = {"conditions": conditions, "deltas": deltas}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
