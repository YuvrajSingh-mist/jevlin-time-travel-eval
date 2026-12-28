"""Deterministic scoring for dynamic-stake betting, Brier score, log loss, and RL reward."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .config import CONDITIONS, QUESTIONS_PATH, STARTING_BANKROLL


def clamp(p: float, eps: float = 1e-4) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def brier_score(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    return (float(p) - y) ** 2


def log_loss(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    pc = clamp(p)
    return -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))


def reward_from_brier(brier: float) -> float:
    return round(1.0 - brier, 6)


def score_bet(pred: dict[str, Any], outcome: bool) -> dict[str, Any]:
    """Score a single {prediction, bet_amount, confidence} decision."""
    p = float(pred["confidence"])
    side = str(pred["prediction"]).upper()
    stake = float(pred["bet_amount"])
    correct = (side == "YES") == bool(outcome)
    pnl = 0.0 if stake == 0.0 else (stake if correct else -stake)
    b = brier_score(p, outcome)
    ll = log_loss(p, outcome)
    return {
        "prediction": side,
        "confidence": round(p, 4),
        "bet_amount": round(stake, 2),
        "outcome": bool(outcome),
        "correct": correct,
        "passed": stake == 0.0,
        "pnl": round(pnl, 2),
        "brier": round(b, 4),
        "log_loss": round(ll, 4),
        "reward": reward_from_brier(b),
    }


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    bankroll = STARTING_BANKROLL
    curve = [STARTING_BANKROLL]
    total_wagered = 0.0
    for r in rows:
        total_wagered += r["bet_amount"]
        bankroll += r["pnl"]
        curve.append(round(bankroll, 2))
    active = [r for r in rows if not r["passed"]]
    return {
        "n": n,
        "bets_placed": len(active),
        "bets_passed": n - len(active),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / n, 4),
        "mean_brier": round(sum(r["brier"] for r in rows) / n, 4),
        "mean_log_loss": round(sum(r["log_loss"] for r in rows) / n, 4),
        "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
        "starting_bankroll": STARTING_BANKROLL,
        "ending_bankroll": round(bankroll, 2),
        "total_pnl": round(bankroll - STARTING_BANKROLL, 2),
        "total_wagered": round(total_wagered, 2),
        "roi_on_wagered": round(((bankroll - STARTING_BANKROLL) / total_wagered), 4) if total_wagered > 0 else 0.0,
        "curve": curve,
    }


def compute_summary(run_dir: Path) -> dict[str, Any]:
    questions_path = run_dir / "questions.json"
    if not questions_path.exists():
        questions_path = QUESTIONS_PATH
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    conditions: dict[str, Any] = {}
    for cond in CONDITIONS:
        cond_dir = run_dir / cond
        if not cond_dir.is_dir():
            continue
        rows = []
        for q in questions:
            pred_path = cond_dir / q["id"] / "prediction.json"
            if not pred_path.exists():
                continue
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            scored = score_bet(pred, q["outcome"])
            scored.update({
                "id": q["id"],
                "domain": q["domain"],
                "as_of": q["as_of"],
                "resolved_at": q["resolved_at"],
                "reasoning": pred.get("reasoning", ""),
                "citations": pred.get("citations", []),
                "searches": pred.get("searches", 0),
                "reads": pred.get("reads", 0),
            })
            rows.append(scored)
        if rows:
            conditions[cond] = {"metrics": summarize_condition(rows), "questions": rows}

    deltas: dict[str, Any] = {}
    if "no_search" in conditions and "dated_search" in conditions:
        ns = conditions["no_search"]["metrics"]
        ds = conditions["dated_search"]["metrics"]
        deltas["dated_minus_no_search_pnl"] = round(ds["total_pnl"] - ns["total_pnl"], 2)
        deltas["dated_minus_no_search_brier"] = round(ds["mean_brier"] - ns["mean_brier"], 4)
        deltas["memory_vs_coinflip_brier"] = round(0.25 - ns["mean_brier"], 4)

    summary = {"conditions": conditions, "deltas": deltas}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
