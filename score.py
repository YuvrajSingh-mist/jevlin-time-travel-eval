"""Pure-math scoring for binary time-travel forecasting evals.

No LLM-as-judge needed: every prediction is a probability p in [0, 1]
scored against a verified binary outcome y in {0, 1}.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

STAKE_PER_QUESTION = 100.0
STARTING_BANKROLL = 1000.0


def clamp(p: float, eps: float = 1e-4) -> float:
    return max(eps, min(1.0 - eps, float(p)))


def brier_score(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    return (float(p) - y) ** 2


def log_loss(p: float, outcome: bool) -> float:
    y = 1.0 if outcome else 0.0
    pc = clamp(p)
    return -(y * math.log(pc) + (1.0 - y) * math.log(1.0 - pc))


def flat_bet_pnl(p: float, outcome: bool, stake: float = STAKE_PER_QUESTION) -> float:
    """Simple 1:1 even-money bet: bet YES if p >= 0.5, else NO."""
    bet_yes = float(p) >= 0.5
    won = bet_yes == bool(outcome)
    return stake if won else -stake


def confidence_weighted_pnl(p: float, outcome: bool, max_stake: float = STAKE_PER_QUESTION) -> float:
    """Bet |2p - 1| * max_stake at even odds so calibration matters."""
    edge = 2.0 * float(p) - 1.0
    stake = abs(edge) * max_stake
    if stake == 0.0:
        return 0.0
    bet_yes = edge > 0.0
    return stake if (bet_yes == bool(outcome)) else -stake


def reward_from_brier(brier: float) -> float:
    """RL-friendly scalar reward in [0, 1]: 1.0 is perfect, 0.75 is coin flip."""
    return round(1.0 - brier, 6)


def score_prediction(p: float, outcome: bool) -> dict[str, Any]:
    b = brier_score(p, outcome)
    ll = log_loss(p, outcome)
    fp = flat_bet_pnl(p, outcome)
    cp = confidence_weighted_pnl(p, outcome)
    return {
        "probability": round(float(p), 4),
        "outcome": bool(outcome),
        "bet_side": "YES" if float(p) >= 0.5 else "NO",
        "correct": (float(p) >= 0.5) == bool(outcome),
        "brier": round(b, 4),
        "log_loss": round(ll, 4),
        "reward": reward_from_brier(b),
        "flat_pnl": round(fp, 2),
        "weighted_pnl": round(cp, 2),
    }


def summarize_condition(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    n = len(rows)
    bankroll_flat = STARTING_BANKROLL
    bankroll_weighted = STARTING_BANKROLL
    curve_flat = [STARTING_BANKROLL]
    curve_weighted = [STARTING_BANKROLL]
    for r in rows:
        bankroll_flat += r["flat_pnl"]
        bankroll_weighted += r["weighted_pnl"]
        curve_flat.append(round(bankroll_flat, 2))
        curve_weighted.append(round(bankroll_weighted, 2))
    return {
        "n": n,
        "accuracy": round(sum(1 for r in rows if r["correct"]) / n, 4),
        "mean_brier": round(sum(r["brier"] for r in rows) / n, 4),
        "mean_log_loss": round(sum(r["log_loss"] for r in rows) / n, 4),
        "mean_reward": round(sum(r["reward"] for r in rows) / n, 4),
        "starting_bankroll": STARTING_BANKROLL,
        "ending_bankroll_flat": round(bankroll_flat, 2),
        "total_pnl_flat": round(bankroll_flat - STARTING_BANKROLL, 2),
        "ending_bankroll_weighted": round(bankroll_weighted, 2),
        "total_pnl_weighted": round(bankroll_weighted - STARTING_BANKROLL, 2),
        "curve_flat": curve_flat,
        "curve_weighted": curve_weighted,
    }


def compute_summary(run_dir: Path) -> dict[str, Any]:
    """Read prediction JSON files inside run_dir/<condition>/<qid>/prediction.json."""
    questions_path = run_dir / "questions.json"
    if not questions_path.exists():
        questions_path = Path(__file__).resolve().parent / "questions.json"
    questions = json.loads(questions_path.read_text())

    conditions: dict[str, Any] = {}
    for cond in ("no_search", "dated_search", "live_search"):
        cond_dir = run_dir / cond
        if not cond_dir.is_dir():
            continue
        rows = []
        for q in questions:
            pred_path = cond_dir / q["id"] / "prediction.json"
            if not pred_path.exists():
                continue
            pred = json.loads(pred_path.read_text())
            scored = score_prediction(pred["probability"], q["outcome"])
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
            conditions[cond] = {
                "metrics": summarize_condition(rows),
                "questions": rows,
            }

    gaps: dict[str, Any] = {}
    if "live_search" in conditions and "dated_search" in conditions:
        live = conditions["live_search"]["metrics"]
        dated = conditions["dated_search"]["metrics"]
        gaps["search_leakage_brier_delta"] = round(dated["mean_brier"] - live["mean_brier"], 4)
        gaps["search_leakage_pnl_weighted_delta"] = round(live["total_pnl_weighted"] - dated["total_pnl_weighted"], 2)
        gaps["search_leakage_pnl_flat_delta"] = round(live["total_pnl_flat"] - dated["total_pnl_flat"], 2)
    if "no_search" in conditions:
        ns = conditions["no_search"]["metrics"]
        # 0.25 is the Brier score of an uninformative 50/50 coin flip.
        gaps["memory_vs_coinflip_brier_delta"] = round(0.25 - ns["mean_brier"], 4)
        gaps["memory_signal_note"] = (
            "Positive delta means the no-search model beat a 50/50 coin flip — "
            "a signal of possible training-data contamination or strong priors."
        )

    summary = {"conditions": conditions, "gaps": gaps}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit("Usage: python score.py <run_dir>")
    result = compute_summary(Path(sys.argv[1]))
    print(json.dumps({k: v["metrics"] for k, v in result["conditions"].items()}, indent=2))
    print("Gaps:", json.dumps(result["gaps"], indent=2))
