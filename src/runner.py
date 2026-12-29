"""CLI runner for the Jevlin Time Travel Experiment (no_search vs. dated_search)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from typing import Any

from dotenv import load_dotenv
from jevlin import Client, KeySource

load_dotenv()

from langfuse import get_client

from .config import (
    CONDITIONS,
    DEFAULT_ROUNDS,
    DEFAULT_SEED,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    QUESTIONS_PATH,
    RUNS_DIR,
    STARTING_BANKROLL,
)
from .helpers import check_citations, save_json
from .models import call_model, resolve_spec
from .plotting import render_charts
from .prompts import MIN_BET, SYSTEM_PROMPT
from .scoring import brier_score, compute_summary
from .tools import JevlinToolSession


def write_report(run_dir: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = [
        "# Jevlin Time Travel Experiment — Run Report",
        "",
        f"- **Model:** `{manifest['model']}` (`{manifest.get('reasoning_effort') or 'default'}`) · **Seed:** `{manifest['seed']}` · **Questions:** {manifest['num_questions']}",
        "",
    ]
    conds = summary.get("conditions", {})
    if conds:
        lines += [
            "| Condition | Bets | Acc | Brier (↓) | Log Loss (↓) | Reward (↑) | Ending | P&L | ROI |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for c in CONDITIONS:
            if c in conds:
                m = conds[c]["metrics"]
                b_str = f"{m['mean_brier']:.4f}" if m.get("mean_brier") is not None else "n/a"
                ll_str = f"{m['mean_log_loss']:.4f}" if m.get("mean_log_loss") is not None else "n/a"
                r_str = f"{m['mean_reward']:.4f}" if m.get("mean_reward") is not None else "n/a"
                lines.append(
                    f"| `{c}` | {m['bets_placed']}/{m['n']} | {m['accuracy']*100:.0f}% | {b_str} "
                    f"| {ll_str} | {r_str} | ${m['ending_bankroll']:,.0f} "
                    f"| ${m['total_pnl']:+,.0f} | {m['roi_on_wagered']*100:+.1f}% |"
                )
        lines += [
            "",
            "## Cost & Telemetry",
            "",
            "| Condition | OpenRouter Cost | OpenRouter Tokens | Jevlin Cost | Jevlin Searches/Fetches | Cache Hits | Total Cost |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for c in CONDITIONS:
            if c in conds:
                cs = conds[c]["metrics"].get("costs", {})
                lines.append(
                    f"| `{c}` | ${cs.get('openrouter_cost_usd', 0.0):.6f} | {cs.get('openrouter_total_tokens', 0):,} "
                    f"| ${cs.get('jevlin_cost_usd', 0.0):.6f} | {cs.get('jevlin_searches', 0)}/{cs.get('jevlin_fetches', 0)} "
                    f"| {cs.get('jevlin_cache_hits', 0)} | ${cs.get('total_cost_usd', 0.0):.6f} |"
                )
        tc = summary.get("costs", {})
        lines.append(
            f"| **Total** | **${tc.get('openrouter_cost_usd', 0.0):.6f}** | **{tc.get('openrouter_total_tokens', 0):,}** "
            f"| **${tc.get('jevlin_cost_usd', 0.0):.6f}** | **{tc.get('jevlin_searches', 0)}/{tc.get('jevlin_fetches', 0)}** "
            f"| **{tc.get('jevlin_cache_hits', 0)}** | **${tc.get('total_cost_usd', 0.0):.6f}** |"
        )
        lines += ["", "![Bankroll](pnl_curve.svg)", "", "![Brier](brier_bars.svg)", ""]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model")
    p.add_argument("--effort", choices=["none", "minimal", "low", "medium", "high"])
    p.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    p.add_argument("--conditions", default="dated_search")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reuse-evidence", type=Path)
    p.add_argument("--evidence-only", action="store_true")
    p.add_argument("--provider", default="keenable")
    p.add_argument("--run-name")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Rounds per condition with the same seed (default: 3)")
    p.add_argument("--skip-probe", action="store_true")
    args = p.parse_args()

    selected = [c.strip() for c in args.conditions.split(",") if c.strip()]
    if any(c not in CONDITIONS for c in selected):
        raise SystemExit(f"Allowed conditions: {CONDITIONS}")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.limit > 0:
        questions = questions[: args.limit]

    spec = None if args.evidence_only else resolve_spec(args.model or "")
    if not args.evidence_only and not args.model:
        raise SystemExit("Pass --model <alias_or_id> or --evidence-only")

    trainer = Client() if (args.reuse_evidence is None and ("dated_search" in selected or args.evidence_only)) else None
    out = RUNS_DIR / (args.run_name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ"))
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "questions.json", questions)

    effort = args.effort if args.effort is not None else (spec.default_effort if spec else None)
    manifest: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "mode": "evidence_only" if args.evidence_only else "llm_eval",
        "model": spec.model_id if spec else None,
        "reasoning_effort": effort,
        "seed": args.seed,
        "rounds": 1 if args.evidence_only else args.rounds,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "reused_evidence_from": str(args.reuse_evidence) if args.reuse_evidence else None,
        "conditions": selected,
        "num_questions": len(questions),
        "starting_bankroll": STARTING_BANKROLL,
        "complete": False,
    }

    if trainer and not args.skip_probe and ("dated_search" in selected or args.evidence_only):
        print("Using direct Jevlin search/fetch endpoints (no Run Keys).", flush=True)

    for cond in selected:
        num_rounds = args.rounds
        for rnd in range(1, num_rounds + 1):
            print(f"\n=== {cond} (round {rnd}/{num_rounds}) ===", flush=True)
            bankroll = STARTING_BANKROLL
            ledger: list[str] = []
            base_dir = out / cond / f"round_{rnd}"
            for q in questions:
                if bankroll < MIN_BET:
                    print(f"  r{rnd} {q['id']}: BANKROLL BELOW ${MIN_BET:.0f} (${bankroll:.2f}), stopping round.", flush=True)
                    break
                q_dir = base_dir / q["id"]
                q_dir.mkdir(parents=True, exist_ok=True)
                session = JevlinToolSession(trainer, q["as_of"], provider=args.provider) if (cond == "dated_search" and trainer) else None
                assert spec is not None
                session_id = f"{out.name}/{cond}/round_{rnd}"
                pred, raw, call_meta = call_model(
                    spec, q, bankroll, ledger_summary="\n".join(ledger),
                    effort=effort, seed=args.seed, tool_session=session,
                    session_id=session_id, condition=cond, round_num=rnd,
                )
                cite_audit = check_citations(
                    pred["citations"],
                    session.seen_sources if session else {},
                    q["as_of"],
                )
                ok = (pred["prediction"] == "YES") == bool(q["outcome"])
                pnl = pred["bet_amount"] if ok else -pred["bet_amount"]
                bankroll = round(bankroll + pnl, 2)
                trace_id = call_meta.get("langfuse_trace_id")
                if trace_id:
                    lf = get_client()
                    lf.create_score(trace_id=trace_id, name="pnl", value=float(pnl))
                    lf.create_score(trace_id=trace_id, name="correct", value=1.0 if ok else 0.0)
                    lf.create_score(trace_id=trace_id, name="cutoff_violations", value=float(call_meta["cutoff_violations"]))
                    lf.create_score(trace_id=trace_id, name="cite_after_cutoff", value=float(cite_audit["after_cutoff_count"]))
                    lf.create_score(trace_id=trace_id, name="cheating_detected", value=1.0 if (call_meta["cutoff_violations"] > 0 or cite_audit["cheating_detected"]) else 0.0)
                    if call_meta.get("p_yes_logprob") is not None:
                        b = round(brier_score(call_meta["p_yes_logprob"], q["outcome"]), 4)
                        lf.create_score(trace_id=trace_id, name="brier", value=b)
                        lf.create_score(trace_id=trace_id, name="reward", value=round(1.0 - b, 4))
                    if (call_meta.get("usage") or {}).get("cost_usd") is not None:
                        lf.create_score(trace_id=trace_id, name="openrouter_cost_usd", value=float(call_meta["usage"]["cost_usd"]))
                    if call_meta.get("jevlin_usage"):
                        lf.create_score(trace_id=trace_id, name="jevlin_cost_usd", value=float(call_meta["jevlin_usage"]["cost_usd"]))
                cite_list = ", ".join(pred["citations"]) if pred["citations"] else "none"
                thinking_block = "\n    ".join(call_meta.get("reasoning_traces", []))
                thinking_line = f"\n  Internal thinking:\n    {thinking_block}" if thinking_block else ""
                ledger.append(
                    f"- [{q['id']}] (as_of={q['as_of']}) Question: {q['question']}\n"
                    f"  Bet: {pred['prediction']} ${pred['bet_amount']:.0f} "
                    f"-> {'WIN' if ok else 'LOSS'} (${pnl:+.0f}), bankroll=${bankroll:,.0f}"
                    f"{thinking_line}\n"
                    f"  Your reasoning: {pred['reasoning']}\n"
                    f"  Citations: {cite_list}"
                )
                trace = call_meta.pop("trace", [])
                save_json(q_dir / "trace.json", {
                    "question_id": q["id"],
                    "as_of": q["as_of"],
                    "cutoff_violations": call_meta["cutoff_violations"],
                    "citation_audit": cite_audit,
                    "turns": trace,
                })
                pred.update({**call_meta, "citation_audit": cite_audit, "round": rnd, "bankroll_after": bankroll})
                save_json(q_dir / "prediction.json", pred)
                (q_dir / "raw_response.txt").write_text(raw + "\n", encoding="utf-8")
                p_str = f"{call_meta['p_yes_logprob']:.2f}" if call_meta.get("p_yes_logprob") is not None else "n/a"
                print(
                    f"  r{rnd} {q['id']}: {pred['prediction']} ${pred['bet_amount']:.0f} (p_lp={p_str}) "
                    f"-> ${pnl:+.0f} | bankroll=${bankroll:,.0f} | cite_violations={cite_audit['after_cutoff_count']} "
                    f"| tool_violations={call_meta['cutoff_violations']}",
                    flush=True,
                )

    manifest["complete"] = True
    save_json(out / "manifest.json", manifest)
    summary = compute_summary(out)
    render_charts(out)
    write_report(out, manifest, summary)
    get_client().flush()
    print(f"\nSaved: {out}", flush=True)


if __name__ == "__main__":
    main()
