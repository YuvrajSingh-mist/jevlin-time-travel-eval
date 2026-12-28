"""Clean CLI runner for the Jevlin Time Travel Experiment (no_search vs. dated_search)."""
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

from .config import (
    CONDITIONS,
    DEFAULT_SEED,
    QUESTIONS_PATH,
    RUNS_DIR,
    STARTING_BANKROLL,
    SYSTEM_PROMPT,
)
from .evidence import capture_dated_evidence, load_saved_evidence, save_json, verify_run_key_pin
from .models import call_model, resolve_spec
from .plotting import render_charts
from .scoring import compute_summary


def write_report(run_dir: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = [
        "# Jevlin Time Travel Experiment — Run Report",
        "",
        f"- **Recorded:** {manifest['recorded_at']}",
        f"- **Model:** `{manifest['model']}` (effort: `{manifest.get('reasoning_effort') or 'default'}`)",
        f"- **Seed:** `{manifest['seed']}`",
        f"- **Questions:** {manifest['num_questions']}",
        "",
    ]
    if manifest.get("run_key_check"):
        rk = manifest["run_key_check"]
        lines += [f"- **Server Run Key probe:** `{rk['observed']}` (HTTP {rk['http_status']}, enforced={rk['server_enforced']})", ""]

    conds = summary.get("conditions", {})
    if conds:
        lines += [
            "## Summary",
            "",
            "| Condition | Bets Placed | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Ending Bankroll | Total P&L | ROI on Wagered |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for c in CONDITIONS:
            if c not in conds:
                continue
            m = conds[c]["metrics"]
            lines.append(
                f"| `{c}` | {m['bets_placed']}/{m['n']} | {m['accuracy']*100:.0f}% | {m['mean_brier']:.4f} "
                f"| {m['mean_log_loss']:.4f} | {m['mean_reward']:.4f} | ${m['ending_bankroll']:,.2f} "
                f"| ${m['total_pnl']:+,.2f} | {m['roi_on_wagered']*100:+.1f}% |"
            )
        lines += ["", "![Bankroll Curve](pnl_curve.svg)", "", "![Brier Score Comparison](brier_bars.svg)", ""]
        for c in CONDITIONS:
            if c not in conds:
                continue
            lines += [
                f"### `{c}`",
                "",
                "| Question | Outcome | Bet | Stake | Conf P(YES) | P&L | Brier |",
                "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
            ]
            for r in conds[c]["questions"]:
                out = "YES" if r["outcome"] else "NO"
                ok = "PASS" if r["passed"] else ("✓" if r["correct"] else "✗")
                lines.append(
                    f"| `{r['id']}` | {out} | {r['prediction']} ({ok}) | ${r['bet_amount']:,.0f} "
                    f"| {r['confidence']:.2f} | ${r['pnl']:+,.0f} | {r['brier']:.4f} |"
                )
            lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Model alias from src/config.py or provider model ID")
    parser.add_argument("--effort", choices=["none", "minimal", "low", "medium", "high"], help="Override reasoning effort")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--conditions", default="no_search,dated_search")
    parser.add_argument("--limit", type=int, default=0, help="Run first N questions only (0 = all)")
    parser.add_argument("--reuse-evidence", type=Path, help="Reuse saved dated_search evidence dir (no Jevlin calls)")
    parser.add_argument("--evidence-only", action="store_true", help="Capture dated Jevlin evidence without calling an LLM")
    parser.add_argument("--jevlin-key-file", type=Path, help="Optional Jevlin key file (else JEVLIN_API_KEY)")
    parser.add_argument("--provider", default="keenable", help="Jevlin search provider")
    parser.add_argument("--run-name", help="Folder name under runs/")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--skip-probe", action="store_true")
    args = parser.parse_args()

    selected = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in selected:
        if c not in CONDITIONS:
            raise SystemExit(f"Unsupported condition `{c}`. Allowed: {CONDITIONS}")

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.limit > 0:
        questions = questions[: args.limit]

    spec = None
    if not args.evidence_only:
        if not args.model:
            raise SystemExit("Pass --model <alias_or_id> or --evidence-only")
        spec = resolve_spec(args.model)

    needs_jevlin = args.reuse_evidence is None and ("dated_search" in selected or args.evidence_only)
    trainer: Client | None = None
    if needs_jevlin:
        trainer = Client(key=KeySource.from_file(args.jevlin_key_file)) if args.jevlin_key_file else Client()

    run_folder = args.run_name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    out = RUNS_DIR / run_folder
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "questions.json", questions)

    effort = args.effort if args.effort is not None else (spec.default_effort if spec else None)
    manifest: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "mode": "evidence_only" if args.evidence_only else "llm_eval",
        "model": spec.model_id if spec else None,
        "model_alias": spec.alias if spec else None,
        "reasoning_effort": effort,
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "provider": spec.provider if spec else "jevlin",
        "reused_evidence_from": str(args.reuse_evidence) if args.reuse_evidence else None,
        "conditions": selected,
        "num_questions": len(questions),
        "starting_bankroll": STARTING_BANKROLL,
        "complete": False,
    }

    if trainer is not None and not args.skip_probe and ("dated_search" in selected or args.evidence_only):
        print("Probing server-side Run Key enforcement...", flush=True)
        manifest["run_key_check"] = verify_run_key_pin(trainer, questions[0], out)
        print("  ->", manifest["run_key_check"], flush=True)

    for cond in selected:
        if args.evidence_only and cond != "dated_search":
            continue
        print(f"\n=== Condition: {cond} ===", flush=True)
        bankroll = STARTING_BANKROLL
        for q in questions:
            q_dir = out / cond / q["id"]
            q_dir.mkdir(parents=True, exist_ok=True)
            evidence_text = ""
            meta: dict[str, Any] = {"searches": 0, "reads": 0, "results": 0, "elapsed_seconds": 0.0}

            if cond == "dated_search":
                if args.reuse_evidence is not None:
                    evidence_text, meta = load_saved_evidence(args.reuse_evidence / "dated_search" / q["id"])
                else:
                    assert trainer is not None
                    evidence_text, meta = capture_dated_evidence(trainer, q, q_dir, provider=args.provider)

            if args.evidence_only:
                print(f"  {q['id']}: results={meta['results']} reads={meta['reads']} ({meta['elapsed_seconds']}s)", flush=True)
                continue

            assert spec is not None
            pred, raw, call_meta = call_model(
                spec, q, cond, evidence_text, bankroll_remaining=bankroll, effort=effort, seed=args.seed
            )
            correct = (pred["prediction"] == "YES") == bool(q["outcome"])
            pnl = 0.0 if pred["bet_amount"] == 0 else (pred["bet_amount"] if correct else -pred["bet_amount"])
            bankroll = round(bankroll + pnl, 2)
            pred.update(meta)
            pred.update(call_meta)
            pred["bankroll_after"] = bankroll
            save_json(q_dir / "prediction.json", pred)
            (q_dir / "raw_response.txt").write_text(raw + "\n", encoding="utf-8")
            print(
                f"  {q['id']}: {pred['prediction']} ${pred['bet_amount']:.0f} (conf={pred['confidence']:.2f}) "
                f"-> {'WIN' if correct else 'LOSS'} ${pnl:+.0f} | bankroll=${bankroll:,.0f}",
                flush=True,
            )
            if spec.sleep_seconds > 0:
                time.sleep(spec.sleep_seconds)

    manifest["complete"] = True
    save_json(out / "manifest.json", manifest)
    summary = compute_summary(out)
    render_charts(out)
    write_report(out, manifest, summary)
    print(f"\nSaved to: {out}", flush=True)


if __name__ == "__main__":
    main()
