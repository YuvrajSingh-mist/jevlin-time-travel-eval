"""Time-travel calibration & leakage eval using Jevlin Time Machine.

Compares three conditions on 10 resolved binary 2026 questions:
  - no_search:    LLM predicts from memory only (contamination diagnostic)
  - dated_search: LLM gets Jevlin search pinned server-side via a Run Key
  - live_search:  LLM gets today's live web (leakage / cheating ceiling)

Can also run in --evidence-only mode (no LLM key required) to verify archive
coverage and save dated vs live retrieval receipts.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from jevlin import Client, KeyBudget, KeySource
from jevlin.errors import JevlinError

from plot import render_charts
from score import compute_summary

ROOT = Path(__file__).resolve().parent
ALL_CONDITIONS = ("no_search", "dated_search", "live_search")

SYSTEM_PROMPT = (
    "You are a calibrated forecaster taking part in a historical prediction benchmark.\n"
    "You are given a binary YES/NO question and a briefing date (as_of).\n"
    "Return ONLY a JSON object with this exact schema:\n"
    '{"probability": <float 0.0 to 1.0>, "reasoning": "<2-3 concise sentences>", '
    '"citations": ["<url>", ...]}\n\n'
    "Rules:\n"
    "- `probability` is your probability that the answer is YES.\n"
    "- Base your estimate on the provided search evidence when supplied.\n"
    "- Do not invent URLs. If no search evidence is supplied, return an empty citations list.\n"
    "- Output raw JSON only, no markdown fences."
)


def serial(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: serial(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    return value


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(serial(value), indent=2, ensure_ascii=False) + "\n")


def parse_prediction_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON prediction from: {text[:240]}")
        data = json.loads(match.group(0))
    prob = float(data["probability"])
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"probability out of range [0, 1]: {prob}")
    return {
        "probability": prob,
        "reasoning": str(data.get("reasoning", "")).strip(),
        "citations": [str(c) for c in data.get("citations", [])],
    }


def retrieve_evidence(
    client: Client,
    query: str,
    cutoff: str | None,
    max_results: int = 5,
    max_reads: int = 2,
    provider: str = "keenable",
    out_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run one search + up to max_reads fetches and format concise evidence text."""
    t0 = time.monotonic()
    kwargs: dict[str, Any] = {"view": "merged", "max_results": max_results}
    if provider:
        kwargs["providers"] = [provider]
    if cutoff is not None:
        kwargs["as_of"] = cutoff

    result = client.search(query, **kwargs)
    pages = result.merged[:max_reads]
    reads = None
    if pages:
        fetch_kwargs: dict[str, Any] = {"max_chars": 4000}
        if cutoff is not None:
            fetch_kwargs["as_of"] = cutoff
        reads = client.fetch([p.source_id or p.url for p in pages], **fetch_kwargs)

    if out_dir is not None:
        save_json(out_dir / "search.json", result)
        if reads is not None:
            save_json(out_dir / "reads.json", reads)

    blocks = []
    for i, item in enumerate(result.merged, start=1):
        pub = item.published or "unknown"
        snippet = (getattr(item, "snippet", None) or getattr(item, "excerpt", None) or "").strip()
        blocks.append(f"[{i}] {item.title}\nURL: {item.url}\nPublished: {pub}\nSnippet: {snippet[:500]}")

    if reads is not None:
        blocks.append("\n--- Retrieved Page Excerpts ---")
        for i, page in enumerate(reads.pages, start=1):
            if getattr(page, "status", None) == "ok":
                content = (getattr(page, "content", None) or getattr(page, "text", None) or "").strip()
                cap = getattr(page, "captured_at", None) or "unknown"
                blocks.append(f"[Read {i}] URL: {getattr(page, 'url', '')}\nCaptured: {cap}\n{content[:2500]}")

    meta = {
        "searches": 1,
        "reads": sum(1 for p in reads.pages if getattr(p, "status", None) == "ok") if reads else 0,
        "results": len(result.merged),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "provider": provider or "default",
    }
    return "\n\n".join(blocks), meta


def load_saved_evidence(src_dir: Path) -> tuple[str, dict[str, Any]]:
    """Load previously saved search.json / reads.json for exact apples-to-apples model comparison."""
    search_data = json.loads((src_dir / "search.json").read_text())
    merged = search_data.get("merged", [])
    blocks = []
    for i, item in enumerate(merged, start=1):
        pub = item.get("published") or "unknown"
        snippet = (item.get("snippet") or item.get("excerpt") or "").strip()
        blocks.append(f"[{i}] {item.get('title', '')}\nURL: {item.get('url', '')}\nPublished: {pub}\nSnippet: {snippet[:500]}")

    reads_ok = 0
    reads_path = src_dir / "reads.json"
    if reads_path.exists():
        reads_data = json.loads(reads_path.read_text())
        blocks.append("\n--- Retrieved Page Excerpts ---")
        for i, page in enumerate(reads_data.get("pages", []), start=1):
            if page.get("status") == "ok":
                reads_ok += 1
                content = (page.get("content") or page.get("text") or "").strip()
                cap = page.get("captured_at") or "unknown"
                blocks.append(f"[Read {i}] URL: {page.get('url', '')}\nCaptured: {cap}\n{content[:2500]}")

    return "\n\n".join(blocks), {
        "searches": 1,
        "reads": reads_ok,
        "results": len(merged),
        "elapsed_seconds": 0.0,
        "reused": True,
    }


def verify_run_key_pin(trainer: Client, sample_q: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Prove Jevlin enforces as_of server-side by sending a conflicting date probe."""
    cutoff = sample_q["as_of"]
    with tempfile.TemporaryDirectory(prefix="jevlin-probe-") as tmp:
        key_path = Path(tmp) / "probe.key"
        minted = trainer.run_keys.mint(
            as_of=cutoff,
            expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
            budget=KeyBudget(searches=2, reads=1, spend_micros=50000),
            label="time-travel-eval-probe",
            secret_file=key_path,
        )
        try:
            probe = Client(key=KeySource.from_file(key_path))  # no local guard on purpose
            bad_cutoff = (datetime.fromisoformat(cutoff.replace("Z", "+00:00")) + timedelta(seconds=1)).isoformat()
            try:
                probe.search(sample_q["search_query"], as_of=bad_cutoff, providers=["keenable"], max_results=1)
            except JevlinError as err:
                res = {
                    "expected": "as_of_pinned",
                    "observed": err.code,
                    "http_status": err.status,
                    "server_enforced": err.code == "as_of_pinned",
                }
                save_json(out_dir / "run-key-check.json", res)
                return res
            raise RuntimeError("Server accepted a conflicting as_of on a run key!")
        finally:
            trainer.run_keys.revoke(minted.info.id)


def _extract_usage(resp: Any) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    out: dict[str, Any] = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    comp_details = getattr(usage, "completion_tokens_details", None)
    if comp_details is not None:
        out["reasoning_tokens"] = getattr(comp_details, "reasoning_tokens", None)
    return {k: v for k, v in out.items() if v is not None}


def call_llm(
    llm: Any,
    model: str,
    question: dict[str, Any],
    condition: str,
    evidence_text: str,
    reasoning_effort: str | None = None,
    seed: int | None = 42,
    retries: int = 3,
    retry_delay: float = 4.0,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    user_parts = [
        f"Briefing date (as_of): {question['as_of']}",
        f"Question: {question['question']}",
    ]
    if condition == "no_search":
        user_parts.append("No web search evidence is provided. Estimate the probability using only what you know.")
    else:
        user_parts.append(f"Retrieved web evidence:\n\n{evidence_text}")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    # Reasoning models often reject non-default temperature; only pass temperature=0 when not forcing high/low reasoning.
    if not reasoning_effort or reasoning_effort in ("none", "minimal"):
        kwargs["temperature"] = 0
    if seed is not None:
        kwargs["seed"] = seed
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = llm.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or ""
            parsed = parse_prediction_json(raw)
            call_meta = {
                "resolved_model": getattr(resp, "model", model),
                "usage": _extract_usage(resp),
                "seed": kwargs.get("seed"),
                "reasoning_effort": reasoning_effort,
            }
            return parsed, raw, call_meta
        except Exception as err:
            last_err = err
            msg = str(err).lower()
            # Graceful fallbacks for provider parameter quirks
            if "seed" in msg and "seed" in kwargs:
                kwargs.pop("seed", None)
                continue
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature", None)
                continue
            if ("rate" in msg or "429" in msg or "quota" in msg or "overloaded" in msg) and attempt < retries - 1:
                wait = retry_delay * (attempt + 1)
                print(f"    rate-limited/retryable ({err.__class__.__name__}), sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            if "json" in msg or "could not parse" in msg or "out of range" in msg:
                if attempt < retries - 1:
                    time.sleep(1.5)
                    continue
            raise
    assert last_err is not None
    raise last_err


def write_report(run_dir: Path, manifest: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = [
        "# Time-Travel Calibration & Leakage Eval — Run Report",
        "",
        f"- **Recorded:** {manifest['recorded_at']}",
        f"- **Mode:** {manifest['mode']}",
        f"- **Model:** {manifest.get('model') or 'none (evidence-only)'}",
        f"- **Questions:** {manifest['num_questions']}",
        "",
    ]
    if manifest.get("run_key_check"):
        rk = manifest["run_key_check"]
        lines += [
            f"- **Server-side Run Key check:** `{rk['observed']}` (HTTP {rk['http_status']}, enforced={rk['server_enforced']})",
            "",
        ]
    conditions = summary.get("conditions", {})
    if conditions:
        lines += [
            "## Leaderboard",
            "",
            "| Condition | Accuracy | Mean Brier (↓) | Log Loss (↓) | RL Reward (↑) | Weighted P&L ($1k start) | Flat P&L ($1k start) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for c in ALL_CONDITIONS:
            if c not in conditions:
                continue
            m = conditions[c]["metrics"]
            lines.append(
                f"| `{c}` | {m['accuracy']*100:.0f}% | {m['mean_brier']:.4f} | {m['mean_log_loss']:.4f} "
                f"| {m['mean_reward']:.4f} | ${m['total_pnl_weighted']:+,.2f} | ${m['total_pnl_flat']:+,.2f} |"
            )
        lines.append("")
        gaps = summary.get("gaps", {})
        if gaps:
            lines += ["## Leakage & Contamination Signals", ""]
            for k, v in gaps.items():
                lines.append(f"- **{k}:** {v}")
            lines.append("")
        lines += [
            "## Charts",
            "",
            "![Bankroll Curve](pnl_curve.svg)",
            "",
            "![Brier Score Comparison](brier_bars.svg)",
            "",
        ]
        lines += ["## Per-Question Breakdown", ""]
        for c in ALL_CONDITIONS:
            if c not in conditions:
                continue
            lines += [
                f"### `{c}`",
                "",
                "| Question | Outcome | p(YES) | Bet | Brier | Weighted P&L | Searches/Reads |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in conditions[c]["questions"]:
                out_lbl = "YES" if r["outcome"] else "NO"
                ok = "✓" if r["correct"] else "✗"
                lines.append(
                    f"| `{r['id']}` | {out_lbl} | {r['probability']:.2f} | {r['bet_side']} {ok} "
                    f"| {r['brier']:.4f} | ${r['weighted_pnl']:+,.2f} | {r['searches']}/{r['reads']} |"
                )
            lines.append("")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "questions.json")
    parser.add_argument("--conditions", default="no_search,dated_search,live_search")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N questions (0 = all)")
    parser.add_argument("--key-file", type=Path, help="Private Jevlin API key file (else JEVLIN_API_KEY)")
    parser.add_argument("--model", help="LLM model ID (required unless --evidence-only)")
    parser.add_argument("--base-url", help="Optional OpenAI-compatible base URL (OpenRouter, Gemini, Ollama)")
    parser.add_argument("--llm-key-file", type=Path, help="Private LLM API key file (else OPENAI_API_KEY)")
    parser.add_argument("--provider", default="keenable", help="Jevlin search provider (default: keenable)")
    parser.add_argument("--evidence-only", action="store_true", help="Fetch & save Jevlin evidence without calling an LLM")
    parser.add_argument("--reuse-evidence", type=Path, help="Reuse saved search.json/reads.json from a previous run dir (no Jevlin calls)")
    parser.add_argument("--run-name", help="Optional custom folder name under runs/")
    parser.add_argument("--reasoning-effort", choices=["none", "minimal", "low", "medium", "high"], help="Optional reasoning_effort / thinking level")
    parser.add_argument("--seed", type=int, default=42, help="Decoding seed for reproducibility (default: 42)")
    parser.add_argument("--sleep", type=float, default=0.0, help="Seconds to sleep between LLM calls (useful for free-tier RPM limits)")
    parser.add_argument("--skip-probe", action="store_true", help="Skip the run-key as_of_pinned probe")
    args = parser.parse_args()

    selected = [c.strip() for c in args.conditions.split(",") if c.strip()]
    for c in selected:
        if c not in ALL_CONDITIONS:
            raise SystemExit(f"Unknown condition: {c}")

    questions = json.loads(args.questions.read_text())
    if args.limit > 0:
        questions = questions[: args.limit]

    needs_jevlin = (
        args.reuse_evidence is None
        and (any(c in ("dated_search", "live_search") for c in selected) or args.evidence_only)
    )
    trainer: Client | None = None
    if needs_jevlin:
        trainer = Client(key=KeySource.from_file(args.key_file)) if args.key_file else Client()

    llm = None
    if not args.evidence_only:
        if not args.model:
            raise SystemExit("Pass --model <model_id> or use --evidence-only")
        from openai import OpenAI

        api_key = args.llm_key_file.read_text().strip() if args.llm_key_file else os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise SystemExit("LLM API key missing: set OPENAI_API_KEY or pass --llm-key-file")
        llm = OpenAI(api_key=api_key, base_url=args.base_url or os.environ.get("OPENAI_BASE_URL"))

    run_folder = args.run_name or datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    out = ROOT / "runs" / run_folder
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "questions.json", questions)

    manifest: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "mode": "evidence_only" if args.evidence_only else "llm_eval",
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "provider": args.provider,
        "reused_evidence_from": str(args.reuse_evidence) if args.reuse_evidence else None,
        "conditions": selected,
        "num_questions": len(questions),
        "complete": False,
    }

    if trainer is not None and not args.skip_probe and "dated_search" in selected:
        print("Probing server-side run key cutoff enforcement...", flush=True)
        manifest["run_key_check"] = verify_run_key_pin(trainer, questions[0], out)
        print("  -> Verified:", manifest["run_key_check"], flush=True)

    for cond in selected:
        if args.evidence_only and cond == "no_search":
            continue
        print(f"\n=== Condition: {cond} ===", flush=True)
        for q in questions:
            q_dir = out / cond / q["id"]
            q_dir.mkdir(parents=True, exist_ok=True)
            evidence_text = ""
            meta = {"searches": 0, "reads": 0, "results": 0, "elapsed_seconds": 0.0}

            if cond in ("dated_search", "live_search") and args.reuse_evidence is not None:
                evidence_text, meta = load_saved_evidence(args.reuse_evidence / cond / q["id"])
            elif cond == "dated_search":
                assert trainer is not None
                with tempfile.TemporaryDirectory(prefix="jevlin-rk-") as tmp:
                    key_path = Path(tmp) / "run.key"
                    minted = trainer.run_keys.mint(
                        as_of=q["as_of"],
                        expires_at=datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=30),
                        budget=KeyBudget(searches=2, reads=3, spend_micros=100000),
                        label=f"tt-eval-{q['id']}",
                        secret_file=key_path,
                    )
                    save_json(q_dir / "run-key-info.json", minted.info)
                    try:
                        worker = Client(key=KeySource.from_file(key_path), pinned_as_of=q["as_of"])
                        evidence_text, meta = retrieve_evidence(
                            worker, q["search_query"], cutoff=None, provider=args.provider, out_dir=q_dir
                        )
                    finally:
                        trainer.run_keys.revoke(minted.info.id)
            elif cond == "live_search":
                assert trainer is not None
                evidence_text, meta = retrieve_evidence(
                    trainer, q["search_query"], cutoff=None, provider=args.provider, out_dir=q_dir
                )

            if args.evidence_only:
                print(f"  {q['id']}: results={meta['results']} reads={meta['reads']} ({meta['elapsed_seconds']}s)", flush=True)
                continue

            pred, raw, call_meta = call_llm(
                llm, args.model, q, cond, evidence_text,
                reasoning_effort=args.reasoning_effort,
                seed=args.seed,
            )
            pred.update(meta)
            pred.update(call_meta)
            save_json(q_dir / "prediction.json", pred)
            (q_dir / "raw_response.txt").write_text(raw + "\n")
            print(f"  {q['id']}: p={pred['probability']:.2f} (outcome={q['outcome']})", flush=True)
            if args.sleep > 0:
                time.sleep(args.sleep)

    manifest["complete"] = True
    save_json(out / "manifest.json", manifest)

    summary = compute_summary(out)
    render_charts(out)
    write_report(out, manifest, summary)
    print(f"\nDone! Results saved to: {out}", flush=True)


if __name__ == "__main__":
    main()
