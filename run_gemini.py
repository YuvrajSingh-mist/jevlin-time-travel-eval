"""Run the exact same saved Jevlin evidence eval via Gemini's native generateContent API.

Reuses eval.py's prompt, parser, and saved evidence loader so results are 100% comparable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any

from eval import ALL_CONDITIONS, ROOT, SYSTEM_PROMPT, load_saved_evidence, parse_prediction_json, save_json, write_report
from plot import render_charts
from score import compute_summary


def call_gemini(
    api_key: str,
    model: str,
    question: dict[str, Any],
    condition: str,
    evidence_text: str,
    thinking_level: str | None = None,
    seed: int = 42,
    retries: int = 4,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    user_parts = [
        f"Briefing date (as_of): {question['as_of']}",
        f"Question: {question['question']}",
    ]
    if condition == "no_search":
        user_parts.append("No web search evidence is provided. Estimate the probability using only what you know.")
    else:
        user_parts.append(f"Retrieved web evidence:\n\n{evidence_text}")

    gen_cfg: dict[str, Any] = {"seed": seed}
    if thinking_level:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": thinking_level.upper()}

    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": "\n\n".join(user_parts)}]}],
        "generationConfig": gen_cfg,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
            cand = resp["candidates"][0]
            parts = cand.get("content", {}).get("parts", [])
            # Skip thought parts if returned; take the final text part.
            text_parts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
            raw = "\n".join(text_parts).strip()
            parsed = parse_prediction_json(raw)
            um = resp.get("usageMetadata", {})
            usage = {
                k: v for k, v in {
                    "prompt_tokens": um.get("promptTokenCount"),
                    "completion_tokens": um.get("candidatesTokenCount"),
                    "reasoning_tokens": um.get("thoughtsTokenCount"),
                    "total_tokens": um.get("totalTokenCount"),
                }.items() if v is not None
            }
            call_meta = {
                "resolved_model": resp.get("modelVersion", model),
                "usage": usage,
                "seed": seed,
                "reasoning_effort": thinking_level.lower() if thinking_level else None,
            }
            return parsed, raw, call_meta
        except urllib.error.HTTPError as err:
            last_err = err
            code = err.code
            msg = err.read().decode("utf-8", "ignore")[:240]
            if code in (429, 500, 503, 504) and attempt < retries - 1:
                wait = 5.0 * (attempt + 1)
                print(f"    retryable HTTP {code}, sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini HTTP {code}: {msg}") from err
        except Exception as err:
            last_err = err
            if attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="gemini-helium")
    parser.add_argument("--thinking-level", choices=["MINIMAL", "LOW", "MEDIUM", "HIGH"])
    parser.add_argument("--reuse-evidence", type=Path, required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sleep", type=float, default=4.5)
    args = parser.parse_args()

    api_key = args.key_file.read_text().strip()
    questions = json.loads((ROOT / "questions.json").read_text())
    out = ROOT / "runs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "questions.json", questions)

    manifest = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "mode": "llm_eval",
        "model": args.model,
        "reasoning_effort": args.thinking_level.lower() if args.thinking_level else None,
        "seed": args.seed,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "provider": "gemini-native",
        "reused_evidence_from": str(args.reuse_evidence),
        "conditions": list(ALL_CONDITIONS),
        "num_questions": len(questions),
        "complete": False,
    }

    for cond in ALL_CONDITIONS:
        print(f"\n=== Condition: {cond} ===", flush=True)
        for q in questions:
            q_dir = out / cond / q["id"]
            q_dir.mkdir(parents=True, exist_ok=True)
            evidence_text = ""
            meta: dict[str, Any] = {"searches": 0, "reads": 0, "results": 0, "elapsed_seconds": 0.0}
            if cond in ("dated_search", "live_search"):
                evidence_text, meta = load_saved_evidence(args.reuse_evidence / cond / q["id"])
            pred, raw, call_meta = call_gemini(
                api_key, args.model, q, cond, evidence_text,
                thinking_level=args.thinking_level, seed=args.seed,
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
