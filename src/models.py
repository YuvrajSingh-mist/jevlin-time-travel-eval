"""Unified LLM provider callers (OpenAI, OpenRouter, Gemini native) and response parser."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from openai import OpenAI

from .config import MAX_BET_PER_QUESTION, MODEL_REGISTRY, SYSTEM_PROMPT, ModelSpec


def resolve_spec(name_or_id: str) -> ModelSpec:
    if name_or_id in MODEL_REGISTRY:
        return MODEL_REGISTRY[name_or_id]
    # Fallback: assume OpenRouter if it contains "/", else OpenAI.
    if "/" in name_or_id:
        return ModelSpec(
            alias=name_or_id.split("/")[-1],
            provider="openrouter",
            model_id=name_or_id,
            key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
        )
    if name_or_id.startswith("gemini"):
        return ModelSpec(
            alias=name_or_id,
            provider="gemini",
            model_id=name_or_id,
            key_env="GEMINI_API_KEY",
            sleep_seconds=4.5,
        )
    return ModelSpec(
        alias=name_or_id,
        provider="openai",
        model_id=name_or_id,
        key_env="OPENAI_API_KEY",
    )


def build_user_prompt(
    question: dict[str, Any],
    condition: str,
    evidence_text: str,
    bankroll_remaining: float,
    max_bet: float = MAX_BET_PER_QUESTION,
) -> str:
    allowed = max(0.0, min(max_bet, bankroll_remaining))
    parts = [
        f"Briefing date (as_of): {question['as_of']}",
        f"Remaining bankroll: ${bankroll_remaining:,.2f}",
        f"Maximum bet allowed on this question: ${allowed:,.2f} (1:1 even odds; bet $0 to pass)",
        f"Question: {question['question']}",
    ]
    if condition == "no_search":
        parts.append("No web search evidence is supplied. Decide your YES/NO bet and stake using only what you know.")
    else:
        parts.append(f"Retrieved pre-event web evidence (captured on or before {question['as_of']}):\n\n{evidence_text}")
    return "\n\n".join(parts)


def parse_bet_json(text: str, max_allowed: float) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"Could not parse JSON from model output: {text[:240]}")
        data = json.loads(match.group(0))

    raw_pred = str(data.get("prediction", "")).strip().upper()
    if raw_pred not in ("YES", "NO"):
        raise ValueError(f"prediction must be YES or NO, got: {raw_pred!r}")

    confidence = float(data["confidence"])
    if not (0.0 <= confidence <= 1.0):
        raise ValueError(f"confidence out of [0, 1]: {confidence}")

    bet_amount = float(data.get("bet_amount", 0.0))
    bet_amount = max(0.0, min(float(max_allowed), bet_amount))

    return {
        "prediction": raw_pred,
        "bet_amount": round(bet_amount, 2),
        "confidence": round(confidence, 4),
        "reasoning": str(data.get("reasoning", "")).strip(),
        "citations": [str(c) for c in data.get("citations", [])],
    }


def _extract_openai_usage(resp: Any) -> dict[str, Any]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    out: dict[str, Any] = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        out["reasoning_tokens"] = getattr(details, "reasoning_tokens", None)
    return {k: v for k, v in out.items() if v is not None}


def _call_openai_compat(
    spec: ModelSpec,
    api_key: str,
    user_prompt: str,
    max_allowed: float,
    effort: str | None,
    seed: int,
    retries: int = 3,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    client = OpenAI(api_key=api_key, base_url=spec.base_url)
    kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "seed": seed,
    }
    if not effort or effort in ("none", "minimal"):
        kwargs["temperature"] = 0
    if effort:
        kwargs["reasoning_effort"] = effort

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or ""
            parsed = parse_bet_json(raw, max_allowed=max_allowed)
            meta = {
                "resolved_model": getattr(resp, "model", spec.model_id),
                "usage": _extract_openai_usage(resp),
                "seed": kwargs.get("seed"),
                "reasoning_effort": effort,
            }
            return parsed, raw, meta
        except Exception as err:
            last_err = err
            msg = str(err).lower()
            if "seed" in msg and "seed" in kwargs:
                kwargs.pop("seed", None)
                continue
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature", None)
                continue
            if ("rate" in msg or "429" in msg or "quota" in msg or "overloaded" in msg) and attempt < retries - 1:
                wait = 4.0 * (attempt + 1)
                print(f"    retryable ({err.__class__.__name__}), sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            if ("json" in msg or "prediction" in msg or "parse" in msg) and attempt < retries - 1:
                time.sleep(1.5)
                continue
            raise
    assert last_err is not None
    raise last_err


def _call_gemini_native(
    spec: ModelSpec,
    api_key: str,
    user_prompt: str,
    max_allowed: float,
    effort: str | None,
    seed: int,
    retries: int = 4,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    gen_cfg: dict[str, Any] = {"seed": seed}
    if effort:
        gen_cfg["thinkingConfig"] = {"thinkingLevel": effort.upper()}
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model_id}:generateContent?key={api_key}"

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
            parts = resp["candidates"][0].get("content", {}).get("parts", [])
            raw = "\n".join(p["text"] for p in parts if not p.get("thought") and p.get("text")).strip()
            parsed = parse_bet_json(raw, max_allowed=max_allowed)
            um = resp.get("usageMetadata", {})
            usage = {
                k: v for k, v in {
                    "prompt_tokens": um.get("promptTokenCount"),
                    "completion_tokens": um.get("candidatesTokenCount"),
                    "reasoning_tokens": um.get("thoughtsTokenCount"),
                    "total_tokens": um.get("totalTokenCount"),
                }.items() if v is not None
            }
            meta = {
                "resolved_model": resp.get("modelVersion", spec.model_id),
                "usage": usage,
                "seed": seed,
                "reasoning_effort": effort,
            }
            return parsed, raw, meta
        except urllib.error.HTTPError as err:
            last_err = err
            msg = err.read().decode("utf-8", "ignore")[:220]
            if err.code in (429, 500, 503, 504) and attempt < retries - 1:
                wait = 5.0 * (attempt + 1)
                print(f"    retryable HTTP {err.code}, sleeping {wait:.0f}s...", flush=True)
                time.sleep(wait)
                continue
            raise RuntimeError(f"Gemini HTTP {err.code}: {msg}") from err
        except Exception as err:
            last_err = err
            if attempt < retries - 1:
                time.sleep(3.0 * (attempt + 1))
                continue
            raise
    assert last_err is not None
    raise last_err


def call_model(
    spec: ModelSpec,
    question: dict[str, Any],
    condition: str,
    evidence_text: str,
    bankroll_remaining: float,
    effort: str | None = None,
    seed: int = 42,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    api_key = os.environ.get(spec.key_env)
    if not api_key:
        raise SystemExit(f"Missing API key env var `{spec.key_env}` for model `{spec.alias}`")

    chosen_effort = effort if effort is not None else spec.default_effort
    max_allowed = max(0.0, min(MAX_BET_PER_QUESTION, bankroll_remaining))
    user_prompt = build_user_prompt(question, condition, evidence_text, bankroll_remaining, max_bet=MAX_BET_PER_QUESTION)

    if spec.provider == "gemini":
        return _call_gemini_native(spec, api_key, user_prompt, max_allowed, chosen_effort, seed)
    return _call_openai_compat(spec, api_key, user_prompt, max_allowed, chosen_effort, seed)
