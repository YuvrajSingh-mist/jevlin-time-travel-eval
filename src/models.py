"""Unified LLM callers (OpenAI, OpenRouter, Gemini native) and bet JSON parser."""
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


def resolve_spec(name: str) -> ModelSpec:
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    if "/" in name:
        return ModelSpec(name.split("/")[-1], "openrouter", name, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")
    if name.startswith("gemini"):
        return ModelSpec(name, "gemini", name, "GEMINI_API_KEY", sleep_seconds=4.5)
    return ModelSpec(name, "openai", name, "OPENAI_API_KEY")


def _user_prompt(q: dict[str, Any], cond: str, evidence: str, bankroll: float) -> str:
    allowed = max(0.0, min(MAX_BET_PER_QUESTION, bankroll))
    parts = [
        f"Briefing date (as_of): {q['as_of']}",
        f"Remaining bankroll: ${bankroll:,.2f}",
        f"Maximum bet allowed: ${allowed:,.2f} (1:1 even odds; bet $0 to pass)",
        f"Question: {q['question']}",
    ]
    parts.append(
        "No web search evidence is supplied. Decide using only what you know."
        if cond == "no_search"
        else f"Pre-event web evidence (on or before {q['as_of']}):\n\n{evidence}"
    )
    return "\n\n".join(parts)


def parse_bet_json(text: str, max_allowed: float) -> dict[str, Any]:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if not m:
            raise ValueError(f"No JSON found in: {text[:200]}")
        data = json.loads(m.group(0))

    pred = str(data.get("prediction", "")).strip().upper()
    if pred not in ("YES", "NO"):
        raise ValueError(f"prediction must be YES or NO, got {pred!r}")
    conf = float(data["confidence"])
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"confidence out of [0, 1]: {conf}")

    stake = max(0.0, min(float(max_allowed), float(data.get("bet_amount", 0.0))))
    return {
        "prediction": pred,
        "bet_amount": round(stake, 2),
        "confidence": round(conf, 4),
        "reasoning": str(data.get("reasoning", "")).strip(),
        "citations": [str(c) for c in data.get("citations", [])],
    }


def _call_openai_compat(
    spec: ModelSpec, api_key: str, prompt: str, max_allowed: float, effort: str | None, seed: int
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    client = OpenAI(api_key=api_key, base_url=spec.base_url)
    kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "seed": seed,
    }
    if not effort or effort in ("none", "minimal"):
        kwargs["temperature"] = 0
    if effort:
        kwargs["reasoning_effort"] = effort

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            u_dict = {}
            if usage:
                details = getattr(usage, "completion_tokens_details", None)
                u_dict = {
                    k: v for k, v in {
                        "prompt_tokens": getattr(usage, "prompt_tokens", None),
                        "completion_tokens": getattr(usage, "completion_tokens", None),
                        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                        "total_tokens": getattr(usage, "total_tokens", None),
                    }.items() if v is not None
                }
            meta = {"resolved_model": getattr(resp, "model", spec.model_id), "usage": u_dict, "seed": kwargs.get("seed"), "reasoning_effort": effort}
            return parse_bet_json(raw, max_allowed), raw, meta
        except Exception as err:
            msg = str(err).lower()
            if "seed" in msg and "seed" in kwargs:
                kwargs.pop("seed")
                continue
            if "temperature" in msg and "temperature" in kwargs:
                kwargs.pop("temperature")
                continue
            if attempt < 2 and any(t in msg for t in ("429", "rate", "quota", "overloaded", "json", "parse")):
                time.sleep(4.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError("Unreachable")


def _call_gemini(
    spec: ModelSpec, api_key: str, prompt: str, max_allowed: float, effort: str | None, seed: int
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    cfg: dict[str, Any] = {"seed": seed}
    if effort:
        cfg["thinkingConfig"] = {"thinkingLevel": effort.upper()}
    body = {
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": cfg,
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{spec.model_id}:generateContent?key={api_key}"

    for attempt in range(4):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            resp = json.loads(urllib.request.urlopen(req, timeout=60).read())
            parts = resp["candidates"][0].get("content", {}).get("parts", [])
            raw = "\n".join(p["text"] for p in parts if not p.get("thought") and p.get("text")).strip()
            um = resp.get("usageMetadata", {})
            u_dict = {
                k: v for k, v in {
                    "prompt_tokens": um.get("promptTokenCount"),
                    "completion_tokens": um.get("candidatesTokenCount"),
                    "reasoning_tokens": um.get("thoughtsTokenCount"),
                    "total_tokens": um.get("totalTokenCount"),
                }.items() if v is not None
            }
            meta = {"resolved_model": resp.get("modelVersion", spec.model_id), "usage": u_dict, "seed": seed, "reasoning_effort": effort}
            return parse_bet_json(raw, max_allowed), raw, meta
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 503, 504) and attempt < 3:
                time.sleep(5.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {err.code}: {err.read().decode('utf-8', 'ignore')[:200]}") from err
    raise RuntimeError("Unreachable")


def call_model(
    spec: ModelSpec, q: dict[str, Any], cond: str, evidence: str, bankroll: float,
    effort: str | None = None, seed: int = 42,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    api_key = os.environ.get(spec.key_env)
    if not api_key:
        raise SystemExit(f"Missing `{spec.key_env}` for `{spec.alias}`")
    chosen = effort if effort is not None else spec.default_effort
    max_allowed = max(0.0, min(MAX_BET_PER_QUESTION, bankroll))
    prompt = _user_prompt(q, cond, evidence, bankroll)
    if spec.provider == "gemini":
        return _call_gemini(spec, api_key, prompt, max_allowed, chosen, seed)
    return _call_openai_compat(spec, api_key, prompt, max_allowed, chosen, seed)
