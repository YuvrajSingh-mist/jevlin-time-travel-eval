"""Unified LLM callers (OpenAI, OpenRouter, Gemini native)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from openai import OpenAI

from .config import DEFAULT_TEMPERATURE, DEFAULT_TOP_P, MAX_BET_PER_QUESTION, MODEL_REGISTRY, ModelSpec
from .helpers import extract_gemini_usage, extract_openai_usage, parse_bet_json
from .prompts import SYSTEM_PROMPT, build_user_prompt


def resolve_spec(name: str) -> ModelSpec:
    """Resolve a model alias from MODEL_REGISTRY or infer provider from its ID."""
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    if "/" in name:
        return ModelSpec(name.split("/")[-1], "openrouter", name, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")
    if name.startswith("gemini"):
        return ModelSpec(name, "gemini", name, "GEMINI_API_KEY", sleep_seconds=4.5)
    return ModelSpec(name, "openai", name, "OPENAI_API_KEY")


def _call_openai_compat(
    spec: ModelSpec, api_key: str, prompt: str, max_allowed: float, effort: str | None, seed: int
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    client = OpenAI(api_key=api_key, base_url=spec.base_url)
    kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "seed": seed,
    }
    if effort:
        kwargs["reasoning_effort"] = effort

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(**kwargs)
            raw = resp.choices[0].message.content or ""
            meta = {
                "resolved_model": getattr(resp, "model", spec.model_id),
                "usage": extract_openai_usage(resp),
                "seed": kwargs.get("seed"),
                "reasoning_effort": effort,
            }
            return parse_bet_json(raw, max_allowed), raw, meta
        except Exception as err:
            msg = str(err).lower()
            if "seed" in msg and "seed" in kwargs:
                kwargs.pop("seed")
                continue
            if "top_p" in msg and "top_p" in kwargs:
                kwargs.pop("top_p")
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
    cfg: dict[str, Any] = {"seed": seed, "temperature": DEFAULT_TEMPERATURE, "topP": DEFAULT_TOP_P}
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
            meta = {
                "resolved_model": resp.get("modelVersion", spec.model_id),
                "usage": extract_gemini_usage(resp),
                "seed": seed,
                "reasoning_effort": effort,
            }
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
    """Call the resolved provider and return (parsed_bet, raw_text, call_metadata)."""
    api_key = os.environ.get(spec.key_env)
    if not api_key:
        raise SystemExit(f"Missing `{spec.key_env}` for `{spec.alias}`")
    chosen = effort if effort is not None else spec.default_effort
    max_allowed = max(0.0, min(MAX_BET_PER_QUESTION, bankroll))
    prompt = build_user_prompt(q, cond, evidence, bankroll)
    if spec.provider == "gemini":
        return _call_gemini(spec, api_key, prompt, max_allowed, chosen, seed)
    return _call_openai_compat(spec, api_key, prompt, max_allowed, chosen, seed)
