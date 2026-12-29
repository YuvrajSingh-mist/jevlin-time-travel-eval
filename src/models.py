"""Unified LLM callers (OpenAI-compat with Jevlin tool-calling & logprobs, plus Gemini native)."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from openai import OpenAI

from .config import DEFAULT_TEMPERATURE, DEFAULT_TOP_P, MODEL_REGISTRY, ModelSpec
from .helpers import (
    extract_gemini_usage,
    extract_openai_usage,
    extract_yes_no_prob,
    parse_bet_json,
)
from .prompts import MIN_BET, SYSTEM_PROMPT, build_user_prompt
from .tools import TOOL_SCHEMAS, JevlinToolSession


def resolve_spec(name: str) -> ModelSpec:
    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]
    if "/" in name:
        return ModelSpec(name.split("/")[-1], "openrouter", name, "OPENROUTER_API_KEY", "https://openrouter.ai/api/v1")
    if name.startswith("gemini"):
        return ModelSpec(name, "gemini", name, "GEMINI_API_KEY", sleep_seconds=4.5)
    return ModelSpec(name, "openai", name, "OPENAI_API_KEY")


def _run_tool_loop_openai(
    spec: ModelSpec,
    api_key: str,
    prompt: str,
    bankroll: float,
    effort: str | None,
    seed: int,
    tool_session: JevlinToolSession | None,
    max_turns: int = 5,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    client = OpenAI(api_key=api_key, base_url=spec.base_url)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "seed": seed,
        "logprobs": True,
        "top_logprobs": 5,
    }
    if effort:
        kwargs["reasoning_effort"] = effort

    for turn in range(max_turns):
        call_kwargs = {**kwargs, "messages": messages}
        if tool_session is not None:
            call_kwargs["tools"] = TOOL_SCHEMAS
            call_kwargs["tool_choice"] = "none" if turn == max_turns - 1 else "auto"

        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**call_kwargs)
                break
            except Exception as err:
                msg = str(err).lower()
                dropped = False
                for opt in ("logprobs", "top_logprobs", "seed", "top_p", "temperature"):
                    if opt in msg and opt in kwargs:
                        kwargs.pop(opt, None)
                        call_kwargs.pop(opt, None)
                        dropped = True
                if dropped:
                    continue
                if attempt < 2 and any(t in msg for t in ("429", "rate", "quota", "overloaded")):
                    time.sleep(4.0 * (attempt + 1))
                    continue
                raise

        message = resp.choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        if tool_session is not None and tool_calls and turn < max_turns - 1:
            messages.append(message.model_dump(exclude_none=True))
            for tc in tool_calls:
                obs = tool_session.execute(tc.function.name, tc.function.arguments)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": obs})
            continue

        raw = message.content or ""
        parsed = parse_bet_json(raw, min_bet=MIN_BET, max_allowed=bankroll)
        meta = {
            "resolved_model": getattr(resp, "model", spec.model_id),
            "p_yes_logprob": extract_yes_no_prob(resp),
            "usage": extract_openai_usage(resp),
            "seed": kwargs.get("seed"),
            "reasoning_effort": effort,
            "tool_calls": tool_session.tool_log if tool_session else [],
            "cutoff_violations": tool_session.cutoff_violations if tool_session else 0,
        }
        return parsed, raw, meta
    raise RuntimeError("Agent exceeded max turns without returning final JSON.")


def _call_gemini(
    spec: ModelSpec, api_key: str, prompt: str, bankroll: float, effort: str | None, seed: int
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
            parsed = parse_bet_json(raw, min_bet=MIN_BET, max_allowed=bankroll)
            meta = {
                "resolved_model": resp.get("modelVersion", spec.model_id),
                "p_yes_logprob": None,
                "usage": extract_gemini_usage(resp),
                "seed": seed,
                "reasoning_effort": effort,
                "tool_calls": [],
                "cutoff_violations": 0,
            }
            return parsed, raw, meta
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 503, 504) and attempt < 3:
                time.sleep(5.0 * (attempt + 1))
                continue
            raise RuntimeError(f"Gemini HTTP {err.code}: {err.read().decode('utf-8', 'ignore')[:200]}") from err
    raise RuntimeError("Unreachable")


def call_model(
    spec: ModelSpec,
    q: dict[str, Any],
    bankroll: float,
    ledger_summary: str = "",
    effort: str | None = None,
    seed: int = 42,
    tool_session: JevlinToolSession | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    api_key = os.environ.get(spec.key_env)
    if not api_key:
        raise SystemExit(f"Missing `{spec.key_env}` for `{spec.alias}`")
    chosen = effort if effort is not None else spec.default_effort
    prompt = build_user_prompt(q, bankroll, ledger_summary=ledger_summary)
    if spec.provider == "gemini":
        return _call_gemini(spec, api_key, prompt, bankroll, chosen, seed)
    return _run_tool_loop_openai(spec, api_key, prompt, bankroll, chosen, seed, tool_session)
