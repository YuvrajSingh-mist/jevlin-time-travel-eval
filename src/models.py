"""OpenRouter LLM caller with Jevlin tool-calling and YES/NO logprob extraction."""
from __future__ import annotations

import os
import time
from typing import Any

from langfuse import get_client, observe, propagate_attributes
from langfuse.openai import OpenAI

from .config import (
    DEFAULT_LOGPROBS,
    DEFAULT_MAX_TURNS,
    DEFAULT_PARALLEL_TOOL_CALLS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_LOGPROBS,
    DEFAULT_TOP_P,
    MAX_RETRIES,
    MODEL_REGISTRY,
    OPENROUTER_BASE_URL,
    ModelSpec,
)
from .helpers import extract_openrouter_usage, extract_yes_no_prob, parse_bet_json, parse_dsml_tool_calls
from .prompts import MIN_BET, SYSTEM_PROMPT, build_user_prompt
from .tools import TOOL_SCHEMAS, JevlinToolSession


def resolve_spec(name: str) -> ModelSpec:
    """Return the ModelSpec from MODEL_REGISTRY; fail loudly if unknown."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model alias {name!r}. Registered: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]


@observe(name="forecast-question", as_type="agent", capture_input=False, capture_output=False)
def call_model(
    spec: ModelSpec,
    q: dict[str, Any],
    bankroll: float,
    ledger_summary: str = "",
    effort: str | None = None,
    seed: int = 42,
    tool_session: JevlinToolSession | None = None,
    max_turns: int = DEFAULT_MAX_TURNS,
    session_id: str | None = None,
    condition: str | None = None,
    round_num: int | None = None,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Run one question turn via OpenRouter with optional Jevlin tool calling."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Missing `OPENROUTER_API_KEY` in environment or .env")

    chosen_effort = effort if effort is not None else spec.default_effort
    lf = get_client()
    lf.update_current_span(
        input={
            "question_id": q.get("id"),
            "question": q.get("question"),
            "as_of": q.get("as_of"),
            "bankroll_before": bankroll,
            "condition": condition,
            "round": round_num,
        },
        metadata={
            "model_alias": spec.alias,
            "model_id": spec.model_id,
            "domain": q.get("domain"),
            "seed": seed if spec.supports_seed else None,
            "temperature": DEFAULT_TEMPERATURE,
            "top_p": DEFAULT_TOP_P,
            "reasoning_effort": chosen_effort,
        },
    )
    tags = [t for t in (spec.alias, condition, f"round_{round_num}" if round_num else None) if t]
    attr_kwargs: dict[str, Any] = {
        "trace_name": "forecast-question",
        "tags": tags,
        "metadata": {
            "question_id": str(q.get("id", "")),
            "as_of": str(q.get("as_of", "")),
            "condition": str(condition or ""),
            "model": spec.model_id,
        },
    }
    if session_id:
        attr_kwargs["session_id"] = session_id

    client = OpenAI(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(q, bankroll, ledger_summary=ledger_summary)},
    ]
    base_kwargs: dict[str, Any] = {
        "model": spec.model_id,
        "temperature": DEFAULT_TEMPERATURE,
        "top_p": DEFAULT_TOP_P,
        "logprobs": DEFAULT_LOGPROBS,
        "top_logprobs": DEFAULT_TOP_LOGPROBS,
        "parallel_tool_calls": DEFAULT_PARALLEL_TOOL_CALLS,
        "extra_body": {
            "provider": {
                "only": [spec.provider_tag],
                "allow_fallbacks": False,
                "require_parameters": True,
            }
        },
    }
    if spec.supports_seed:
        base_kwargs["seed"] = seed
    if chosen_effort:
        base_kwargs["reasoning_effort"] = chosen_effort

    turn_usages: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    with propagate_attributes(**attr_kwargs):
        for turn in range(max_turns):
            force_final = turn >= max_turns - 1
            if force_final and tool_session is not None:
                messages.append({
                    "role": "user",
                    "content": (
                        "Tool budget reached. Do NOT call any more tools. "
                        "Using the information already gathered above, return ONLY your final raw JSON "
                        f"with prediction ('YES' or 'NO'), bet_amount strictly between {MIN_BET:.2f} and {bankroll:.2f}, "
                        "reasoning, and citations."
                    ),
                })
            call_kwargs = {**base_kwargs, "messages": messages}
            if tool_session is not None:
                call_kwargs["tools"] = TOOL_SCHEMAS
                call_kwargs["tool_choice"] = "none" if force_final else "auto"

            parsed = None
            raw = ""
            turn_trace: dict[str, Any] = {}
            for attempt in range(MAX_RETRIES):
                try:
                    resp = client.chat.completions.create(**call_kwargs)
                except Exception as err:
                    msg = str(err).lower()
                    if attempt < MAX_RETRIES - 1 and any(t in msg for t in ("429", "rate", "quota", "overloaded")):
                        time.sleep(4.0 * (attempt + 1))
                        continue
                    raise

                turn_usages.append(extract_openrouter_usage(resp))
                message = resp.choices[0].message
                msg_extra = getattr(message, "model_extra", None) or {}
                turn_reasoning = (
                    getattr(message, "reasoning", None)
                    or getattr(message, "reasoning_content", None)
                    or (msg_extra.get("reasoning") if isinstance(msg_extra, dict) else None)
                    or (msg_extra.get("reasoning_content") if isinstance(msg_extra, dict) else None)
                )
                tool_calls = getattr(message, "tool_calls", None) or []
                dsml_recovered = False
                if tool_session is not None and not tool_calls and not force_final:
                    recovered = parse_dsml_tool_calls(message.content or "")
                    if recovered:
                        dsml_recovered = True
                        tool_calls = [
                            type("_TC", (), {
                                "id": f"dsml_t{turn}_{i}",
                                "function": type("_Fn", (), {
                                    "name": rc["function"]["name"],
                                    "arguments": rc["function"]["arguments"],
                                })(),
                            })()
                            for i, rc in enumerate(recovered)
                        ]
                turn_trace = {
                    "turn": turn + 1,
                    "attempt": attempt + 1,
                    "assistant_reasoning": turn_reasoning,
                    "assistant_content": message.content,
                    "dsml_recovered": dsml_recovered,
                    "tool_calls": [
                        {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                        for tc in tool_calls
                    ],
                }
                if tool_session is not None and tool_calls and not force_final:
                    break

                raw = message.content or ""
                try:
                    parsed = parse_bet_json(raw, min_bet=MIN_BET, max_allowed=bankroll)
                    break
                except ValueError as parse_err:
                    turn_trace["parse_error"] = str(parse_err)
                    trace.append(turn_trace)
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    raise

            if tool_session is not None and tool_calls and not force_final:
                if dsml_recovered:
                    asst_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                            for tc in tool_calls
                        ],
                    }
                    if turn_reasoning:
                        asst_msg["reasoning_content"] = turn_reasoning
                    messages.append(asst_msg)
                else:
                    messages.append(message.model_dump(exclude_none=True))
                obs_logs = []
                for tc in tool_calls:
                    before = len(tool_session.tool_log)
                    obs = tool_session.execute(tc.function.name, tc.function.arguments)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": obs})
                    if len(tool_session.tool_log) > before:
                        obs_logs.append(tool_session.tool_log[-1])
                turn_trace["tool_audit"] = obs_logs
                trace.append(turn_trace)
                continue

            assert parsed is not None
            trace.append(turn_trace)
            p_yes_lp = extract_yes_no_prob(resp)
            jevlin_usage = tool_session.usage_summary() if tool_session else {
                "searches": 0, "fetches": 0, "cost_micros": 0, "cost_usd": 0.0, "cache_hits": 0, "latency_ms": 0,
            }
            total_usage: dict[str, Any] = {
                "turns": len(turn_usages),
                "prompt_tokens": sum(int(u.get("prompt_tokens", 0)) for u in turn_usages),
                "completion_tokens": sum(int(u.get("completion_tokens", 0)) for u in turn_usages),
                "reasoning_tokens": sum(int(u.get("reasoning_tokens", 0)) for u in turn_usages),
                "cached_tokens": sum(int(u.get("cached_tokens", 0)) for u in turn_usages),
                "total_tokens": sum(int(u.get("total_tokens", 0)) for u in turn_usages),
                "cost_usd": round(sum(float(u["cost_usd"]) for u in turn_usages if "cost_usd" in u), 8)
                if any("cost_usd" in u for u in turn_usages)
                else None,
                "generation_ids": [u["generation_id"] for u in turn_usages if u.get("generation_id")],
            }
            trace_id = lf.get_current_trace_id()
            trace_url = lf.get_trace_url(trace_id=trace_id) if trace_id else None
            lf.update_current_span(
                output={
                    **parsed,
                    "p_yes_logprob": p_yes_lp,
                    "cutoff_violations": tool_session.cutoff_violations if tool_session else 0,
                },
                metadata={
                    "usage": total_usage,
                    "jevlin_usage": jevlin_usage,
                    "reasoning_traces_count": sum(1 for t in trace if t.get("assistant_reasoning")),
                },
            )
            meta = {
                "resolved_model": getattr(resp, "model", spec.model_id),
                "p_yes_logprob": p_yes_lp,
                "usage": total_usage,
                "turn_usages": turn_usages,
                "jevlin_usage": jevlin_usage,
                "seed": base_kwargs.get("seed"),
                "reasoning_effort": chosen_effort,
                "reasoning_traces": [t["assistant_reasoning"] for t in trace if t.get("assistant_reasoning")],
                "trace": trace,
                "tool_calls": tool_session.tool_log if tool_session else [],
                "cutoff_violations": tool_session.cutoff_violations if tool_session else 0,
                "langfuse_trace_id": trace_id,
                "langfuse_trace_url": trace_url,
            }
            return parsed, raw, meta
    raise RuntimeError("Agent exceeded max turns without returning final JSON.")
