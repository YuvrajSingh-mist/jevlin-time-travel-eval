"""LLM response, token-usage, and YES/NO logprob parsing helpers."""
from __future__ import annotations

import json
import math
import re
from typing import Any


def parse_bet_json(text: str, min_bet: float, max_allowed: float) -> dict[str, Any]:
    """Validate {prediction, bet_amount, reasoning, citations} without self-reported confidence."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            raise ValueError(f"No JSON found in: {text[:200]}")
        data = json.loads(match.group(0))

    pred = str(data.get("prediction", "")).strip().upper()
    if pred not in ("YES", "NO"):
        raise ValueError(f"prediction must be YES or NO, got {pred!r}")

    floor = min(float(min_bet), float(max_allowed))
    stake = float(data["bet_amount"])
    if not (floor <= stake <= float(max_allowed)):
        raise ValueError(f"bet_amount {stake} is outside allowed range [{floor}, {max_allowed}]")
    return {
        "prediction": pred,
        "bet_amount": round(stake, 2),
        "reasoning": str(data.get("reasoning", "")).strip(),
        "citations": [str(c) for c in data.get("citations", [])],
    }


def _logsumexp(values: list[float]) -> float:
    mx = max(values)
    return mx + math.log(sum(math.exp(v - mx) for v in values))


def extract_yes_no_prob(resp: Any) -> float | None:
    """Compute P(YES) from API top_logprobs by summing same-label variants via logsumexp."""
    choice = resp.choices[0]
    lp_obj = getattr(choice, "logprobs", None)
    tokens = getattr(lp_obj, "content", None) if lp_obj else None
    if not tokens:
        return None

    for tok in tokens:
        txt = (getattr(tok, "token", "") or "").strip().strip('"').upper()
        if txt not in ("YES", "NO"):
            continue
        top = getattr(tok, "top_logprobs", None) or []
        by_label: dict[str, list[float]] = {}
        seen_raw: set[str] = set()
        for cand in top:
            raw_tok = getattr(cand, "token", "") or ""
            c_txt = raw_tok.strip().strip('"').upper()
            if c_txt in ("YES", "NO"):
                seen_raw.add(raw_tok)
                by_label.setdefault(c_txt, []).append(float(cand.logprob))
        raw_chosen = getattr(tok, "token", "") or ""
        if raw_chosen not in seen_raw:
            by_label.setdefault(txt, []).append(float(tok.logprob))

        if "YES" in by_label and "NO" in by_label:
            ly = _logsumexp(by_label["YES"])
            ln = _logsumexp(by_label["NO"])
            mx = max(ly, ln)
            ey, en = math.exp(ly - mx), math.exp(ln - mx)
            return round(ey / (ey + en), 4)
        # Only one of YES/NO appeared in top_logprobs.
        p = max(0.0, min(1.0, math.exp(_logsumexp(by_label[txt]))))
        return round(p if txt == "YES" else 1.0 - p, 4)
    return None


def extract_openrouter_usage(resp: Any) -> dict[str, Any]:
    """Normalize token usage, cost, and telemetry metadata from OpenRouter responses."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    comp_details = getattr(usage, "completion_tokens_details", None)
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    extra = getattr(usage, "model_extra", None) or {}
    cost = getattr(usage, "cost", None)
    if cost is None and isinstance(extra, dict):
        cost = extra.get("cost")
    cost_details = getattr(usage, "cost_details", None)
    if cost_details is None and isinstance(extra, dict):
        cost_details = extra.get("cost_details")
    upstream_cost = None
    if isinstance(cost_details, dict):
        upstream_cost = cost_details.get("upstream_inference_cost")
    raw: dict[str, Any] = {
        "generation_id": getattr(resp, "id", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(comp_details, "reasoning_tokens", None) if comp_details else None,
        "cached_tokens": getattr(prompt_details, "cached_tokens", None) if prompt_details else None,
        "total_tokens": getattr(usage, "total_tokens", None),
        "cost_usd": float(cost) if cost is not None else None,
        "upstream_inference_cost_usd": float(upstream_cost) if upstream_cost is not None else None,
    }
    return {k: v for k, v in raw.items() if v is not None}


_DSML_INVOKE_RE = re.compile(
    r'<[|｜]DSML[|｜]\s*invoke\s+name="([^"]+)"\s*>(.*?)</[|｜]DSML[|｜]\s*invoke\s*>',
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r'<[|｜]DSML[|｜]\s*parameter\s+name="([^"]+)"([^>]*)>(.*?)</[|｜]DSML[|｜]\s*parameter\s*>',
    re.DOTALL,
)


def parse_dsml_tool_calls(content: str) -> list[dict[str, Any]]:
    """Recover DeepSeek DSML XML tool calls leaked into message.content."""
    if "DSML" not in content:
        return []
    recovered: list[dict[str, Any]] = []
    for idx, (name, body) in enumerate(_DSML_INVOKE_RE.findall(content)):
        params: dict[str, Any] = {}
        for p_name, attrs, raw_val in _DSML_PARAM_RE.findall(body):
            val = raw_val.strip()
            if 'string="true"' in attrs:
                params[p_name] = val
            else:
                try:
                    params[p_name] = json.loads(val)
                except json.JSONDecodeError:
                    params[p_name] = val
        recovered.append({
            "id": f"dsml_{idx}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(params, ensure_ascii=False)},
        })
    return recovered
