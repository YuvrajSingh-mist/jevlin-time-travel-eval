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


def extract_yes_no_prob(resp: Any) -> float | None:
    """Compute P(YES) directly from API top_logprobs at the YES/NO prediction token."""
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
        best: dict[str, float] = {}
        for cand in top:
            c_txt = (getattr(cand, "token", "") or "").strip().strip('"').upper()
            if c_txt in ("YES", "NO"):
                lp = float(cand.logprob)
                if c_txt not in best or lp > best[c_txt]:
                    best[c_txt] = lp
        if txt not in best:
            best[txt] = float(tok.logprob)
        if "YES" in best and "NO" in best:
            mx = max(best["YES"], best["NO"])
            ey, en = math.exp(best["YES"] - mx), math.exp(best["NO"] - mx)
            return round(ey / (ey + en), 4)
        # Only one of YES/NO appeared in top_logprobs.
        p = math.exp(best[txt])
        p = max(0.0, min(1.0, p))
        return round(p if txt == "YES" else 1.0 - p, 4)
    return None


def extract_openai_usage(resp: Any) -> dict[str, int]:
    """Normalize token usage metadata from OpenAI-compatible responses."""
    usage = getattr(resp, "usage", None)
    if usage is None:
        return {}
    details = getattr(usage, "completion_tokens_details", None)
    raw = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    return {k: v for k, v in raw.items() if v is not None}


def extract_gemini_usage(resp: dict[str, Any]) -> dict[str, int]:
    """Normalize token usage metadata from Gemini native generateContent responses."""
    um = resp.get("usageMetadata", {})
    raw = {
        "prompt_tokens": um.get("promptTokenCount"),
        "completion_tokens": um.get("candidatesTokenCount"),
        "reasoning_tokens": um.get("thoughtsTokenCount"),
        "total_tokens": um.get("totalTokenCount"),
    }
    return {k: v for k, v in raw.items() if v is not None}
