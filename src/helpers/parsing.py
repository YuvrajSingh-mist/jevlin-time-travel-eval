"""LLM response and token-usage parsing helpers."""
from __future__ import annotations

import json
import re
from typing import Any


def parse_bet_json(text: str, max_allowed: float) -> dict[str, Any]:
    """Extract and validate a model's {prediction, bet_amount, confidence, reasoning, citations} JSON."""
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
