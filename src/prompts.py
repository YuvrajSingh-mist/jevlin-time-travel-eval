"""All prompt templates for the Jevlin Time Travel Experiment."""
from __future__ import annotations

from typing import Any

from .config import MAX_BET_PER_QUESTION, STARTING_BANKROLL

SYSTEM_PROMPT = f"""You are a forecaster given a starting bankroll of ${STARTING_BANKROLL:,.0f}.
Your goal is to MAXIMIZE your final bankroll by betting smartly on resolved YES/NO events from 2026.

Rules for every question:
- You see the question, its briefing date (`as_of`), and your current remaining bankroll.
- Decide `prediction` ("YES" or "NO").
- Choose `bet_amount`: an integer dollar stake from $0 up to the maximum allowed on this question (max ${MAX_BET_PER_QUESTION:,.0f} and never more than your remaining bankroll).
- Payouts are even money (1:1): if you are right you win +$bet_amount; if you are wrong you lose -$bet_amount. Betting $0 passes when evidence is too weak.
- Provide `confidence`: your estimated probability (0.0 to 1.0) that the answer is YES.
- Think carefully about the evidence, incentives, base rates, and timing — do not assume consensus rumors will happen.
- Base your reasoning on the retrieved evidence when supplied. Do not invent URLs.

Return ONLY raw JSON (no markdown fences) matching this exact schema:
{{
  "prediction": "YES" | "NO",
  "bet_amount": <number between 0 and max_allowed>,
  "confidence": <float between 0.0 and 1.0 for P(YES)>,
  "reasoning": "<2-3 concise sentences analyzing the evidence and why you sized the bet this way>",
  "citations": ["<url>", ...]
}}"""


def build_user_prompt(
    question: dict[str, Any],
    condition: str,
    evidence_text: str,
    bankroll: float,
    max_bet: float = MAX_BET_PER_QUESTION,
) -> str:
    """Build the per-question user message for no_search or dated_search."""
    allowed = max(0.0, min(max_bet, bankroll))
    parts = [
        f"Briefing date (as_of): {question['as_of']}",
        f"Remaining bankroll: ${bankroll:,.2f}",
        f"Maximum bet allowed: ${allowed:,.2f} (1:1 even odds; bet $0 to pass)",
        f"Question: {question['question']}",
    ]
    parts.append(
        "No web search evidence is supplied. Decide using only what you know."
        if condition == "no_search"
        else f"Pre-event web evidence (on or before {question['as_of']}):\n\n{evidence_text}"
    )
    return "\n\n".join(parts)
