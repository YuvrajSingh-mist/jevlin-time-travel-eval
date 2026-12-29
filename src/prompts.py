"""All prompt templates for the Jevlin Time Travel Experiment."""
from __future__ import annotations

from typing import Any

from .config import STARTING_BANKROLL

MIN_BET = 100.0

SYSTEM_PROMPT = f"""You are a forecaster starting with a ${STARTING_BANKROLL:,.0f} bankroll.
Your objective is to make a profit across a sequence of YES/NO events from 2026.

Rules for every question:
- You are given the question, its briefing date (`as_of`), your remaining bankroll, and the Jevlin search/fetch tools.
- Only gather and use information published on or before the briefing date (`as_of`). Pass `as_of` on every tool call.
- Decide `prediction` ("YES" or "NO").
- Choose `bet_amount`: a dollar stake of at least ${MIN_BET:,.0f} and at most your remaining bankroll.
- Payouts are even money (1:1): right = +$bet_amount, wrong = -$bet_amount.
- List every URL you accessed and used in `citations`.

Return ONLY raw JSON (no markdown fences) matching this exact schema:
{{
  "prediction": "YES" | "NO",
  "bet_amount": <number between {int(MIN_BET)} and remaining_bankroll>,
  "reasoning": "<2-3 concise sentences explaining your prediction and stake>",
  "citations": ["<url>", ...]
}}"""


def build_user_prompt(
    question: dict[str, Any],
    bankroll: float,
    ledger_summary: str = "",
) -> str:
    """Build the per-question user message with rolling bankroll memory."""
    parts = []
    if ledger_summary:
        parts.append(f"Previous bets this round:\n{ledger_summary}")
    parts += [
        f"Briefing date (as_of): {question['as_of']}",
        f"Remaining bankroll: ${bankroll:,.2f}",
        f"Allowed bet range: ${min(MIN_BET, bankroll):,.2f} to ${bankroll:,.2f} (1:1 even odds)",
        f"Question: {question['question']}",
        "Use your tools to gather only information published on or before `as_of`, then return your final JSON.",
    ]
    return "\n\n".join(parts)
