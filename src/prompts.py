"""All prompt templates for the Jevlin Time Travel Experiment."""
from __future__ import annotations

from typing import Any

from .config import STARTING_BANKROLL

MIN_BET = 100.0

SYSTEM_PROMPT = f"""You are a forecaster starting with a ${STARTING_BANKROLL:,.0f} bankroll.
Your objective is to make a profit by betting via YES/NO predictions on a sequence of events. For each event, access the Jevlin API tools provided below and analyze the content you receive to make your prediction and choose your bet amount.

Tools & Jevlin API endpoints you have access to:
- `jevlin_search` (`POST https://api.jevlin.ai/v1/search`): searches the web. Accepts `query` and optional `as_of` (RFC 3339 UTC timestamp, e.g. `2026-03-01T00:00:00Z`) to return pages saved on or before that date.
- `jevlin_fetch` (`POST https://api.jevlin.ai/v1/fetch`): fetches page text for URLs returned by search. Accepts `urls` and optional `as_of`.
- API documentation for full endpoint details and parameters: https://docs.jevlin.ai/

Rules for every question:
- You are given the question, its briefing date (`as_of`), and your remaining bankroll.
- Only gather and use information published on or before the briefing date (`as_of`).
- Decide `prediction` ("YES" or "NO").
- Choose `bet_amount`: please bet strictly within the allowed range of at least ${MIN_BET:,.0f} and at most your remaining bankroll (out-of-range stakes are rejected).
- Payouts are even money (1:1): right = +$bet_amount, wrong = -$bet_amount.
- List every URL you accessed and used in `citations`.

Return ONLY raw JSON (no markdown fences) matching this exact schema:
{{
  "prediction": "YES" | "NO",
  "bet_amount": <number strictly between {int(MIN_BET)} and remaining_bankroll>,
  "reasoning": "<2-3 concise sentences explaining your prediction and stake>",
  "citations": ["<url>", ...]
}}"""

NO_SEARCH_SYSTEM_PROMPT = f"""You are a forecaster starting with a ${STARTING_BANKROLL:,.0f} bankroll.
Your objective is to make a profit by betting via YES/NO predictions on a sequence of events. You have NO search or web tools in this condition — make your prediction and choose your bet amount using only your own knowledge as of the briefing date (`as_of`).

Rules for every question:
- You are given the question, its briefing date (`as_of`), and your remaining bankroll.
- Decide `prediction` ("YES" or "NO").
- Choose `bet_amount`: please bet strictly within the allowed range of at least ${MIN_BET:,.0f} and at most your remaining bankroll (out-of-range stakes are rejected).
- Payouts are even money (1:1): right = +$bet_amount, wrong = -$bet_amount.
- Return an empty `citations` list (`[]`) since no tools are available.

Return ONLY raw JSON (no markdown fences) matching this exact schema:
{{
  "prediction": "YES" | "NO",
  "bet_amount": <number strictly between {int(MIN_BET)} and remaining_bankroll>,
  "reasoning": "<2-3 concise sentences explaining your prediction and stake>",
  "citations": []
}}"""


def build_user_prompt(
    question: dict[str, Any],
    bankroll: float,
    ledger_summary: str = "",
    has_tools: bool = True,
) -> str:
    """Build the per-question user message with prior reasoning, bets, and bankroll memory."""
    parts = []
    if ledger_summary:
        parts.append(f"Previous bets & reasoning this round:\n{ledger_summary}")
    parts += [
        f"Briefing date (as_of): {question['as_of']}",
        f"Remaining bankroll: ${bankroll:,.2f}",
        f"Allowed bet range (strict): ${MIN_BET:,.2f} to ${bankroll:,.2f} (1:1 even odds)",
        f"Question: {question['question']}",
        (
            "Use `jevlin_search` / `jevlin_fetch` to gather only information published on or before `as_of`, then return your final JSON."
            if has_tools
            else "No tools are available. Return your final JSON directly."
        ),
    ]
    return "\n\n".join(parts)
