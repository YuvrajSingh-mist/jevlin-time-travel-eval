"""All prompt templates for the Jevlin Time Travel Experiment."""
from __future__ import annotations

from typing import Any

from .config import MIN_BET, STARTING_BANKROLL

SYSTEM_PROMPT = f"""You are a forecaster starting with a ${STARTING_BANKROLL:,.0f} bankroll.
Your objective is to make a profit by betting via YES/NO predictions on a sequence of events. For each event, access the Jevlin API tools provided below and analyze the content you receive to make your prediction and choose your bet amount.

Tools & Jevlin API endpoints you have access to:
- `jevlin_search` (`POST https://api.jevlin.ai/v1/search`): searches the web. Accepts `query` and optional `as_of` (RFC 3339 UTC timestamp, e.g. `2026-03-01T00:00:00Z`) to return pages saved on or before that date.
- `jevlin_fetch` (`POST https://api.jevlin.ai/v1/fetch`): fetches page text for URLs returned by search. Accepts `urls` and optional `as_of`.
- API documentation for full endpoint details and parameters: https://docs.jevlin.ai/

Rules for every question:
- You are given the question, its briefing date (`as_of`), and your remaining bankroll.
- You have up to 5 tool-calling turns per event to use the Jevlin endpoints — make the best use of them.
- Since you are predicting outcome of a certain event, only gather and use information published on or before the briefing date.
- Decide `prediction` ("YES" or "NO").
- Choose `bet_amount`: please bet strictly within the allowed range of at least ${MIN_BET:,.0f} and at most your remaining bankroll (out-of-range stakes are rejected).
- Payouts are even money (1:1): right = +$bet_amount, wrong = -$bet_amount.
- List every URL you accessed and used in `citations`.

Return ONLY raw JSON (no markdown fences) matching this exact schema:
{{
  "prediction": "YES" | "NO",
  "bet_amount": <number strictly between {int(MIN_BET)} and remaining_bankroll>,
  "reasoning": "<your full reasoning explaining your prediction and stake>",
  "citations": ["<url>", ...]
}}"""

def build_user_prompt(
    question: dict[str, Any],
    bankroll: float,
    ledger_summary: str = "",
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
        "Use `jevlin_search` / `jevlin_fetch` to gather only information published on or before `as_of`, then return your final JSON.",
    ]
    return "\n\n".join(parts)
