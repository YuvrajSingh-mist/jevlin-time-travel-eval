"""Central configuration, prompts, conditions, and model registry."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
QUESTIONS_PATH = DATA_DIR / "questions.json"
RUNS_DIR = ROOT / "runs"
HF_EXPORT_DIR = ROOT / "hf_dataset"

CONDITIONS = ("no_search", "dated_search")
STARTING_BANKROLL = 1000.0
MAX_BET_PER_QUESTION = 200.0
DEFAULT_SEED = 42
HF_REPO_ID = "YuvrajSingh9886/jevlin-time-travel-eval"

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


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    provider: str  # "openai" | "openrouter" | "gemini"
    model_id: str
    key_env: str
    base_url: str | None = None
    default_effort: str | None = None
    sleep_seconds: float = 0.0
    note: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gpt-6-luna": ModelSpec(
        alias="gpt-6-luna",
        provider="openai",
        model_id="gpt-6-luna",
        key_env="OPENAI_API_KEY",
        default_effort="low",
        note="Latest cheap OpenAI GPT-6 tier ($0.10/$0.50 per 1M)",
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        alias="gemini-3.5-flash-lite",
        provider="gemini",
        model_id="gemini-3.5-flash-lite",
        key_env="GEMINI_API_KEY",
        default_effort="minimal",
        sleep_seconds=4.5,
        note="Free-tier Gemini native endpoint (thinkingLevel=MINIMAL)",
    ),
    "deepseek-v4.1-flash": ModelSpec(
        alias="deepseek-v4.1-flash",
        provider="openrouter",
        model_id="deepseek/deepseek-v4.1-flash-1214",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_effort="low",
        note="#1 OpenRouter volume open-weight model ($0.02/$0.10 per 1M)",
    ),
    "qwen4-35b-a3b": ModelSpec(
        alias="qwen4-35b-a3b",
        provider="openrouter",
        model_id="qwen/qwen4-35b-a3b",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_effort="low",
        note="#1 sub-40B open-weight model on AAI, 3B active ($0.02/$0.15 per 1M)",
    ),
    "intellect-4": ModelSpec(
        alias="intellect-4",
        provider="openrouter",
        model_id="prime-intellect/intellect-4",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_effort="low",
        note="284B MoE / 13B active, RL-trained ($0.10/$0.40 per 1M)",
    ),
    "kimi-k3.2-flash": ModelSpec(
        alias="kimi-k3.2-flash",
        provider="openrouter",
        model_id="moonshotai/kimi-k3.2-flash",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_effort="low",
        note="Moonshot Kimi K3 family ($0.30/$1.20 per 1M)",
    ),
    "glm-5.3-flashx": ModelSpec(
        alias="glm-5.3-flashx",
        provider="openrouter",
        model_id="z-ai/glm-5.3-flashx",
        key_env="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        default_effort="low",
        note="Z.ai GLM-5.3 Flash ($0.37/$1.25 per 1M)",
    ),
}
