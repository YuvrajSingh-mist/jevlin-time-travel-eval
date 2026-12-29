"""Central configuration, paths, sampling defaults, and OpenRouter model registry."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
QUESTIONS_PATH = DATA_DIR / "questions.json"
RUNS_DIR = ROOT / "runs"
HF_EXPORT_DIR = ROOT / "hf_dataset"

CONDITIONS = ("dated_search",)
STARTING_BANKROLL = 1000.0
DEFAULT_SEED = 42
DEFAULT_ROUNDS = 3
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
HF_REPO_ID = "YuvrajSingh9886/jevlin-time-travel-eval"


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    provider_tag: str
    default_effort: str = "low"
    supports_seed: bool = True
    note: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "deepseek-v4.1-flash": ModelSpec(
        alias="deepseek-v4.1-flash",
        model_id="deepseek/deepseek-v4.1-flash-1214",
        provider_tag="morph/fp8",
        supports_seed=True,
        note="Pinned morph/fp8: tools=Yes, logprobs=Yes, seed=Yes ($0.04/$0.27 per 1M)",
    ),
    "qwen4-35b-a3b": ModelSpec(
        alias="qwen4-35b-a3b",
        model_id="qwen/qwen4-35b-a3b",
        provider_tag="primeintellect/fp8",
        supports_seed=True,
        note="Pinned primeintellect/fp8: tools=Yes, logprobs=Yes, top_logprobs=20, seed=Yes ($0.06/$0.36 per 1M)",
    ),
    "intellect-4": ModelSpec(
        alias="intellect-4",
        model_id="prime-intellect/intellect-4",
        provider_tag="primeintellect/mxfp8",
        supports_seed=False,
        note="Pinned primeintellect/mxfp8: tools=Yes, logprobs=Yes, seed=No ($0.10/$0.40 per 1M)",
    ),
    "kimi-k3.2-flash": ModelSpec(
        alias="kimi-k3.2-flash",
        model_id="moonshotai/kimi-k3.2-flash",
        provider_tag="moonshotai",
        supports_seed=False,
        note="Pinned moonshotai: tools=Yes, logprobs=Yes, seed=No ($0.30/$1.20 per 1M)",
    ),
    "glm-5.4": ModelSpec(
        alias="glm-5.4",
        model_id="z-ai/glm-5.4",
        provider_tag="primeintellect",
        supports_seed=True,
        note="Pinned primeintellect: tools=Yes, logprobs=Yes, seed=Yes ($1.20/$4.00 per 1M)",
    ),
    "muse-glimmer-1.5": ModelSpec(
        alias="muse-glimmer-1.5",
        model_id="meta/muse-glimmer-1.5",
        provider_tag="nextbit/fp4",
        supports_seed=True,
        note="Pinned nextbit/fp4: tools=Yes, logprobs=Yes, top_logprobs=20, seed=Yes ($0.30/$1.20 per 1M)",
    ),
}
