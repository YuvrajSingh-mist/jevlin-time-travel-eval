"""Central configuration loaded from config.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"
DATA_DIR = ROOT / "data"
QUESTIONS_PATH = DATA_DIR / "questions.json"
RUNS_DIR = ROOT / "runs"
HF_EXPORT_DIR = ROOT / "hf_dataset"

RAW_CONFIG: dict[str, Any] = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
_exp = RAW_CONFIG["experiment"]
_samp = RAW_CONFIG["sampling"]
_jv = RAW_CONFIG["jevlin"]

CONDITIONS: tuple[str, ...] = tuple(_exp["conditions"])
STARTING_BANKROLL: float = float(_exp["starting_bankroll"])
MIN_BET: float = float(_exp["min_bet"])
DEFAULT_ROUNDS: int = int(_exp["rounds"])
DEFAULT_SEED: int = int(_exp["seed"])

DEFAULT_TEMPERATURE: float = float(_samp["temperature"])
DEFAULT_TOP_P: float = float(_samp["top_p"])
DEFAULT_LOGPROBS: bool = bool(_samp["logprobs"])
DEFAULT_TOP_LOGPROBS: int = int(_samp["top_logprobs"])
DEFAULT_PARALLEL_TOOL_CALLS: bool = bool(_samp["parallel_tool_calls"])
DEFAULT_EFFORT: str = str(_samp["default_effort"])
DEFAULT_MAX_TURNS: int = int(_samp["max_turns"])
MAX_RETRIES: int = int(_samp["max_retries"])

DEFAULT_JEVLIN_PROVIDER: str = str(_jv["provider"])
MAX_SEARCH_RESULTS: int = int(_jv["max_search_results"])

OPENROUTER_BASE_URL: str = str(RAW_CONFIG["openrouter"]["base_url"])
HF_REPO_ID: str = str(RAW_CONFIG["huggingface"]["repo_id"])


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    model_id: str
    provider_tag: str
    default_effort: str = DEFAULT_EFFORT
    supports_seed: bool = True
    note: str = ""


MODEL_REGISTRY: dict[str, ModelSpec] = {
    alias: ModelSpec(
        alias=alias,
        model_id=str(cfg["model_id"]),
        provider_tag=str(cfg["provider_tag"]),
        default_effort=str(cfg.get("default_effort", DEFAULT_EFFORT)),
        supports_seed=bool(cfg.get("supports_seed", True)),
        note=str(cfg.get("note", "")),
    )
    for alias, cfg in RAW_CONFIG["models"].items()
}
