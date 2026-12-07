"""Experiment settings, loaded from a TOML file (see config.toml)."""
from __future__ import annotations

import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

H_RULES = ("text", "mixed", "image")      # 0%, 50%, 100% image slots
R_RULES = ("total", "detail")             # R-Total, R-Detail


@dataclass
class ModelConfig:
    provider: str = "anthropic"
    model: str = "claude-opus-4-8"
    thinking: str = "off"                 # proposal: thinking off
    timeout: int = 120
    max_infra_retries: int = 3            # Pi failures (not illegal moves)
    retry_backoff_seconds: float = 10.0
    allow_reasoning_text: bool = True     # accept brief reasoning before the JSON answer
    log_reply_chars: int = 2000           # how much of each raw reply to keep in moves.jsonl


@dataclass
class ExperimentConfig:
    name: str = "main"
    seed: str = "gomoku-2026"
    k_slots: int = 4
    stone_cap: int = 30
    n_learning_games: int = 4
    n_eval_games: int = 4
    n_baseline_games: int = 8
    replicates: int = 2
    h_rules: list = field(default_factory=lambda: list(H_RULES))
    r_rules: list = field(default_factory=lambda: list(R_RULES))
    image_size: int = 512
    perception_boards: int = 10
    bot_random_rate: float = 0.0          # share of bot moves played at random (0 = full strength)
    openings_file: str = "data/openings.json"
    output_dir: str = "runs"


@dataclass
class PricingConfig:
    """USD per 1M tokens; used only for cost estimates (Pi text mode reports no usage)."""
    input: float = 5.0
    cached_input: float = 0.50
    cache_write: float = 6.25
    output: float = 25.0
    chars_per_token: float = 4.0
    tokens_per_image: int = 350
    cached_fraction: float = 0.75     # share of input tokens expected to hit the cache


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    pricing: PricingConfig = field(default_factory=PricingConfig)
    mock: bool = False                 # True: no API calls, a fake LLM plays

    @property
    def conditions(self) -> list[tuple[str, str]]:
        return [(h, r) for h in self.experiment.h_rules for r in self.experiment.r_rules]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path is None:
        return cfg
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    for section, target in (("model", cfg.model), ("experiment", cfg.experiment), ("pricing", cfg.pricing)):
        for key, value in raw.get(section, {}).items():
            if not hasattr(target, key):
                raise ValueError(f"Unknown setting [{section}] {key}")
            setattr(target, key, value)
    cfg.mock = bool(raw.get("mock", False))
    for h in cfg.experiment.h_rules:
        if h not in H_RULES:
            raise ValueError(f"Unknown H rule {h!r}; use {H_RULES}")
    for r in cfg.experiment.r_rules:
        if r not in R_RULES:
            raise ValueError(f"Unknown R rule {r!r}; use {R_RULES}")
    return cfg
