"""Settings of this service (environment variables BM_*). The Claude API key is ANTHROPIC_API_KEY, read by the SDK."""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BM_", extra="ignore")

    forecasting_url: str = "http://localhost:8101"
    occupancy_url: str = "http://localhost:8102"
    anomaly_url: str = "http://localhost:8103"
    twin_url: str = "http://localhost:8104"
    optimization_url: str = "http://localhost:8105"
    backend_url: str = "http://localhost:8080"

    llm_model: str = "claude-opus-5-5"
    # Cost guard per cycle: calls to Claude, and tokens (in and out) after which no further call is made.
    llm_max_calls: int = 3
    llm_max_tokens_per_cycle: int = 40_000
    llm_timeout_s: float = 90.0

    solver: str = "DIFFERENTIAL_EVOLUTION"
    solver_evaluations: int = 128


@lru_cache
def get_settings() -> AgentSettings:
    return AgentSettings()


def has_api_key() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
