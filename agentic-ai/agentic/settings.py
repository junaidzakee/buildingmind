"""Settings of this service (environment variables BM_*). The language model needs
GEMINI_API_KEY or ANTHROPIC_API_KEY, which agentic.tools.llm reads."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="BM_", extra="ignore")

    forecasting_url: str = "http://localhost:8101"
    occupancy_url: str = "http://localhost:8102"
    anomaly_url: str = "http://localhost:8103"
    twin_url: str = "http://localhost:8104"
    optimization_url: str = "http://localhost:8105"
    backend_url: str = "http://localhost:8080"

    # Empty: the provider whose key is set (Claude if both are), and that provider's default model.
    llm_provider: Literal["", "claude", "gemini"] = ""
    llm_model: str = ""
    # Cost guard per cycle: calls to the language model, and tokens (in and out) after which no further call is made.
    llm_max_calls: int = 3
    llm_max_tokens_per_cycle: int = 40_000
    llm_timeout_s: float = 90.0

    solver: str = "DIFFERENTIAL_EVOLUTION"
    solver_evaluations: int = 128
    schedule_evaluations: int = 256

    # Assumptions behind every cost (docs/research/S5_AGENTIC_AI.md section 3b).
    hvac_cop: float = Field(3.0, gt=0)          # heat delivered or removed per unit of electricity
    tariff_category: str = "H4-standard"        # ElCom consumer category in ctx.tariff


@lru_cache
def get_settings() -> AgentSettings:
    return AgentSettings()
