"""Environment-driven application configuration."""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class Settings(BaseModel):
    """Typed runtime settings loaded from environment variables."""

    llm_provider: Literal["ollama", "openrouter"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    openrouter_api_key: str = ""
    openrouter_model: str = "openai/gpt-4o-mini"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    adzuna_app_id: str = ""
    adzuna_app_key: str = ""

    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_timeout: int = Field(default=90, ge=5, le=300)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    max_search_retries: int = Field(default=2, ge=0, le=2)
    max_clarification_questions: int = Field(default=3, ge=1, le=3)
    max_postings: int = Field(default=200, ge=10, le=500)
    batch_size: int = Field(default=50, ge=5, le=100)
    min_sufficient_postings: int = Field(default=15, ge=1, le=100)
    enable_llm_skill_extraction: bool = False
    enable_llm_salary_fallback: bool = True

    def validate_llm(self) -> None:
        if self.llm_provider == "openrouter" and not self.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when LLM_PROVIDER=openrouter.")
        if self.llm_provider == "ollama" and not self.ollama_model:
            raise ValueError("OLLAMA_MODEL is required when LLM_PROVIDER=ollama.")

    def validate_adzuna(self) -> None:
        if not self.adzuna_app_id or not self.adzuna_app_key:
            raise ValueError("ADZUNA_APP_ID and ADZUNA_APP_KEY are required for Adzuna collection.")


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def get_settings() -> Settings:
    """Load settings from .env and process environment."""
    load_dotenv(override=True)
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    return Settings(
        llm_provider="openrouter" if provider == "openrouter" else "ollama",
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip(),
        openrouter_base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        adzuna_app_id=os.getenv("ADZUNA_APP_ID", "").strip(),
        adzuna_app_key=os.getenv("ADZUNA_APP_KEY", "").strip(),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        llm_timeout=int(os.getenv("LLM_TIMEOUT", "90")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        max_search_retries=int(os.getenv("MAX_SEARCH_RETRIES", "2")),
        max_clarification_questions=int(os.getenv("MAX_CLARIFICATION_QUESTIONS", "3")),
        max_postings=int(os.getenv("MAX_POSTINGS", "200")),
        batch_size=int(os.getenv("BATCH_SIZE", "50")),
        min_sufficient_postings=int(os.getenv("MIN_SUFFICIENT_POSTINGS", "15")),
        enable_llm_skill_extraction=_env_bool("ENABLE_LLM_SKILL_EXTRACTION", False),
        enable_llm_salary_fallback=_env_bool("ENABLE_LLM_SALARY_FALLBACK", True),
    )
