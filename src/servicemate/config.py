"""Configuration loader for ServiceMate using environment variables only."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_if_present(env_path: Path) -> None:
    """Populate unset environment variables from a local .env file if present."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    db_path: str
    log_path: str
    max_context_tokens: int
    response_reserve_tokens: int
    max_input_tokens: int
    llm_base_url: str
    llm_api_key: str
    llm_model_primary: str
    llm_model_secondary: str
    llm_timeout_seconds: int
    llm_reasoning_effort: str = ""

    def __post_init__(self) -> None:
        if self.max_context_tokens <= 0 or self.response_reserve_tokens <= 0:
            raise ValueError("Token budget values must be positive integers.")
        if self.max_input_tokens + self.response_reserve_tokens > self.max_context_tokens:
            raise ValueError(
                "max_input_tokens + response_reserve_tokens cannot exceed max_context_tokens."
            )


def load_settings(env_file: str | Path = ".env") -> Settings:
    """Load Settings from environment variables (with optional .env fallback)."""
    _load_dotenv_if_present(Path(env_file))
    max_context = int(os.getenv("SERVICEMATE_MAX_CONTEXT_TOKENS", "3000"))
    reserve = int(os.getenv("SERVICEMATE_RESPONSE_RESERVE_TOKENS", "400"))
    max_input = int(os.getenv("SERVICEMATE_MAX_INPUT_TOKENS", str(max_context - reserve)))
    return Settings(
        db_path=os.getenv("SERVICEMATE_DB_PATH", "data/servicemate.db"),
        log_path=os.getenv("SERVICEMATE_LOG_PATH", "logs/executions.jsonl"),
        max_context_tokens=max_context,
        response_reserve_tokens=reserve,
        max_input_tokens=max_input,
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model_primary=os.getenv("LLM_MODEL_PRIMARY", "llama-3.3-70b-versatile"),
        llm_model_secondary=os.getenv("LLM_MODEL_SECONDARY", "llama-3.1-8b-instant"),
        llm_timeout_seconds=int(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        llm_reasoning_effort=os.getenv("LLM_REASONING_EFFORT", "").strip(),
    )
