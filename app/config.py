"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized, validated settings for AxiomForge."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # LLM provider configuration
    llm_provider: Literal["ollama", "openai", "anthropic", "gemini"] = "ollama"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=90, ge=5, le=600)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # Ollama (free local default)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    # Optional cloud providers
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-latest"
    google_api_key: str = ""
    gemini_model: str = "gemini-2.0-flash"

    # RAG / ChromaDB
    chroma_persist_dir: str = "./data/chroma_db"
    embedding_backend: Literal["local_hash", "chroma_default"] = "local_hash"

    # Agent guards
    max_review_retries: int = Field(default=2, ge=0, le=2)

    # Storage & upload limits
    approved_bullets_path: str = "./data/approved_bullets.json"
    run_log_path: str = "./data/run_logs.jsonl"
    max_pdf_size_mb: int = Field(default=5, ge=1, le=25)

    # API / UI networking
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    axiomforge_api_url: str = "http://127.0.0.1:8000"

    @property
    def max_pdf_size_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    def ensure_data_dirs(self) -> None:
        """Create local runtime directories if they do not exist."""
        Path(self.chroma_persist_dir).mkdir(parents=True, exist_ok=True)
        Path(self.approved_bullets_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.run_log_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_data_dirs()
    return settings
