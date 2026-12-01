"""Configurações centralizadas da aplicação via pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configurações tipadas carregadas do ambiente ou arquivo .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Provedor e modelo de LLM
    llm_provider: Literal["gemini", "groq", "openai"] = Field(default="gemini")
    llm_model: str = Field(default="gemini-3.5-flash-lite")
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)

    # Chaves de API
    google_api_key: str = Field(default="")
    groq_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")

    # Observabilidade (Langfuse) — opcional; ativa somente se as duas chaves estiverem definidas
    langfuse_public_key: str = Field(default="")
    langfuse_secret_key: str = Field(default="")
    langfuse_host: str = Field(default="https://cloud.langfuse.com")

    # Diretórios e arquivos de dados
    data_dir: Path = Field(default=Path("./data"))
    log_dir: Path = Field(default=Path("./logs"))
    log_level: str = Field(default="INFO")
    file_lock_timeout: float = Field(default=5.0, gt=0.0)

    # Configurações de Câmbio
    fx_timeout_seconds: float = Field(default=4.0, gt=0.0)
    fx_cache_ttl_seconds: int = Field(default=60, gt=0)


def get_settings() -> Settings:
    """Retorna uma instância de Settings."""
    return Settings()


settings = get_settings()
