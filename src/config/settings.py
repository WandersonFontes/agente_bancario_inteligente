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

    # Diretórios e arquivos de dados
    data_dir: Path = Field(default=Path("./data"))
    log_dir: Path = Field(default=Path("./logs"))
    log_level: str = Field(default="INFO")
    file_lock_timeout: float = Field(default=5.0, gt=0.0)

    # Configurações de Câmbio
    fx_timeout_seconds: float = Field(default=4.0, gt=0.0)
    fx_cache_ttl_seconds: int = Field(default=60, gt=0)

    @property
    def clientes_csv_path(self) -> Path:
        """Caminho para o arquivo clientes.csv."""
        return self.data_dir / "clientes.csv"

    @property
    def score_limite_csv_path(self) -> Path:
        """Caminho para o arquivo score_limite.csv."""
        return self.data_dir / "score_limite.csv"

    @property
    def solicitacoes_csv_path(self) -> Path:
        """Caminho para o arquivo solicitacoes_aumento_limite.csv."""
        return self.data_dir / "solicitacoes_aumento_limite.csv"


def get_settings() -> Settings:
    """Retorna uma instância de Settings."""
    return Settings()


settings = get_settings()
