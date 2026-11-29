"""Fábrica multi-provedor de modelos LLM (Google Gemini, Groq e OpenAI)."""

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from src.config.settings import Settings
from src.config.settings import settings as default_settings

_PLACEHOLDER_KEYS = {"", "sua_chave_gemini_aqui", "sua_chave_aqui", "your_api_key_here"}


class LLMConfigurationError(RuntimeError):
    """Exceção lançada quando a chave de API ou provedor de LLM não está configurado."""


def _validar_api_key(key: str, provider_name: str, env_var: str) -> str:
    """Valida que a chave de API do provedor selecionado foi preenchida."""
    limpa = (key or "").strip()
    if limpa in _PLACEHOLDER_KEYS:
        raise LLMConfigurationError(
            f"Chave de API ausente para o provedor '{provider_name}'. "
            f"Defina a variável de ambiente {env_var} no arquivo .env."
        )
    return limpa


def create_chat_model(
    custom_settings: Settings | None = None,
    max_retries: int = 3,
) -> BaseChatModel:
    """
    Instancia e retorna o modelo de chat configurado em `settings.py` / `.env`.

    Provedores suportados:
    - `gemini`: padrão `gemini-2.5-flash` via `ChatGoogleGenerativeAI`
    - `groq`: ex. `llama-3.3-70b-versatile` via `ChatGroq`
    - `openai`: ex. `gpt-4o-mini` via `ChatOpenAI`

    Raises:
        LLMConfigurationError: Se a respectiva API Key estiver vazia ou provedor for inválido.
    """
    cfg = custom_settings if custom_settings is not None else default_settings
    provider = cfg.llm_provider.strip().lower()
    temperature = cfg.llm_temperature

    if provider == "gemini":
        api_key = _validar_api_key(cfg.google_api_key, "gemini", "GOOGLE_API_KEY")
        raw_model = (cfg.llm_model or "").strip()
        # Migração automática caso .env antigo ainda especifique gemini-2.5-flash (descontinuado para novas contas)
        if not raw_model or raw_model in ("gemini-2.5-flash", "models/gemini-2.5-flash"):
            model_name = "gemini-3.5-flash-lite"
        else:
            model_name = raw_model
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=max_retries,
        )

    if provider == "groq":
        api_key = _validar_api_key(cfg.groq_api_key, "groq", "GROQ_API_KEY")
        model_name = (
            cfg.llm_model
            if cfg.llm_model and not cfg.llm_model.startswith("gemini")
            else "llama-3.3-70b-versatile"
        )
        return ChatGroq(
            model=model_name,
            api_key=api_key,  # type: ignore[arg-type]
            temperature=temperature,
            max_retries=max_retries,
        )

    if provider == "openai":
        api_key = _validar_api_key(cfg.openai_api_key, "openai", "OPENAI_API_KEY")
        model_name = (
            cfg.llm_model
            if cfg.llm_model and not cfg.llm_model.startswith("gemini")
            else "gpt-4o-mini"
        )
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,  # type: ignore[arg-type]
            temperature=temperature,
            max_retries=max_retries,
        )

    raise LLMConfigurationError(
        f"Provedor de LLM não suportado: '{cfg.llm_provider}'. Use 'gemini', 'groq' ou 'openai'."
    )
