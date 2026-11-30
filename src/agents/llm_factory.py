"""Fábrica multi-provedor de modelos LLM (Google Gemini, Groq e OpenAI) com lazy imports e fallback."""

from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool

from src.config.logger import logger
from src.config.settings import Settings
from src.config.settings import settings as default_settings

_PLACEHOLDER_KEYS = {"", "sua_chave_gemini_aqui", "sua_chave_aqui", "your_api_key_here"}
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = ("gemini-4-hydrogen", "gemini-3.1-flash-lite")
_DEPRECATED_GEMINI_PREFIXES = (
    "gemini-2.5",
    "models/gemini-2.5",
    "gemini-2.0",
    "models/gemini-2.0",
    "gemini-1.5",
    "models/gemini-1.5",
)


class LLMConfigurationError(RuntimeError):
    """Exceção lançada quando a chave de API ou provedor de LLM não está configurado."""


class LLMAuthenticationError(LLMConfigurationError):
    """Exceção lançada quando o provedor recusa a chave de API configurada (401/403/API_KEY_INVALID)."""


def _validar_api_key(key: str, provider_name: str, env_var: str) -> str:
    """Valida que a chave de API do provedor selecionado foi preenchida."""
    limpa = (key or "").strip()
    if limpa in _PLACEHOLDER_KEYS:
        raise LLMConfigurationError(
            f"Chave de API ausente para o provedor '{provider_name}'. "
            f"Defina a variável de ambiente {env_var} no arquivo .env."
        )
    return limpa


def resolve_gemini_model_name(raw_model: str) -> str:
    """
    Resolve o nome do modelo Gemini preservando modelos ativos explícitos e substituindo
    automaticamente séries legadas/descontinuadas (1.5 / 2.0 / 2.5) por `gemini-4-hydrogen`.
    """
    cleaned = (raw_model or "").strip()
    if not cleaned:
        return DEFAULT_GEMINI_MODEL
    if cleaned.lower().startswith(_DEPRECATED_GEMINI_PREFIXES):
        logger.warning(
            f"Modelo Gemini legado/descontinuado '{cleaned}' substituído automaticamente "
            "por 'gemini-4-hydrogen'."
        )
        return "gemini-4-hydrogen"
    return cleaned


def is_authentication_error(exc: Exception) -> bool:
    """Identifica se uma exceção de provedor LLM decorre de API key inválida ou falta de permissão."""
    texto = f"{type(exc).__name__}: {exc}".lower()
    auth_markers = (
        "api_key_invalid",
        "invalid api key",
        "invalid_api_key",
        "authenticationerror",
        "permissiondenied",
        "permission_denied",
        "unauthenticated",
        "status code: 401",
        "status_code=401",
        "401 unauthorized",
        "403 forbidden",
    )
    return any(marker in texto for marker in auth_markers)


def create_chat_model(
    custom_settings: Settings | None = None,
    max_retries: int = 2,
) -> BaseChatModel:
    """
    Instancia e retorna o modelo de chat configurado em `settings.py` / `.env`,
    carregando apenas o SDK do provedor selecionado (*lazy import*).

    Provedores suportados:
    - `gemini`: padrão `gemini-3.5-flash-lite` (fallbacks ativos: `gemini-4-hydrogen`, `gemini-3.1-flash-lite`)
    - `groq`: padrão `llama-3.3-70b-versatile` via `ChatGroq`
    - `openai`: padrão `gpt-4o-mini` via `ChatOpenAI`

    Raises:
        LLMConfigurationError: Se a respectiva API Key estiver vazia ou provedor for inválido.
    """
    cfg = custom_settings if custom_settings is not None else default_settings
    provider = cfg.llm_provider.strip().lower()
    temperature = cfg.llm_temperature

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = _validar_api_key(cfg.google_api_key, "gemini", "GOOGLE_API_KEY")
        model_name = resolve_gemini_model_name(cfg.llm_model)
        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=max_retries,
        )

    if provider == "groq":
        from langchain_groq import ChatGroq

        api_key = _validar_api_key(cfg.groq_api_key, "groq", "GROQ_API_KEY")
        raw_model = (cfg.llm_model or "").strip()
        model_name = (
            raw_model if raw_model and not raw_model.startswith("gemini") else "llama-3.3-70b-versatile"
        )
        return ChatGroq(
            model=model_name,
            api_key=api_key,  # type: ignore[arg-type]
            temperature=temperature,
            max_retries=max_retries,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        api_key = _validar_api_key(cfg.openai_api_key, "openai", "OPENAI_API_KEY")
        raw_model = (cfg.llm_model or "").strip()
        model_name = raw_model if raw_model and not raw_model.startswith("gemini") else "gpt-4o-mini"
        return ChatOpenAI(
            model=model_name,
            api_key=api_key,  # type: ignore[arg-type]
            temperature=temperature,
            max_retries=max_retries,
        )

    raise LLMConfigurationError(
        f"Provedor de LLM não suportado: '{cfg.llm_provider}'. Use 'gemini', 'groq' ou 'openai'."
    )


def invoke_chat_model_with_tools(
    tools: Sequence[BaseTool],
    messages: list[BaseMessage],
    custom_settings: Settings | None = None,
) -> BaseMessage:
    """
    Invoca o modelo configurado com `bind_tools(tools)`.
    - Se ocorrer erro de autenticação/chave inválida, levanta `LLMAuthenticationError` imediatamente.
    - Para o provedor `gemini`, aplica fallback apenas entre modelos ativos suportados
      (`gemini-4-hydrogen`, `gemini-3.1-flash-lite`) em caso de falha transitória ou 404.
    """
    cfg = custom_settings if custom_settings is not None else default_settings
    primary_bound = create_chat_model(custom_settings=cfg).bind_tools(tools)

    try:
        return primary_bound.invoke(messages)
    except Exception as primary_exc:
        if isinstance(primary_exc, LLMConfigurationError):
            raise
        if is_authentication_error(primary_exc):
            raise LLMAuthenticationError(
                f"A chave de API do provedor '{cfg.llm_provider}' foi recusada ou é inválida."
            ) from primary_exc

        if cfg.llm_provider.strip().lower() != "gemini":
            raise

        active_primary = resolve_gemini_model_name(cfg.llm_model)
        candidates = [m for m in FALLBACK_GEMINI_MODELS if m != active_primary]
        last_exc: Exception = primary_exc

        for fb_name in candidates:
            logger.warning(
                f"Modelo primário '{active_primary}' indisponível ({primary_exc}); "
                f"acionando fallback ativo '{fb_name}'."
            )
            fb_cfg = cfg.model_copy(update={"llm_model": fb_name})
            fb_bound = create_chat_model(custom_settings=fb_cfg, max_retries=1).bind_tools(tools)
            try:
                return fb_bound.invoke(messages)
            except Exception as fb_exc:
                if is_authentication_error(fb_exc):
                    raise LLMAuthenticationError(
                        f"A chave de API do provedor '{cfg.llm_provider}' foi recusada ou é inválida."
                    ) from fb_exc
                last_exc = fb_exc

        raise last_exc from primary_exc
