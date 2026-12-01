"""Integração opcional com Langfuse para tracing do grafo LangGraph.

Desativada por padrão: só é habilitada se `LANGFUSE_PUBLIC_KEY` e `LANGFUSE_SECRET_KEY`
estiverem definidas e o pacote `langfuse` estiver instalado. Falhas nunca quebram o atendimento.
"""

from functools import lru_cache
from typing import Any

from src.config.logger import logger
from src.config.settings import settings


@lru_cache(maxsize=1)
def _langfuse_enabled() -> bool:
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    try:
        from langfuse import Langfuse

        Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        return True
    except Exception as exc:  # noqa: BLE001 - observabilidade não pode derrubar o app
        logger.warning(f"Langfuse indisponível, tracing desativado: {exc}")
        return False


def build_tracing_config(thread_id: str) -> dict[str, Any]:
    """Retorna callbacks/metadata para mesclar no `config` do LangGraph (vazio se desativado).

    O `thread_id` vira o `session_id` no Langfuse, agrupando todos os turnos de uma conversa.
    """
    if not _langfuse_enabled():
        return {}
    try:
        from langfuse.langchain import CallbackHandler

        return {
            "callbacks": [CallbackHandler()],
            "metadata": {"langfuse_session_id": thread_id, "langfuse_tags": ["banco-agil"]},
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Falha ao criar handler Langfuse: {exc}")
        return {}


def flush_tracing() -> None:
    """Envia eventos pendentes (útil em scripts curtos)."""
    if _langfuse_enabled():
        from langfuse import get_client

        get_client().flush()
