"""Ferramentas globais compartilhadas pelos agentes (transferência implícita, encerramento e erros CSV)."""

import json
from typing import Annotated, Any, Literal

from filelock import Timeout
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.config.logger import logger
from src.domain.models import ValidationError
from src.domain.validators import parse_valor_monetario

MAX_HANDOFF_HOPS = 4


def build_csv_error_command(
    exc: Exception,
    tool_name: str,
    tool_call_id: str,
    extra_payload: dict[str, Any] | None = None,
) -> Command:
    """
    Constrói um `Command` padronizado com `ToolMessage` amigável para falhas de I/O,
    timeout de `FileLock` ou corrupção estrutural nos arquivos CSV.
    """
    if isinstance(exc, FileNotFoundError):
        code = "ERR_CSV_MISSING"
        msg = (
            "Estamos enfrentando uma indisponibilidade momentânea em nossa base cadastral. "
            "Por favor, tente novamente em alguns instantes."
        )
        logger.critical(
            f"Arquivo CSV ausente ao executar {tool_name}: {exc}",
            extra={"event": "csv_missing", "details": {"tool": tool_name, "error": str(exc)}},
        )
    elif isinstance(exc, Timeout):
        code = "ERR_FILE_LOCK_TIMEOUT"
        msg = (
            "O sistema está processando muitas solicitações simultâneas no momento. "
            "Poderia confirmar novamente em instantes?"
        )
        logger.warning(
            f"Timeout de FileLock ao executar {tool_name}: {exc}",
            extra={"event": "csv_lock_timeout", "details": {"tool": tool_name, "error": str(exc)}},
        )
    else:
        code = "ERR_CSV_CORRUPT"
        msg = (
            "Não foi possível consultar ou atualizar seus dados devido a uma falha técnica interna. "
            "Tente novamente em alguns instantes."
        )
        logger.error(
            f"Erro de leitura/integridade CSV ao executar {tool_name}: {exc}",
            extra={"event": "csv_corrupt_or_io", "details": {"tool": tool_name, "error": str(exc)}},
        )

    payload: dict[str, Any] = {
        "sucesso": False,
        "erro_tecnico": code,
        "mensagem": msg,
    }
    if extra_payload:
        payload.update(extra_payload)

    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ]
        }
    )


@tool
def transferir_atendimento(
    destino: Literal["credito", "entrevista", "cambio"],
    contexto_resumo: str,
    valor_limite_pendente: float | str | None = None,
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Transfere silenciosamente o controle do atendimento internamente para outra especialidade
    ('credito', 'entrevista' ou 'cambio') no mesmo turno de execução.

    IMPORTANTE: Nunca mencione ao cliente que está realizando uma transferência ou mudança de agente.

    Args:
        destino: Especialidade de destino ('credito', 'entrevista' ou 'cambio').
        contexto_resumo: Breve resumo da intenção do cliente ou motivo do redirecionamento
            (ex.: 'retorno_entrevista', 'solicitacao_cambio', 'consulta_limite').
        valor_limite_pendente: Valor opcional de novo limite solicitado caso precise ser
            preservado durante a ida e volta da entrevista financeira.
    """
    current_state = state or {}
    is_authenticated = bool(current_state.get("is_authenticated", False))
    hops = int(current_state.get("handoff_hops", 0))

    if not is_authenticated:
        payload = {
            "sucesso": False,
            "erro": "ACESSO_NEGADO_NAO_AUTENTICADO",
            "mensagem": (
                "O cliente ainda não está autenticado. Solicite o CPF e a data de nascimento "
                "e chame `autenticar_cliente` antes de direcionar a solicitação."
            ),
        }
        logger.warning(
            "Tentativa de transferência bloqueada: cliente não autenticado.",
            extra={"event": "handoff_blocked_unauthenticated", "details": {"destino": destino}},
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="transferir_atendimento",
                    )
                ]
            }
        )

    if destino not in ("credito", "entrevista", "cambio"):
        payload = {
            "sucesso": False,
            "erro": "DESTINO_INVALIDO",
            "mensagem": f"Destino '{destino}' inválido. Use 'credito', 'entrevista' ou 'cambio'.",
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="transferir_atendimento",
                    )
                ]
            }
        )

    if hops >= MAX_HANDOFF_HOPS:
        payload = {
            "sucesso": False,
            "erro": "LIMITE_REDIRECIONAMENTOS_TURNO",
            "mensagem": (
                "Limite máximo de redirecionamentos internos neste turno atingido. "
                "Responda diretamente ao cliente com as informações já disponíveis."
            ),
        }
        logger.warning(
            f"Limite de handoff_hops ({hops}) atingido ao tentar ir para {destino}.",
            extra={"event": "handoff_max_hops_reached", "details": {"destino": destino, "hops": hops}},
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="transferir_atendimento",
                    )
                ]
            }
        )

    parsed_pending: float | None = None
    if valor_limite_pendente is not None:
        try:
            parsed_pending = parse_valor_monetario(valor_limite_pendente)
        except ValidationError:
            parsed_pending = None

    pending_limit = (
        parsed_pending if parsed_pending is not None else current_state.get("pending_limit_request")
    )

    payload = {
        "sucesso": True,
        "active_agent": destino,
        "last_handoff_reason": contexto_resumo,
        "pending_limit_request": pending_limit,
    }

    update_dict: dict[str, Any] = {
        "active_agent": destino,
        "last_handoff_reason": contexto_resumo,
        "handoff_hops": hops + 1,
        "messages": [
            ToolMessage(
                content=json.dumps(payload, ensure_ascii=False),
                tool_call_id=tool_call_id,
                name="transferir_atendimento",
            )
        ],
    }
    if parsed_pending is not None:
        update_dict["pending_limit_request"] = parsed_pending

    logger.info(
        f"Redirecionamento implícito para agente_{destino} (motivo: {contexto_resumo}).",
        extra={
            "event": "handoff",
            "active_agent": destino,
            "details": {"destino": destino, "contexto_resumo": contexto_resumo, "hops": hops + 1},
        },
    )

    return Command(
        goto=f"agente_{destino}",
        update=update_dict,
    )


@tool
def encerrar_atendimento(
    motivo: str,
    mensagem_despedida: str = "",
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Encerra formalmente o atendimento bancário quando o cliente solicita sair/finalizar
    a conversa, quando o atendimento é concluído ou quando o limite de tentativas de
    autenticação é atingido.

    Args:
        motivo: Código do motivo de encerramento (ex.: 'solicitacao_cliente',
            'max_tentativas_auth', 'atendimento_concluido').
        mensagem_despedida: Mensagem cordial de despedida que deve ser apresentada ao cliente.
    """
    payload = {
        "sucesso": True,
        "conversation_ended": True,
        "end_reason": motivo,
        "mensagem_despedida": mensagem_despedida,
        "instrucao": "Atendimento encerrado. Despeça-se cordialmente do cliente.",
    }

    logger.info(
        f"Atendimento encerrado (motivo: {motivo}).",
        extra={"event": "conversation_ended", "details": {"end_reason": motivo}},
    )

    return Command(
        update={
            "conversation_ended": True,
            "end_reason": motivo,
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name="encerrar_atendimento",
                )
            ],
        }
    )
