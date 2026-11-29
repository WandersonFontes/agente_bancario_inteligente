"""Ferramentas globais compartilhadas pelos agentes (transferência implícita e encerramento)."""

import json
from typing import Annotated, Any, Literal

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.config.logger import logger

MAX_HANDOFF_HOPS = 4


@tool
def transferir_atendimento(
    destino: Literal["credito", "entrevista", "cambio"],
    contexto_resumo: str,
    valor_limite_pendente: float | None = None,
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

    pending_limit = (
        valor_limite_pendente
        if valor_limite_pendente is not None
        else current_state.get("pending_limit_request")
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
    if valor_limite_pendente is not None:
        update_dict["pending_limit_request"] = float(valor_limite_pendente)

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
