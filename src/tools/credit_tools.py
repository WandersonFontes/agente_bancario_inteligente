"""Ferramentas determinísticas do Agente de Crédito (consulta e solicitação de aumento de limite)."""

import csv
import json
from typing import Annotated, Any

from filelock import Timeout
from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from pydantic import ValidationError as PydanticValidationError

from src.config.logger import logger
from src.domain.models import RegraNegocioError, ValidationError
from src.domain.validators import formatar_brl, parse_valor_monetario
from src.infrastructure.csv_repository import (
    ClienteNaoEncontradoError,
    CSVRepository,
    CSVRepositoryError,
)
from src.tools.common_tools import build_csv_error_command


def _get_repository() -> CSVRepository:
    """Instancia o repositório CSV com as configurações vigentes."""
    return CSVRepository()


@tool
def consultar_limite_credito(
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Consulta em tempo real na base cadastral (`clientes.csv`) o limite de crédito atual
    e os dados atualizados do cliente autenticado na sessão.
    """
    current_state = state or {}
    is_authenticated = bool(current_state.get("is_authenticated", False))
    cliente_state = current_state.get("cliente") or {}
    cpf = str(cliente_state.get("cpf", "")).strip()

    if not is_authenticated or not cpf:
        payload = {
            "sucesso": False,
            "erro": "NAO_AUTENTICADO",
            "mensagem": "Cliente não autenticado. Autentique o cliente antes de consultar limite.",
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="consultar_limite_credito",
                    )
                ]
            }
        )

    repo = _get_repository()
    try:
        cliente = repo.buscar_cliente(cpf)
        if cliente is None:
            payload = {
                "sucesso": False,
                "erro": "CLIENTE_NAO_ENCONTRADO",
                "mensagem": "Não foi possível localizar o cadastro atualizado do cliente.",
            }
            return Command(
                update={
                    "messages": [
                        ToolMessage(
                            content=json.dumps(payload, ensure_ascii=False),
                            tool_call_id=tool_call_id,
                            name="consultar_limite_credito",
                        )
                    ]
                }
            )
        teto_atual = repo.buscar_teto_por_score(cliente.score)
    except (
        FileNotFoundError,
        Timeout,
        CSVRepositoryError,
        csv.Error,
        PydanticValidationError,
        ValueError,
        KeyError,
    ) as exc:
        return build_csv_error_command(
            exc=exc,
            tool_name="consultar_limite_credito",
            tool_call_id=tool_call_id,
        )

    cliente_atualizado_dict = {
        "cpf": cliente.cpf,
        "nome": cliente.nome,
        "data_nascimento": cliente.data_nascimento,
        "score_atual": cliente.score,
        "limite_atual": cliente.limite_atual,
    }
    payload = {
        "sucesso": True,
        "cpf": cliente.cpf,
        "nome": cliente.nome,
        "limite_atual": cliente.limite_atual,
        "limite_formatado": formatar_brl(cliente.limite_atual),
        "teto_disponivel_score": teto_atual,
        "pending_limit_request": current_state.get("pending_limit_request"),
    }

    return Command(
        update={
            "cliente": cliente_atualizado_dict,
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name="consultar_limite_credito",
                )
            ],
        }
    )


@tool
def solicitar_aumento_limite(
    novo_limite_solicitado: float,
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Registra formalmente uma solicitação de aumento de limite de crédito em
    `solicitacoes_aumento_limite.csv`, avalia deterministicamente a elegibilidade
    contra `score_limite.csv` usando o score atual do cliente e atualiza o status
    final para 'aprovado' ou 'rejeitado'.

    Args:
        novo_limite_solicitado: Novo valor total de limite desejado em Reais (deve ser maior que o limite atual).
    """
    current_state = state or {}
    is_authenticated = bool(current_state.get("is_authenticated", False))
    cliente_state = current_state.get("cliente") or {}
    cpf = str(cliente_state.get("cpf", "")).strip()

    if not is_authenticated or not cpf:
        payload = {
            "sucesso_operacao": False,
            "erro_validacao": "Cliente não autenticado. Autentique o cliente antes de solicitar aumento de limite.",
            "status_pedido": None,
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ]
            }
        )

    try:
        valor_solicitado = parse_valor_monetario(novo_limite_solicitado)
    except ValidationError as exc:
        payload = {
            "sucesso_operacao": False,
            "erro_validacao": str(exc),
            "status_pedido": None,
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ]
            }
        )

    repo = _get_repository()
    try:
        avaliacao, solicitacao_final, cliente_final = repo.processar_solicitacao_aumento(
            cpf=cpf,
            novo_limite_solicitado=valor_solicitado,
        )
    except ClienteNaoEncontradoError:
        payload = {
            "sucesso_operacao": False,
            "erro_validacao": "Cadastro do cliente não encontrado na base.",
            "status_pedido": None,
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ]
            }
        )
    except (RegraNegocioError, ValidationError) as exc:
        limite_ant = float(cliente_state.get("limite_atual", 0.0))
        payload = {
            "sucesso_operacao": False,
            "erro_validacao": str(exc),
            "status_pedido": None,
            "limite_anterior": limite_ant,
            "novo_limite": valor_solicitado,
        }
        logger.info(
            f"Solicitação de aumento inválida para CPF {cpf}: {exc}",
            extra={"event": "limit_request_invalid", "details": {"cpf": cpf, "error": str(exc)}},
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ]
            }
        )
    except (
        FileNotFoundError,
        Timeout,
        CSVRepositoryError,
        csv.Error,
        PydanticValidationError,
        ValueError,
        KeyError,
    ) as exc:
        return build_csv_error_command(
            exc=exc,
            tool_name="solicitar_aumento_limite",
            tool_call_id=tool_call_id,
            extra_payload={
                "sucesso_operacao": False,
                "erro_validacao": None,
                "status_pedido": None,
            },
        )

    cliente_dict = {
        "cpf": cliente_final.cpf,
        "nome": cliente_final.nome,
        "data_nascimento": cliente_final.data_nascimento,
        "score_atual": cliente_final.score,
        "limite_atual": cliente_final.limite_atual,
    }

    if avaliacao.status == "aprovado":
        payload = {
            "sucesso_operacao": True,
            "erro_validacao": None,
            "status_pedido": "aprovado",
            "limite_anterior": avaliacao.limite_atual,
            "novo_limite": cliente_final.limite_atual,
            "novo_limite_formatado": formatar_brl(cliente_final.limite_atual),
            "protocolo_timestamp": solicitacao_final.data_hora_solicitacao,
            "mensagem": (
                f"Aumento de limite para {formatar_brl(cliente_final.limite_atual)} APROVADO e já ativo!"
            ),
        }
        return Command(
            update={
                "cliente": cliente_dict,
                "pending_limit_request": None,
                "last_handoff_reason": None,
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ],
            }
        )

    payload = {
        "sucesso_operacao": True,
        "erro_validacao": None,
        "status_pedido": "rejeitado",
        "limite_anterior": avaliacao.limite_atual,
        "novo_limite": valor_solicitado,
        "teto_permitido_atual": avaliacao.limite_maximo_faixa,
        "protocolo_timestamp": solicitacao_final.data_hora_solicitacao,
        "mensagem": (
            f"Solicitação de aumento para {formatar_brl(valor_solicitado)} REJEITADA "
            f"com o perfil atual. Ofereça imediatamente ao cliente realizar uma rápida atualização "
            "financeira (entrevista de crédito) para reavaliar seu score."
        ),
    }
    rejection_updates: dict[str, Any] = {
        "cliente": cliente_dict,
        "pending_limit_request": valor_solicitado,
        "messages": [
            ToolMessage(
                content=json.dumps(payload, ensure_ascii=False),
                tool_call_id=tool_call_id,
                name="solicitar_aumento_limite",
            )
        ],
    }
    if current_state.get("last_handoff_reason") == "retorno_entrevista":
        rejection_updates["last_handoff_reason"] = "reanalise_pos_entrevista_concluida"

    return Command(update=rejection_updates)
