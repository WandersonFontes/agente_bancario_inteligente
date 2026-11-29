"""Ferramentas determinísticas do Agente de Crédito (consulta e solicitação de aumento de limite)."""

import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.config.logger import logger
from src.domain.credit_policy import avaliar_solicitacao_limite
from src.domain.models import RegraNegocioError, ValidationError
from src.infrastructure.csv_repository import CSVRepository


def _get_repository() -> CSVRepository:
    """Instancia o repositório CSV com as configurações vigentes."""
    return CSVRepository()


def _formatar_brl(valor: float) -> str:
    """Formata um float em moeda brasileira (ex.: R$ 2.500,00)."""
    texto = f"{valor:,.2f}"
    texto = texto.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"R$ {texto}"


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
        "limite_formatado": _formatar_brl(cliente.limite_atual),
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

    repo = _get_repository()
    cliente = repo.buscar_cliente(cpf)
    if cliente is None:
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

    teto_faixa = repo.buscar_teto_por_score(cliente.score)

    # 1. Valida se o novo limite é estritamente superior ao limite atual antes de gravar no CSV
    try:
        avaliacao = avaliar_solicitacao_limite(
            cliente=cliente,
            novo_limite_solicitado=float(novo_limite_solicitado),
            teto_faixa=teto_faixa,
        )
    except (RegraNegocioError, ValidationError) as exc:
        payload = {
            "sucesso_operacao": False,
            "erro_validacao": str(exc),
            "status_pedido": None,
            "limite_anterior": cliente.limite_atual,
            "novo_limite": float(novo_limite_solicitado),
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

    # 2. Cria o registro inicialmente como 'pendente' em solicitacoes_aumento_limite.csv
    solicitacao_pendente = repo.criar_solicitacao_pendente(
        cpf_cliente=cliente.cpf,
        limite_atual=cliente.limite_atual,
        novo_limite_solicitado=float(novo_limite_solicitado),
    )

    # 3. Atualiza o status da solicitação para 'aprovado' ou 'rejeitado'
    solicitacao_final = repo.atualizar_status_solicitacao(
        cpf_cliente=cliente.cpf,
        data_hora_solicitacao=solicitacao_pendente.data_hora_solicitacao,
        novo_status=avaliacao.status,
    )

    # 4. Se aprovado, atualiza também o limite_atual do cliente em clientes.csv e limpa pending_limit_request
    if avaliacao.status == "aprovado":
        cliente_pos = repo.atualizar_limite(cliente.cpf, float(novo_limite_solicitado))
        cliente_dict = {
            "cpf": cliente_pos.cpf,
            "nome": cliente_pos.nome,
            "data_nascimento": cliente_pos.data_nascimento,
            "score_atual": cliente_pos.score,
            "limite_atual": cliente_pos.limite_atual,
        }
        payload = {
            "sucesso_operacao": True,
            "erro_validacao": None,
            "status_pedido": "aprovado",
            "limite_anterior": cliente.limite_atual,
            "novo_limite": cliente_pos.limite_atual,
            "novo_limite_formatado": _formatar_brl(cliente_pos.limite_atual),
            "protocolo_timestamp": solicitacao_final.data_hora_solicitacao,
            "mensagem": (
                f"Aumento de limite para {_formatar_brl(cliente_pos.limite_atual)} APROVADO e já ativo!"
            ),
        }
        return Command(
            update={
                "cliente": cliente_dict,
                "pending_limit_request": None,
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="solicitar_aumento_limite",
                    )
                ],
            }
        )

    # 5. Se rejeitado, preserva o valor solicitado em pending_limit_request e orienta oferta da entrevista
    cliente_dict = {
        "cpf": cliente.cpf,
        "nome": cliente.nome,
        "data_nascimento": cliente.data_nascimento,
        "score_atual": cliente.score,
        "limite_atual": cliente.limite_atual,
    }
    payload = {
        "sucesso_operacao": True,
        "erro_validacao": None,
        "status_pedido": "rejeitado",
        "limite_anterior": cliente.limite_atual,
        "novo_limite": float(novo_limite_solicitado),
        "teto_permitido_atual": teto_faixa,
        "protocolo_timestamp": solicitacao_final.data_hora_solicitacao,
        "mensagem": (
            f"Solicitação de aumento para {_formatar_brl(float(novo_limite_solicitado))} REJEITADA "
            f"com o perfil atual. Ofereça imediatamente ao cliente realizar uma rápida atualização "
            "financeira (entrevista de crédito) para reavaliar seu score."
        ),
    }
    return Command(
        update={
            "cliente": cliente_dict,
            "pending_limit_request": float(novo_limite_solicitado),
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name="solicitar_aumento_limite",
                )
            ],
        }
    )
