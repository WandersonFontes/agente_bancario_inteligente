"""Ferramenta determinística do Agente de Entrevista de Crédito (recálculo e persistência de score)."""

import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.config.logger import logger
from src.domain.models import ValidationError
from src.domain.score_calculator import calcular_novo_score
from src.infrastructure.csv_repository import CSVRepository


def _get_repository() -> CSVRepository:
    """Instancia o repositório CSV com as configurações vigentes."""
    return CSVRepository()


@tool
def processar_entrevista_score(
    renda_mensal: float,
    tipo_emprego: str,
    despesas_fixas: float,
    num_dependentes: int,
    tem_dividas: str,
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Calcula deterministicamente o novo score de crédito (0 a 1000) com base nos 5 dados
    coletados na entrevista financeira, persiste o novo score em `clientes.csv` e atualiza
    o perfil do cliente na sessão.

    Args:
        renda_mensal: Renda mensal do cliente em Reais (>= 0).
        tipo_emprego: Vínculo empregatício ('formal', 'autônomo' ou 'desempregado').
        despesas_fixas: Total de despesas fixas mensais em Reais (>= 0).
        num_dependentes: Número de dependentes financeiros (inteiro >= 0).
        tem_dividas: Existência de dívidas ativas ('sim' ou 'não').
    """
    current_state = state or {}
    is_authenticated = bool(current_state.get("is_authenticated", False))
    cliente_state = current_state.get("cliente") or {}
    cpf = str(cliente_state.get("cpf", "")).strip()

    if not is_authenticated or not cpf:
        payload = {
            "sucesso": False,
            "erro": "NAO_AUTENTICADO",
            "mensagem_interna": "Cliente não autenticado. Não é possível processar a entrevista.",
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="processar_entrevista_score",
                    )
                ]
            }
        )

    try:
        novo_score = calcular_novo_score(
            renda_mensal=renda_mensal,
            despesas=despesas_fixas,
            tipo_emprego=tipo_emprego,
            num_dependentes=num_dependentes,
            tem_dividas=tem_dividas,
        )
    except ValidationError as exc:
        payload = {
            "sucesso": False,
            "erro": "DADOS_ENTREVISTA_INVALIDOS",
            "mensagem_interna": f"Erro de validação nos dados da entrevista: {exc}",
        }
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="processar_entrevista_score",
                    )
                ]
            }
        )

    repo = _get_repository()
    cliente_atual = repo.buscar_cliente(cpf)
    score_anterior = (
        cliente_atual.score
        if cliente_atual is not None
        else int(cliente_state.get("score_atual", 0))
    )

    cliente_atualizado = repo.atualizar_score(cpf, novo_score)
    novo_teto = repo.buscar_teto_por_score(novo_score)

    cliente_dict = {
        "cpf": cliente_atualizado.cpf,
        "nome": cliente_atualizado.nome,
        "data_nascimento": cliente_atualizado.data_nascimento,
        "score_atual": cliente_atualizado.score,
        "limite_atual": cliente_atualizado.limite_atual,
    }

    payload = {
        "sucesso": True,
        "score_anterior": score_anterior,
        "novo_score": novo_score,
        "novo_teto_faixa": novo_teto,
        "pending_limit_request": current_state.get("pending_limit_request"),
        "mensagem_interna": (
            f"Score atualizado com sucesso de {score_anterior} para {novo_score}. "
            "Chame imediatamente `transferir_atendimento(destino='credito', contexto_resumo='retorno_entrevista')` "
            "para concluir a reavaliação do limite de crédito."
        ),
    }

    logger.info(
        f"Entrevista de score concluída para CPF {cpf}: {score_anterior} -> {novo_score}",
        extra={
            "event": "interview_score_calculated",
            "details": {"cpf": cpf, "score_anterior": score_anterior, "novo_score": novo_score},
        },
    )

    return Command(
        update={
            "cliente": cliente_dict,
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name="processar_entrevista_score",
                )
            ],
        }
    )
