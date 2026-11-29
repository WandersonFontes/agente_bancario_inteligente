"""Ferramentas exclusivas do Agente de Triagem (autenticação segura com regra de 3 tentativas)."""

import json
from typing import Annotated, Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from src.config.logger import logger
from src.domain.models import ValidationError
from src.domain.validators import normalizar_e_validar_entradas
from src.infrastructure.csv_repository import CSVRepository

MAX_AUTH_ATTEMPTS = 3


def _get_repository() -> CSVRepository:
    """Instancia o repositório CSV com as configurações vigentes."""
    return CSVRepository()


@tool
def autenticar_cliente(
    cpf_bruto: str,
    data_nascimento_bruta: str,
    state: Annotated[dict[str, Any] | None, InjectedState] = None,
    tool_call_id: Annotated[str, InjectedToolCallId] = "",
) -> Command:
    """
    Autentica o cliente validando CPF e data de nascimento na base cadastral do Banco Ágil.

    Regras:
    - Erros de formato (ex.: CPF sem 11 dígitos ou data inválida) NÃO consomem tentativas;
      solicite ao cliente que informe novamente no formato correto.
    - Credenciais que não conferem com a base consomem 1 tentativa (máximo de 3 tentativas).
    - Na 3ª falha consecutiva, o atendimento é automaticamente encerrado por segurança.

    Args:
        cpf_bruto: CPF informado pelo cliente (com ou sem pontuação, 11 dígitos).
        data_nascimento_bruta: Data de nascimento informada (ex.: DD/MM/AAAA ou AAAA-MM-DD).
    """
    current_state = state or {}
    tentativas_atuais = int(current_state.get("auth_attempts", 0))

    # 1. Validação sintática (não consome tentativas de autenticação)
    try:
        cpf_limpo, dob_iso = normalizar_e_validar_entradas(cpf_bruto, data_nascimento_bruta)
    except ValidationError as exc:
        restantes = max(0, MAX_AUTH_ATTEMPTS - tentativas_atuais)
        payload = {
            "sucesso": False,
            "erro_formato": True,
            "mensagem": (
                f"Formato inválido: {exc} Solicite ao cliente que corrija o formato "
                "(CPF com 11 dígitos e data de nascimento em DD/MM/AAAA)."
            ),
            "tentativas_usadas": tentativas_atuais,
            "tentativas_restantes": restantes,
            "bloqueado": False,
            "cliente": None,
        }
        logger.info(
            f"Erro de formato na autenticação (tentativas mantidas em {tentativas_atuais}): {exc}",
            extra={"event": "auth_format_error", "details": {"error": str(exc)}},
        )
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="autenticar_cliente",
                    )
                ]
            }
        )

    # 2. Validação semântica na base clientes.csv
    repo = _get_repository()
    try:
        cliente = repo.autenticar(cpf_limpo, dob_iso)
    except FileNotFoundError:
        payload = {
            "sucesso": False,
            "erro_formato": False,
            "erro_tecnico": "ERR_CSV_MISSING",
            "mensagem": (
                "Estamos enfrentando uma indisponibilidade momentânea em nossa base cadastral. "
                "Por favor, tente novamente em alguns instantes."
            ),
            "tentativas_usadas": tentativas_atuais,
            "tentativas_restantes": max(0, MAX_AUTH_ATTEMPTS - tentativas_atuais),
            "bloqueado": False,
            "cliente": None,
        }
        logger.critical("Arquivo clientes.csv não encontrado durante autenticação.")
        return Command(
            update={
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="autenticar_cliente",
                    )
                ]
            }
        )

    if cliente is not None:
        cliente_dict = {
            "cpf": cliente.cpf,
            "nome": cliente.nome,
            "data_nascimento": cliente.data_nascimento,
            "score_atual": cliente.score,
            "limite_atual": cliente.limite_atual,
        }
        payload = {
            "sucesso": True,
            "erro_formato": False,
            "mensagem": f"Cliente {cliente.nome} autenticado com sucesso.",
            "tentativas_usadas": 0,
            "tentativas_restantes": MAX_AUTH_ATTEMPTS,
            "bloqueado": False,
            "cliente": cliente_dict,
        }
        return Command(
            update={
                "is_authenticated": True,
                "auth_attempts": 0,
                "cliente": cliente_dict,
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="autenticar_cliente",
                    )
                ],
            }
        )

    # 3. Falha de credenciais (CPF não encontrado ou data de nascimento divergente)
    novas_tentativas = tentativas_atuais + 1
    restantes = max(0, MAX_AUTH_ATTEMPTS - novas_tentativas)
    bloqueado = novas_tentativas >= MAX_AUTH_ATTEMPTS

    if bloqueado:
        payload = {
            "sucesso": False,
            "erro_formato": False,
            "mensagem": (
                "As credenciais não conferem pela 3ª vez consecutiva. "
                "Por segurança, o atendimento foi encerrado. Despeça-se cordialmente do cliente "
                "informando que não foi possível concluir a identificação neste momento."
            ),
            "tentativas_usadas": novas_tentativas,
            "tentativas_restantes": 0,
            "bloqueado": True,
            "cliente": None,
        }
        logger.warning(
            f"Cliente bloqueado após {novas_tentativas} tentativas de autenticação falhas (CPF: {cpf_limpo}).",
            extra={"event": "auth_blocked", "details": {"cpf": cpf_limpo, "attempts": novas_tentativas}},
        )
        return Command(
            update={
                "is_authenticated": False,
                "auth_attempts": novas_tentativas,
                "conversation_ended": True,
                "end_reason": "max_tentativas_auth",
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="autenticar_cliente",
                    )
                ],
            }
        )

    payload = {
        "sucesso": False,
        "erro_formato": False,
        "mensagem": (
            f"CPF ou data de nascimento não conferem. "
            f"Restam {restantes} tentativa(s) antes do bloqueio de segurança."
        ),
        "tentativas_usadas": novas_tentativas,
        "tentativas_restantes": restantes,
        "bloqueado": False,
        "cliente": None,
    }
    return Command(
        update={
            "is_authenticated": False,
            "auth_attempts": novas_tentativas,
            "messages": [
                ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name="autenticar_cliente",
                )
            ],
        }
    )
