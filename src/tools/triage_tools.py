"""Ferramentas exclusivas do Agente de Triagem (autenticação segura com regra de 3 tentativas)."""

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
from src.domain.models import ValidationError
from src.domain.validators import normalizar_e_validar_entradas
from src.infrastructure.csv_repository import CSVRepository, CSVRepositoryError
from src.tools.common_tools import build_csv_error_command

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

    # 0. Guarda determinística: bloqueia reexecução se a sessão já estiver encerrada ou bloqueada
    if bool(current_state.get("conversation_ended", False)) or tentativas_atuais >= MAX_AUTH_ATTEMPTS:
        end_reason = str(current_state.get("end_reason") or "max_tentativas_auth")
        payload = {
            "sucesso": False,
            "erro_formato": False,
            "mensagem": (
                "Atendimento já encerrado por limite de tentativas de segurança. "
                "Não solicite novos dados ao cliente."
            ),
            "tentativas_usadas": max(tentativas_atuais, MAX_AUTH_ATTEMPTS),
            "tentativas_restantes": 0,
            "bloqueado": True,
            "cliente": None,
        }
        return Command(
            update={
                "is_authenticated": False,
                "auth_attempts": max(tentativas_atuais, MAX_AUTH_ATTEMPTS),
                "conversation_ended": True,
                "end_reason": end_reason,
                "messages": [
                    ToolMessage(
                        content=json.dumps(payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name="autenticar_cliente",
                    )
                ],
            }
        )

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
            tool_name="autenticar_cliente",
            tool_call_id=tool_call_id,
            extra_payload={
                "erro_formato": False,
                "tentativas_usadas": tentativas_atuais,
                "tentativas_restantes": max(0, MAX_AUTH_ATTEMPTS - tentativas_atuais),
                "bloqueado": False,
                "cliente": None,
            },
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
