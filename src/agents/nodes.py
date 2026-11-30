"""Nós de execução do LangGraph para o Entry Router, os 4 agentes e os executores de tools."""

import inspect
import json
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END
from langgraph.types import Command
from pydantic import ValidationError as PydanticValidationError

from src.agents.llm_factory import invoke_chat_model_with_tools
from src.agents.prompts import (
    build_credit_system_prompt,
    build_exchange_system_prompt,
    build_interview_system_prompt,
    build_triage_system_prompt,
)
from src.agents.state import AgentState, AgentType
from src.config.logger import logger
from src.config.settings import Settings
from src.domain.models import ValidationError
from src.domain.score_calculator import normalizar_tem_dividas, normalizar_tipo_emprego
from src.domain.validators import parse_valor_monetario
from src.tools.common_tools import MAX_HANDOFF_HOPS, encerrar_atendimento, transferir_atendimento
from src.tools.credit_tools import consultar_limite_credito, solicitar_aumento_limite
from src.tools.exchange_tools import consultar_cotacao_moeda
from src.tools.interview_tools import processar_entrevista_score
from src.tools.triage_tools import autenticar_cliente

# Escopo estrito de ferramentas permitidas por agente
TRIAGE_TOOLS: list[BaseTool] = [
    autenticar_cliente,
    transferir_atendimento,
    encerrar_atendimento,
]

CREDIT_TOOLS: list[BaseTool] = [
    consultar_limite_credito,
    solicitar_aumento_limite,
    transferir_atendimento,
    encerrar_atendimento,
]

INTERVIEW_TOOLS: list[BaseTool] = [
    processar_entrevista_score,
    transferir_atendimento,
    encerrar_atendimento,
]

EXCHANGE_TOOLS: list[BaseTool] = [
    consultar_cotacao_moeda,
    transferir_atendimento,
    encerrar_atendimento,
]

AGENT_TOOLS_MAP: dict[AgentType, list[BaseTool]] = {
    "triagem": TRIAGE_TOOLS,
    "credito": CREDIT_TOOLS,
    "entrevista": INTERVIEW_TOOLS,
    "cambio": EXCHANGE_TOOLS,
}

AGENT_PROMPT_BUILDERS: dict[AgentType, Callable[[dict[str, Any]], str]] = {
    "triagem": build_triage_system_prompt,
    "credito": build_credit_system_prompt,
    "entrevista": build_interview_system_prompt,
    "cambio": build_exchange_system_prompt,
}

ALL_TOOLS_BY_NAME: dict[str, BaseTool] = {
    t.name: t
    for t in (
        autenticar_cliente,
        transferir_atendimento,
        encerrar_atendimento,
        consultar_limite_credito,
        solicitar_aumento_limite,
        processar_entrevista_score,
        consultar_cotacao_moeda,
    )
}

AgentDestinations = Literal[
    "agente_triagem",
    "agente_credito",
    "agente_entrevista",
    "agente_cambio",
    "__end__",
]
ToolNodeDestinations = Literal[
    "tools_triagem",
    "tools_credito",
    "tools_entrevista",
    "tools_cambio",
    "__end__",
]


def entry_router_node(state: AgentState) -> Command[AgentDestinations]:
    """
    Nó inicial despachante de cada turno do usuário:
    1. Reseta `handoff_hops = 0` para o novo turno.
    2. Se `conversation_ended == True`, finaliza imediatamente (`END`).
    3. Se `is_authenticated == False`, força sempre `agente_triagem` (Barreira de Autenticação).
    4. Caso contrário, encaminha diretamente para o nó correspondente a `state["active_agent"]`.
    """
    if state.get("conversation_ended", False):
        return Command(goto=END, update={"handoff_hops": 0})

    is_authenticated = bool(state.get("is_authenticated", False))
    if not is_authenticated:
        return Command(
            goto="agente_triagem",
            update={"active_agent": "triagem", "handoff_hops": 0},
        )

    active: AgentType = state.get("active_agent", "triagem")
    if active not in ("triagem", "credito", "entrevista", "cambio"):
        active = "triagem"

    return Command(
        goto=f"agente_{active}",  # type: ignore[arg-type]
        update={"active_agent": active, "handoff_hops": 0},
    )


_MONETARY_TOOL_FIELDS = {
    "novo_limite_solicitado",
    "valor_limite_pendente",
    "renda_mensal",
    "despesas_fixas",
}


def _coerce_raw_tool_args(raw_args: dict[str, Any]) -> dict[str, Any]:
    """
    Normaliza entradas textuais/numéricas comuns geradas por LLMs (ex.: 'R$ 4.500,00',
    'CLT', 'nao', 1.0) antes da validação estrita do schema Pydantic da ferramenta,
    permitindo manter o JSON Schema público das `@tool`s com tipos escalares puros (sem `anyOf`).
    """
    coerced = dict(raw_args)
    for key, val in list(coerced.items()):
        if val is None:
            continue
        if key in _MONETARY_TOOL_FIELDS and isinstance(val, (int, float, str)):
            coerced[key] = parse_valor_monetario(val)
        elif key == "tipo_emprego" and isinstance(val, str):
            coerced[key] = normalizar_tipo_emprego(val)
        elif key == "tem_dividas" and isinstance(val, (str, bool)):
            coerced[key] = normalizar_tem_dividas(val)
        elif key == "num_dependentes":
            if isinstance(val, bool):
                raise ValidationError("Número de dependentes inválido.")
            if isinstance(val, float) and val.is_integer():
                coerced[key] = int(val)
            elif isinstance(val, str) and val.strip().lstrip("-").isdigit():
                coerced[key] = int(val.strip())
    return coerced


def _validate_and_invoke_tool(
    tool_obj: BaseTool,
    tool_args: dict[str, Any],
    working_state: dict[str, Any],
    tool_call_id: str,
) -> Any:
    """
    Valida os argumentos fornecidos pelo LLM contra o schema Pydantic (`args_schema`)
    e a assinatura da ferramenta antes de invocá-la com `state` e `tool_call_id` injetados.
    """
    normalized_input = _coerce_raw_tool_args(tool_args)
    args_schema = getattr(tool_obj, "args_schema", None)
    validated_args = dict(normalized_input)
    if args_schema is not None and hasattr(args_schema, "model_validate"):
        schema_fields = getattr(args_schema, "model_fields", {})
        # Filtra campos injetados automaticamente pelo LangGraph caso ausentes em tool_args
        candidate_args = {k: v for k, v in normalized_input.items() if k in schema_fields}
        unexpected_keys = set(normalized_input) - set(schema_fields) - {"state", "tool_call_id"}
        if unexpected_keys:
            raise ValidationError(
                f"Argumentos inesperados para '{tool_obj.name}': {sorted(unexpected_keys)}."
            )
        validated_model = args_schema.model_validate(candidate_args)
        validated_args = {
            field_name: getattr(validated_model, field_name)
            for field_name in schema_fields
            if field_name in candidate_args or getattr(validated_model, field_name, None) is not None
        }

    func = getattr(tool_obj, "func", None)
    if func is not None:
        sig = inspect.signature(func)
        call_kwargs = dict(validated_args)
        if "state" in sig.parameters:
            call_kwargs["state"] = working_state
        if "tool_call_id" in sig.parameters:
            call_kwargs["tool_call_id"] = tool_call_id
        return func(**call_kwargs)

    return tool_obj.invoke(validated_args)


def _invoke_single_tool_call(
    tool_call: dict[str, Any],
    allowed_tools: dict[str, BaseTool],
    working_state: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """
    Executa uma única `tool_call` respeitando estritamente o escopo `allowed_tools`
    do agente atual, validando argumentos via Pydantic e retornando `(update_dict, target_goto)`.
    """
    tool_name = str(tool_call.get("name", ""))
    raw_args = tool_call.get("args")
    tool_args = dict(raw_args) if isinstance(raw_args, dict) else {}
    tool_call_id = str(tool_call.get("id", "") or f"call_{tool_name}")

    # Enforça estritamente o escopo de ferramentas autorizado para o agente atual
    tool_obj = allowed_tools.get(tool_name)
    if tool_obj is None:
        if tool_name in ALL_TOOLS_BY_NAME:
            err_payload = {
                "sucesso": False,
                "erro": "TOOL_FORA_DE_ESCOPO",
                "mensagem": (
                    f"A ferramenta '{tool_name}' não pertence ao escopo deste agente. "
                    "Se o cliente já estiver autenticado, utilize `transferir_atendimento`."
                ),
            }
            logger.warning(
                f"Bloqueada tentativa de execução fora de escopo para tool '{tool_name}'.",
                extra={"event": "tool_scope_violation", "details": {"tool": tool_name}},
            )
        else:
            err_payload = {
                "sucesso": False,
                "erro": "TOOL_NAO_ENCONTRADA",
                "mensagem": f"Ferramenta '{tool_name}' não existe ou não está disponível.",
            }
        return (
            {
                "messages": [
                    ToolMessage(
                        content=json.dumps(err_payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                ]
            },
            None,
        )

    try:
        raw_result = _validate_and_invoke_tool(
            tool_obj=tool_obj,
            tool_args=tool_args,
            working_state=working_state,
            tool_call_id=tool_call_id,
        )
    except (PydanticValidationError, ValidationError, TypeError, ValueError) as exc:
        err_payload = {
            "sucesso": False,
            "erro": "ARGUMENTOS_INVALIDOS",
            "mensagem": f"Argumentos inválidos ao chamar '{tool_name}': {exc}",
        }
        logger.warning(
            f"Erro de validação de argumentos na tool '{tool_name}': {exc}",
            extra={"event": "tool_invalid_args", "details": {"tool": tool_name, "error": str(exc)}},
        )
        return (
            {
                "messages": [
                    ToolMessage(
                        content=json.dumps(err_payload, ensure_ascii=False),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                ]
            },
            None,
        )

    if isinstance(raw_result, Command):
        cmd_update = dict(raw_result.update or {})
        cmd_goto = str(raw_result.goto) if raw_result.goto else None
        if "messages" not in cmd_update or not cmd_update["messages"]:
            cmd_update["messages"] = [
                ToolMessage(
                    content=json.dumps({"sucesso": True}, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ]
        return cmd_update, cmd_goto

    content_str = (
        json.dumps(raw_result, ensure_ascii=False) if not isinstance(raw_result, str) else raw_result
    )
    return (
        {
            "messages": [
                ToolMessage(
                    content=content_str,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ]
        },
        None,
    )


def execute_agent_tools(
    agent_type: AgentType,
    state: AgentState,
) -> Command[AgentDestinations]:
    """
    Executa sequencialmente todas as `tool_calls` da última `AIMessage` do agente:
    - Encerra deterministicamente (`goto=END`) sempre que `conversation_ended == True`
      (via `encerrar_atendimento` ou bloqueio automático na 3ª falha de autenticação).
    - No `agente_entrevista`, redireciona deterministicamente para `agente_credito`
      assim que `processar_entrevista_score` conclui com sucesso.
    """
    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None) or []

    allowed_map = {t.name: t for t in AGENT_TOOLS_MAP[agent_type]}
    working_state: dict[str, Any] = dict(state)
    accumulated_updates: dict[str, Any] = {}
    tool_messages: list[BaseMessage] = []
    target_goto: str | None = None
    called_end_tool = False
    interview_score_succeeded = False
    farewell_text = ""

    for tc in tool_calls:
        tc_name = tc.get("name")
        if tc_name == "encerrar_atendimento":
            called_end_tool = True
            args_dict = tc.get("args") or {}
            if isinstance(args_dict, dict):
                farewell_text = str(args_dict.get("mensagem_despedida", "")).strip()

        step_update, step_goto = _invoke_single_tool_call(tc, allowed_map, working_state)

        if tc_name == "processar_entrevista_score" and "cliente" in step_update:
            interview_score_succeeded = True

        for k, v in step_update.items():
            if k == "messages":
                tool_messages.extend(v)
            else:
                accumulated_updates[k] = v
                working_state[k] = v
        if step_goto:
            target_goto = step_goto

    # Encerramento determinístico para qualquer condição terminal (pedido do cliente ou 3ª falha auth)
    if bool(accumulated_updates.get("conversation_ended")):
        existing_ai_text = str(getattr(last_message, "content", "") or "").strip()
        if not existing_ai_text:
            if called_end_tool:
                final_farewell = (
                    farewell_text
                    or "Atendimento encerrado. O Banco Ágil agradece o seu contato! Até logo."
                )
            elif accumulated_updates.get("end_reason") == "max_tentativas_auth":
                final_farewell = (
                    "Não foi possível confirmar seus dados após 3 tentativas consecutivas. "
                    "Por segurança, encerramos este atendimento no momento. "
                    "O Banco Ágil agradece o seu contato!"
                )
            else:
                final_farewell = "Atendimento encerrado. O Banco Ágil agradece o seu contato! Até logo."
            tool_messages.append(AIMessage(content=final_farewell))
        accumulated_updates["messages"] = tool_messages
        return Command(
            goto=END,
            update=accumulated_updates,
        )

    # Redirecionamento determinístico pós-entrevista (entrevista -> credito)
    if agent_type == "entrevista" and interview_score_succeeded and target_goto is None:
        hops = int(working_state.get("handoff_hops", 0))
        if hops < MAX_HANDOFF_HOPS:
            target_goto = "agente_credito"
            accumulated_updates["active_agent"] = "credito"
            accumulated_updates["last_handoff_reason"] = "retorno_entrevista"
            accumulated_updates["handoff_hops"] = hops + 1
            logger.info(
                "Redirecionamento determinístico automático pós-entrevista para agente_credito.",
                extra={"event": "handoff_auto_post_interview", "active_agent": "credito"},
            )

    accumulated_updates["messages"] = tool_messages
    working_state["messages"] = list(messages) + tool_messages

    next_node = target_goto if target_goto else f"agente_{agent_type}"
    return Command(
        goto=next_node,  # type: ignore[arg-type]
        update=accumulated_updates,
    )


def build_tools_node(
    agent_type: AgentType,
) -> Callable[[AgentState], Command[AgentDestinations]]:
    """Cria função nomeada e tipada de execução de ferramentas para o `StateGraph`."""

    def _tools_node(state: AgentState) -> Command[AgentDestinations]:
        return execute_agent_tools(agent_type, state)

    _tools_node.__name__ = f"tools_{agent_type}"
    return _tools_node


def build_agent_node(
    agent_type: AgentType,
    llm: BaseChatModel | None = None,
    custom_settings: Settings | None = None,
) -> Callable[[AgentState], Command[ToolNodeDestinations]]:
    """
    Cria a função de nó do LangGraph para um dos 4 agentes ('triagem', 'credito', 'entrevista', 'cambio').
    """
    tools = AGENT_TOOLS_MAP[agent_type]
    prompt_builder = AGENT_PROMPT_BUILDERS[agent_type]
    tools_node_name = f"tools_{agent_type}"

    def _agent_node(state: AgentState) -> Command[ToolNodeDestinations]:
        system_prompt = prompt_builder(dict(state))
        history = list(state.get("messages", []))
        full_messages: list[BaseMessage] = [SystemMessage(content=system_prompt), *history]

        logger.info(
            f"Executando nó agente_{agent_type}.",
            extra={"event": "agent_node_invoke", "active_agent": agent_type},
        )

        if llm is not None:
            response = llm.bind_tools(tools).invoke(full_messages)
        else:
            response = invoke_chat_model_with_tools(
                tools=tools,
                messages=full_messages,
                custom_settings=custom_settings,
            )

        if not isinstance(response, AIMessage):
            response = AIMessage(content=str(getattr(response, "content", response)))

        has_tool_calls = bool(getattr(response, "tool_calls", None))
        next_step = tools_node_name if has_tool_calls else END

        return Command(
            goto=next_step,  # type: ignore[arg-type]
            update={
                "active_agent": agent_type,
                "messages": [response],
            },
        )

    _agent_node.__name__ = f"agente_{agent_type}"
    return _agent_node
