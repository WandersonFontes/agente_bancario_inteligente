"""Nós de execução do LangGraph para o Entry Router, os 4 agentes e o executor de tools."""

import json
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END
from langgraph.types import Command

from src.agents.llm_factory import create_chat_model
from src.agents.prompts import (
    build_credit_system_prompt,
    build_exchange_system_prompt,
    build_interview_system_prompt,
    build_triage_system_prompt,
)
from src.agents.state import AgentState, AgentType
from src.config.logger import logger
from src.config.settings import settings
from src.tools.common_tools import encerrar_atendimento, transferir_atendimento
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


def entry_router_node(
    state: AgentState,
) -> Command[Literal["agente_triagem", "agente_credito", "agente_entrevista", "agente_cambio", "__end__"]]:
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


def _invoke_Single_tool_call(
    tool_call: dict[str, Any],
    allowed_tools: dict[str, BaseTool],
    working_state: dict[str, Any],
) -> tuple[dict[str, Any], str | None]:
    """
    Executa uma única tool_call injetando `state` e `tool_call_id` quando suportado,
    retornando `(update_dict, target_goto)`.
    """
    tool_name = str(tool_call.get("name", ""))
    tool_args = dict(tool_call.get("args", {}) or {})
    tool_call_id = str(tool_call.get("id", "") or f"call_{tool_name}")

    tool_obj = allowed_tools.get(tool_name) or ALL_TOOLS_BY_NAME.get(tool_name)
    if tool_obj is None:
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

    # Verifica na assinatura da função subjacente se aceita 'state' e/or 'tool_call_id'
    func = getattr(tool_obj, "func", None)
    if func is not None:
        import inspect

        sig = inspect.signature(func)
        call_kwargs = dict(tool_args)
        if "state" in sig.parameters:
            call_kwargs["state"] = working_state
        if "tool_call_id" in sig.parameters:
            call_kwargs["tool_call_id"] = tool_call_id
        raw_result = func(**call_kwargs)
    else:
        raw_result = tool_obj.invoke(tool_args)

    if isinstance(raw_result, Command):
        cmd_update = dict(raw_result.update or {})
        cmd_goto = str(raw_result.goto) if raw_result.goto else None
        # Garante que há um ToolMessage válido
        if "messages" not in cmd_update or not cmd_update["messages"]:
            cmd_update["messages"] = [
                ToolMessage(
                    content=json.dumps({"sucesso": True}, ensure_ascii=False),
                    tool_call_id=tool_call_id,
                    name=tool_name,
                )
            ]
        return cmd_update, cmd_goto

    # Quando a tool retorna dict/str comum (ex.: consultar_cotacao_moeda)
    content_str = (
        json.dumps(raw_result, ensure_ascii=False)
        if not isinstance(raw_result, str)
        else raw_result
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
) -> Command[Literal["agente_triagem", "agente_credito", "agente_entrevista", "agente_cambio", "__end__"]]:
    """
    Executa sequencialmente todas as `tool_calls` da última `AIMessage` do agente,
    acumulando atualizações de estado e desviando imediatamente para o agente de destino
    caso alguma tool emita `Command(goto="agente_X")`, ou para `END` quando
    `encerrar_atendimento` é acionado.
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
    farewell_text = ""

    for tc in tool_calls:
        if tc.get("name") == "encerrar_atendimento":
            called_end_tool = True
            args_dict = tc.get("args") or {}
            if isinstance(args_dict, dict):
                farewell_text = str(args_dict.get("mensagem_despedida", "")).strip()

        step_update, step_goto = _invoke_Single_tool_call(tc, allowed_map, working_state)
        for k, v in step_update.items():
            if k == "messages":
                tool_messages.extend(v)
            else:
                accumulated_updates[k] = v
                working_state[k] = v
        if step_goto:
            target_goto = step_goto

    if called_end_tool and accumulated_updates.get("conversation_ended"):
        existing_ai_text = str(getattr(last_message, "content", "") or "").strip()
        if not existing_ai_text:
            final_farewell = (
                farewell_text
                or "Atendimento encerrado. O Banco Ágil agradece o seu contato! Até logo."
            )
            tool_messages.append(AIMessage(content=final_farewell))
        accumulated_updates["messages"] = tool_messages
        return Command(
            goto=END,
            update=accumulated_updates,
        )

    accumulated_updates["messages"] = tool_messages
    working_state["messages"] = list(messages) + tool_messages

    next_node = target_goto if target_goto else f"agente_{agent_type}"
    return Command(
        goto=next_node,  # type: ignore[arg-type]
        update=accumulated_updates,
    )


def build_agent_node(
    agent_type: AgentType,
    llm: BaseChatModel | None = None,
) -> Callable[[AgentState], Command[Literal["tools_triagem", "tools_credito", "tools_entrevista", "tools_cambio", "__end__"]]]:
    """
    Cria a função de nó do LangGraph para um dos 4 agentes ('triagem', 'credito', 'entrevista', 'cambio').

    Comportamento:
    - Monta o System Prompt dinâmico com base no estado atual.
    - Vincula (`bind_tools`) exclusivamente as ferramentas autorizadas para este agente.
    - Se a resposta do modelo contiver `tool_calls`, roteia para `tools_{agent_type}`.
    - Caso contrário, entrega a resposta final ao usuário e finaliza o turno (`END`).
    """
    tools = AGENT_TOOLS_MAP[agent_type]
    prompt_builder = AGENT_PROMPT_BUILDERS[agent_type]
    tools_node_name = f"tools_{agent_type}"

    def _agent_node(
        state: AgentState,
    ) -> Command[Literal["tools_triagem", "tools_credito", "tools_entrevista", "tools_cambio", "__end__"]]:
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
            try:
                primary_model = create_chat_model()
                response = primary_model.bind_tools(tools).invoke(full_messages)
            except Exception as primary_exc:
                if settings.llm_provider.strip().lower() != "gemini":
                    raise
                # Fallback automático entre modelos Gemini Flash caso o modelo primário sofra 503/404
                fallback_models = [
                    "gemini-3.5-flash-lite",
                    "gemini-3.1-flash-lite",
                    "gemini-3.8-flash",
                    "gemini-3.5-flash",
                ]
                response = None
                last_exc: Exception = primary_exc
                for fb_name in fallback_models:
                    if fb_name == settings.llm_model:
                        continue
                    try:
                        logger.warning(
                            f"Modelo {settings.llm_model} indisponível ({primary_exc}); tentando fallback {fb_name}."
                        )
                        fb_settings = settings.model_copy(update={"llm_model": fb_name})
                        fb_model = create_chat_model(custom_settings=fb_settings, max_retries=1)
                        response = fb_model.bind_tools(tools).invoke(full_messages)
                        break
                    except Exception as fb_exc:  # noqa: BLE001
                        last_exc = fb_exc
                if response is None:
                    raise last_exc from primary_exc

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
