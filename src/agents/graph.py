"""Construção e compilação do StateGraph multiagente com MemorySaver e helper de execução."""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.agents.llm_factory import LLMConfigurationError
from src.agents.nodes import build_agent_node, entry_router_node, execute_agent_tools
from src.agents.state import AgentState, create_initial_state
from src.config.logger import logger

DEFAULT_RECURSION_LIMIT = 15


def _extract_text_content(content: Any) -> str:
    """Extrai texto limpo de `AIMessage.content` (suporta string ou lista de blocos do Gemini)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_last_assistant_reply(messages: list[BaseMessage]) -> str:
    """
    Percorre as mensagens do turno atual de trás para frente e retorna o texto
    da última `AIMessage` destinada ao usuário final.
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            texto = _extract_text_content(msg.content)
            if texto:
                return texto
        elif isinstance(msg, HumanMessage):
            break
    return "Atendimento concluído. Como posso ajudar?"


def build_graph(
    llm: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """
    Constrói e compila o `StateGraph` do Banco Ágil com os 4 agentes especializados,
    roteador de entrada por agente ativo e nós de ferramentas capazes de realizar
    handoffs implícitos no mesmo turno via `Command(goto=...)`.

    Args:
        llm: Instância opcional de `BaseChatModel` (útil para injeção de mocks em testes).
             Se `None`, instancia dinamicamente via `llm_factory.create_chat_model()`.
        checkpointer: Checkpointer do LangGraph. Se `None`, utiliza `MemorySaver()`.
    """
    workflow = StateGraph(AgentState)

    # 1. Roteador de entrada do turno
    workflow.add_node("entry_router", entry_router_node)

    # 2. Nós dos 4 agentes
    workflow.add_node("agente_triagem", build_agent_node("triagem", llm=llm))
    workflow.add_node("agente_credito", build_agent_node("credito", llm=llm))
    workflow.add_node("agente_entrevista", build_agent_node("entrevista", llm=llm))
    workflow.add_node("agente_cambio", build_agent_node("cambio", llm=llm))

    # 3. Nós executores de ferramentas de cada agente
    workflow.add_node("tools_triagem", lambda s: execute_agent_tools("triagem", s))
    workflow.add_node("tools_credito", lambda s: execute_agent_tools("credito", s))
    workflow.add_node("tools_entrevista", lambda s: execute_agent_tools("entrevista", s))
    workflow.add_node("tools_cambio", lambda s: execute_agent_tools("cambio", s))

    # 4. Ponto de entrada sempre passa pelo entry_router
    workflow.add_edge(START, "entry_router")

    saver = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=saver)


def obter_snapshot_estado(graph: CompiledStateGraph, thread_id: str) -> dict[str, Any]:
    """Retorna um snapshot seguro dos metadados da sessão para exibição/inspeção."""
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state_snap = graph.get_state(config)
        values = dict(state_snap.values) if state_snap and state_snap.values else {}
    except (ValueError, KeyError, RuntimeError, TypeError):
        values = {}

    base = create_initial_state()
    base.update(values)
    return {
        "active_agent": base.get("active_agent", "triagem"),
        "is_authenticated": bool(base.get("is_authenticated", False)),
        "auth_attempts": int(base.get("auth_attempts", 0)),
        "conversation_ended": bool(base.get("conversation_ended", False)),
        "end_reason": base.get("end_reason"),
        "cliente": base.get("cliente"),
        "last_handoff_reason": base.get("last_handoff_reason"),
        "pending_limit_request": base.get("pending_limit_request"),
        "handoff_hops": int(base.get("handoff_hops", 0)),
    }


def processar_mensagem_usuario(
    graph: CompiledStateGraph,
    thread_id: str,
    texto_usuario: str,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
) -> dict[str, Any]:
    """
    Envia uma mensagem do usuário para o grafo compilado, gerencia a sessão via `thread_id`,
    captura exceções de API/timeout graciosamente e retorna apenas a resposta textual final
    junto com o snapshot atualizado do estado.

    Returns:
        `{"resposta": str, "state_snapshot": dict, "erro": str | None}`
    """
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
    }

    # Verifica se é o primeiro turno desta thread para inicializar os campos padrão do estado
    try:
        existing = graph.get_state(config)
        has_existing_state = bool(existing and existing.values)
    except (ValueError, KeyError, RuntimeError, TypeError):
        has_existing_state = False

    if not has_existing_state:
        input_payload: dict[str, Any] = dict(create_initial_state())
        input_payload["messages"] = [HumanMessage(content=texto_usuario)]
    else:
        input_payload = {"messages": [HumanMessage(content=texto_usuario)]}

    try:
        final_state = graph.invoke(input_payload, config=config)
        messages: list[BaseMessage] = list(final_state.get("messages", []))
        resposta = _extract_last_assistant_reply(messages)
        snapshot = obter_snapshot_estado(graph, thread_id)
        return {
            "resposta": resposta,
            "state_snapshot": snapshot,
            "erro": None,
        }
    except LLMConfigurationError as exc:
        logger.error(
            f"Erro de configuração de LLM na thread {thread_id}: {exc}",
            extra={"thread_id": thread_id, "event": "llm_config_error"},
        )
        return {
            "resposta": (
                "Não foi possível conectar ao assistente inteligente pois a chave de API do modelo "
                f"não está configurada ({exc}). Verifique seu arquivo `.env`."
            ),
            "state_snapshot": obter_snapshot_estado(graph, thread_id),
            "erro": "ERR_LLM_CONFIG",
        }
    except Exception as exc:  # noqa: BLE001
        logger.error(
            f"Erro durante execução do grafo na thread {thread_id}: {exc}",
            extra={"thread_id": thread_id, "event": "graph_execution_error"},
            exc_info=True,
        )
        return {
            "resposta": (
                "Nosso assistente demorou mais que o esperado ou enfrentou uma instabilidade "
                "momentânea ao processar sua solicitação. Por favor, envie sua última mensagem novamente."
            ),
            "state_snapshot": obter_snapshot_estado(graph, thread_id),
            "erro": "ERR_LLM_TIMEOUT_RATE",
        }
