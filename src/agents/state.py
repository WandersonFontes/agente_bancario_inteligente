"""Definição do esquema de estado compartilhado do grafo de agentes (AgentState)."""

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

AgentType = Literal["triagem", "credito", "entrevista", "cambio"]


class ClienteAutenticado(TypedDict):
    """Representação serializável do cliente autenticado armazenada no AgentState."""

    cpf: str
    nome: str
    data_nascimento: str
    score_atual: int
    limite_atual: float


class AgentState(TypedDict):
    """
    Estado global da sessão conversacional no LangGraph.

    Atributos:
        messages: Histórico completo de mensagens (HumanMessage, AIMessage, ToolMessage).
        active_agent: Agente que detém o controle atual ('triagem', 'credito', 'entrevista', 'cambio').
        is_authenticated: Flag indicando se o cliente já foi autenticado com CPF e data de nascimento.
        auth_attempts: Contador de falhas semânticas de autenticação (máximo 3).
        conversation_ended: Indica se o atendimento foi finalizado (bloqueia input na UI).
        end_reason: Motivo técnico/negócio do encerramento.
        cliente: Dados do cliente autenticado na sessão atual.
        last_handoff_reason: Contexto do último redirecionamento implícito entre agentes.
        pending_limit_request: Valor de aumento de limite pleiteado pendente de reanálise pós-entrevista.
        handoff_hops: Contador de redirecionamentos intra-turno para prevenção de loops infinitos.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: AgentType
    is_authenticated: bool
    auth_attempts: int
    conversation_ended: bool
    end_reason: str | None
    cliente: ClienteAutenticado | dict[str, Any] | None
    last_handoff_reason: str | None
    pending_limit_request: float | None
    handoff_hops: int


def create_initial_state() -> AgentState:
    """Cria um dicionário com os valores iniciais padrão do AgentState para uma nova sessão."""
    return {
        "messages": [],
        "active_agent": "triagem",
        "is_authenticated": False,
        "auth_attempts": 0,
        "conversation_ended": False,
        "end_reason": None,
        "cliente": None,
        "last_handoff_reason": None,
        "pending_limit_request": None,
        "handoff_hops": 0,
    }
