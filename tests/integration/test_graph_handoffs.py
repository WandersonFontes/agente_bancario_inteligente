"""Testes de integração do StateGraph multiagente, handoffs intra-turno e llm_factory."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import Field

from src.agents.graph import build_graph, obter_snapshot_estado, processar_mensagem_usuario
from src.agents.llm_factory import LLMConfigurationError, create_chat_model
from src.agents.prompts import (
    build_credit_system_prompt,
    build_exchange_system_prompt,
    build_interview_system_prompt,
    build_triage_system_prompt,
)
from src.config import settings as settings_module
from src.config.settings import Settings
from src.infrastructure.csv_repository import CSVRepository


class ScriptedToolChatModel(BaseChatModel):
    """
    Fake ChatModel determinístico com suporte a `bind_tools` para testar o grafo
    LangGraph sem depender de chamadas de rede ou chaves de API externas.
    """

    responses: list[AIMessage]
    call_index: int = 0
    bound_tool_names: list[list[str]] = Field(default_factory=list)
    seen_system_prompts: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-chat-model"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        tool_names = [getattr(t, "name", str(t)) for t in tools]
        self.bound_tool_names.append(tool_names)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if messages and hasattr(messages[0], "content"):
            self.seen_system_prompts.append(str(messages[0].content))

        if self.call_index >= len(self.responses):
            msg = AIMessage(content="Resposta padrão de fallback do mock.")
        else:
            msg = self.responses[self.call_index]
            self.call_index += 1

        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture(autouse=True)
def patch_settings_data_dir(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Aponta o settings.data_dir para os CSVs temporários durante cada teste."""
    monkeypatch.setattr(settings_module.settings, "data_dir", temp_data_dir)


class TestLLMFactoryAndPrompts:
    def test_llm_factory_levanta_erro_claro_quando_api_key_vazia(self) -> None:
        cfg_gemini = Settings(llm_provider="gemini", google_api_key="")
        with pytest.raises(LLMConfigurationError, match="GOOGLE_API_KEY"):
            create_chat_model(cfg_gemini)

        cfg_groq = Settings(llm_provider="groq", groq_api_key="")
        with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
            create_chat_model(cfg_groq)

        cfg_openai = Settings(llm_provider="openai", openai_api_key="")
        with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
            create_chat_model(cfg_openai)

    def test_llm_factory_instancia_provedores_com_chaves_configuradas(self) -> None:
        m_gemini = create_chat_model(
            Settings(llm_provider="gemini", google_api_key="test-key-123")
        )
        assert m_gemini is not None

        m_groq = create_chat_model(
            Settings(llm_provider="groq", groq_api_key="gsk_test_123")
        )
        assert m_groq is not None

        m_openai = create_chat_model(
            Settings(llm_provider="openai", openai_api_key="sk-test-123")
        )
        assert m_openai is not None

    def test_system_prompts_injetam_contexto_sem_expor_score_bruto_em_credito(self) -> None:
        state_exemplo = {
            "is_authenticated": True,
            "auth_attempts": 0,
            "cliente": {
                "cpf": "12345678901",
                "nome": "Ana Beatriz Souza",
                "data_nascimento": "1990-05-15",
                "score_atual": 420,
                "limite_atual": 2000.00,
            },
            "pending_limit_request": 4500.00,
            "last_handoff_reason": "retorno_entrevista",
        }
        p_triage = build_triage_system_prompt(state_exemplo)
        p_credit = build_credit_system_prompt(state_exemplo)
        p_interview = build_interview_system_prompt(state_exemplo)
        p_exchange = build_exchange_system_prompt(state_exemplo)

        assert "Ana Beatriz Souza" in p_triage
        assert "Ana Beatriz Souza" in p_credit
        assert "R$ 2.000,00" in p_credit
        assert "R$ 4.500,00" in p_credit
        assert "retorno_entrevista" in p_credit
        # O score numérico 420 não deve ser injetado no prompt do Agente de Crédito
        assert "420" not in p_credit
        assert "UMA pergunta por vez" in p_interview
        assert "consultar_cotacao_moeda" in p_exchange


class TestGraphHandoffsAndRouting:
    def test_handoff_intra_turno_triagem_para_credito_e_persistencia_de_agente_ativo(
        self, temp_data_dir: Path
    ) -> None:
        """
        Valida:
        1. No Turno 1, o usuário envia CPF, data de nascimento e pede aumento para R$ 4.500,00.
           - O Agente de Triagem autentica Ana Beatriz e chama `transferir_atendimento(destino="credito")`.
           - No MESMO turno, o Agente de Crédito assume, chama `solicitar_aumento_limite(4500.0)`
             (que é rejeitado pois score=420 tem teto 2500) e devolve uma ÚNICA resposta final
             ao usuário oferecendo a entrevista financeira.
        2. No Turno 2, o usuário responde "Sim, quero fazer a atualização".
           - O `entry_router` roteia DIRETAMENTE para `agente_credito` (sem passar por `agente_triagem`).
        """
        scripted_responses = [
            # Turno 1 - Passo 1 (Agente de Triagem): chama autenticar_cliente
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_t1_auth",
                        "name": "autenticar_cliente",
                        "args": {
                            "cpf_bruto": "123.456.789-01",
                            "data_nascimento_bruta": "15/05/1990",
                        },
                    }
                ],
            ),
            # Turno 1 - Passo 2 (Agente de Triagem): após autenticar, transfere para crédito
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_t1_handoff",
                        "name": "transferir_atendimento",
                        "args": {
                            "destino": "credito",
                            "contexto_resumo": "Cliente solicitou aumento de limite para 4500",
                            "valor_limite_pendente": 4500.0,
                        },
                    }
                ],
            ),
            # Turno 1 - Passo 3 (Agente de Crédito assume no MESMO turno!): chama solicitar_aumento_limite
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_t1_req_lim",
                        "name": "solicitar_aumento_limite",
                        "args": {"novo_limite_solicitado": 4500.0},
                    }
                ],
            ),
            # Turno 1 - Passo 4 (Agente de Crédito): formula a resposta final única para o usuário
            AIMessage(
                content=(
                    "Olá, Ana! Verifiquei sua solicitação de aumento para R$ 4.500,00, mas no momento "
                    "ela não pôde ser aprovada com seu perfil atual. Gostaria de fazer uma rápida "
                    "atualização financeira aqui mesmo para reavaliarmos seu limite?"
                )
            ),
            # Turno 2 - Passo 1 (Entry Router vai direto para Agente de Crédito!): consulta limite
            AIMessage(
                content="Perfeito! Seu limite atual permanece R$ 2.000,00 enquanto iniciamos."
            ),
        ]

        fake_llm = ScriptedToolChatModel(responses=scripted_responses)
        graph = build_graph(llm=fake_llm)
        thread_id = "sessao-teste-handoff-1"

        # Executa Turno 1
        out1 = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="Oi, meu CPF é 123.456.789-01, nasci em 15/05/1990 e quero aumentar meu limite para 4500.",
        )

        assert out1["erro"] is None
        assert "R$ 4.500,00" in out1["resposta"]
        assert "atualização financeira" in out1["resposta"]

        snap1 = out1["state_snapshot"]
        assert snap1["is_authenticated"] is True
        assert snap1["active_agent"] == "credito"
        assert snap1["pending_limit_request"] == 4500.0

        # Verifica no CSV que a solicitação rejeitada foi persistida
        repo = CSVRepository(data_dir=temp_data_dir)
        sols = repo.listar_solicitacoes("12345678901")
        assert len(sols) == 1
        assert sols[0].status_pedido == "rejeitado"

        # Executa Turno 2 e verifica que o Entry Router foi direto para o Agente de Crédito
        calls_before_t2 = len(fake_llm.bound_tool_names)
        out2 = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="Qual meu limite atual mesmo?",
        )
        assert out2["erro"] is None
        assert "R$ 2.000,00" in out2["resposta"]
        # As tools vinculadas na chamada do Turno 2 devem ser exclusivamente as de Crédito
        tools_bound_in_t2 = fake_llm.bound_tool_names[calls_before_t2]
        assert "consultar_limite_credito" in tools_bound_in_t2
        assert "solicitar_aumento_limite" in tools_bound_in_t2
        assert "autenticar_cliente" not in tools_bound_in_t2

    def test_handoff_intra_turno_entrevista_para_credito_com_reanalise_e_aprovacao(
        self, temp_data_dir: Path
    ) -> None:
        """
        Valida o handoff automático `entrevista -> credito` no mesmo turno após o cliente
        responder a última pergunta da entrevista financeira:
        1. `agente_entrevista` chama `processar_entrevista_score` (score sobe de 420 para 600).
        2. `agente_entrevista` chama `transferir_atendimento(destino="credito", contexto_resumo="retorno_entrevista")`.
        3. No mesmo turno, `agente_credito` assume, chama `solicitar_aumento_limite(4500.0)`
           (que agora é APROVADO!) e responde ao cliente parabenizando pelo novo limite.
        """
        scripted_responses = [
            # Turno 1: Autentica e já vai para entrevista com pending_limit_request=4500.0
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_auth",
                        "name": "autenticar_cliente",
                        "args": {
                            "cpf_bruto": "12345678901",
                            "data_nascimento_bruta": "1990-05-15",
                        },
                    },
                    {
                        "id": "call_go_interview",
                        "name": "transferir_atendimento",
                        "args": {
                            "destino": "entrevista",
                            "contexto_resumo": "Iniciar entrevista financeira",
                            "valor_limite_pendente": 4500.0,
                        },
                    },
                ],
            ),
            AIMessage(
                content="Vamos atualizar seus dados! Para começar, qual é a sua renda mensal?"
            ),
            # Turno 2 (já em agente_entrevista): cliente fornece os dados finais -> calcula score e transfere para crédito
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_score",
                        "name": "processar_entrevista_score",
                        "args": {
                            "renda_mensal": 8000.0,
                            "tipo_emprego": "formal",
                            "despesas_fixas": 2000.0,
                            "num_dependentes": 1,
                            "tem_dividas": "não",
                        },
                    },
                    {
                        "id": "call_return_credit",
                        "name": "transferir_atendimento",
                        "args": {
                            "destino": "credito",
                            "contexto_resumo": "retorno_entrevista",
                        },
                    },
                ],
            ),
            # Ainda no Turno 2 (agente_credito assume!): reavalia os R$ 4.500,00 pendentes
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_reapprove",
                        "name": "solicitar_aumento_limite",
                        "args": {"novo_limite_solicitado": 4500.0},
                    }
                ],
            ),
            # Resposta final única do Turno 2 entregue ao usuário
            AIMessage(
                content=(
                    "Ótima notícia, Ana! Atualizei seu perfil financeiro e seu novo limite de "
                    "R$ 4.500,00 foi aprovado e já está disponível para uso!"
                )
            ),
        ]

        fake_llm = ScriptedToolChatModel(responses=scripted_responses)
        graph = build_graph(llm=fake_llm)
        thread_id = "sessao-teste-entrevista-credito"

        # Turno 1: Autentica e inicia entrevista
        t1 = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="CPF 12345678901, nasc 15/05/1990, quero fazer a entrevista para limite de 4500.",
        )
        assert t1["state_snapshot"]["active_agent"] == "entrevista"
        assert t1["state_snapshot"]["pending_limit_request"] == 4500.0

        # Turno 2: Conclui entrevista -> handoff invisível -> aprova crédito no mesmo turno
        t2 = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="Ganho R$ 8000 CLT, despesas de R$ 2000, 1 dependente e não tenho dívidas.",
        )
        assert t2["erro"] is None
        assert "R$ 4.500,00 foi aprovado" in t2["resposta"]

        snap2 = t2["state_snapshot"]
        assert snap2["active_agent"] == "credito"
        assert snap2["cliente"]["score_atual"] == 600
        assert snap2["cliente"]["limite_atual"] == 4500.00
        assert snap2["pending_limit_request"] is None

        # Confirma persistência em clientes.csv
        repo = CSVRepository(data_dir=temp_data_dir)
        ana = repo.buscar_cliente("12345678901")
        assert ana is not None
        assert ana.score == 600
        assert ana.limite_atual == 4500.00

    def test_encerramento_imediato_quando_encerrar_atendimento_eh_acionado(self) -> None:
        """
        Valida que quando qualquer agente chama `encerrar_atendimento`, o grafo marca
        `conversation_ended = True`, retorna a mensagem de despedida e finaliza imediatamente (`END`),
        sem invocar passos adicionais de LLM.
        """
        scripted_responses = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_end_now",
                        "name": "encerrar_atendimento",
                        "args": {
                            "motivo": "solicitacao_cliente",
                            "mensagem_despedida": "Foi um prazer atender você no Banco Ágil! Até a próxima.",
                        },
                    }
                ],
            ),
        ]

        fake_llm = ScriptedToolChatModel(responses=scripted_responses)
        graph = build_graph(llm=fake_llm)
        thread_id = "sessao-teste-encerramento"

        out = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="Quero encerrar o atendimento, obrigado!",
        )

        assert out["erro"] is None
        assert "Foi um prazer atender você no Banco Ágil" in out["resposta"]
        assert out["state_snapshot"]["conversation_ended"] is True
        assert out["state_snapshot"]["end_reason"] == "solicitacao_cliente"
        # O modelo foi chamado apenas 1 vez (encerrou imediatamente após a tool)
        assert fake_llm.call_index == 1

        # Se uma nova mensagem for enviada após conversation_ended=True, o entry_router vai direto para END
        out_after = processar_mensagem_usuario(
            graph,
            thread_id=thread_id,
            texto_usuario="Ainda está aí?",
        )
        assert out_after["state_snapshot"]["conversation_ended"] is True
        assert fake_llm.call_index == 1
        assert obter_snapshot_estado(graph, thread_id)["conversation_ended"] is True
