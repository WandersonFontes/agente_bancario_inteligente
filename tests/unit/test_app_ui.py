"""Testes da camada de apresentação Streamlit (saudação inicial e fluxo de mensagens no chat)."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import app

APP_PATH = Path(__file__).resolve().parents[2] / "app.py"


class TestStreamlitGreetingAndChat:
    """Valida o cabeçalho, a nova saudação inicial persistida e o envio de mensagem ao LangGraph."""

    def test_exibe_cabecalho_e_saudacao_inicial_com_quatro_servicos(self) -> None:
        at = AppTest.from_file(APP_PATH).run()
        assert not at.exception

        titles = [t.value for t in at.title]
        captions = [c.value for c in at.caption]
        assert "🏦 Banco Ágil — Atendimento Digital" in titles
        assert "Atendimento inteligente, simples e ágil." in captions

        ui_msgs = at.session_state["ui_messages"]
        assert len(ui_msgs) == 1
        assert ui_msgs[0]["role"] == "assistant"
        assert ui_msgs[0]["content"] == app.SAUDACAO_INICIAL
        assert "💳 Consultar seu limite de crédito;" in ui_msgs[0]["content"]
        assert "📈 Solicitar aumento de limite;" in ui_msgs[0]["content"]
        assert "👤 Atualizar seu perfil financeiro;" in ui_msgs[0]["content"]
        assert "💱 Consultar cotações de moedas estrangeiras em tempo real." in ui_msgs[0]["content"]
        assert "**O que você gostaria de fazer hoje?**" in ui_msgs[0]["content"]

    def test_envio_pelo_chat_input_preserva_saudacao_e_adiciona_resposta(self) -> None:
        fake_reply = {
            "resposta": "Com certeza! Para atualizar seu perfil financeiro, informe seu CPF e data de nascimento.",
            "state_snapshot": {
                "active_agent": "triagem",
                "is_authenticated": False,
                "auth_attempts": 0,
                "conversation_ended": False,
                "end_reason": None,
                "cliente": None,
                "last_handoff_reason": None,
                "pending_limit_request": None,
                "handoff_hops": 0,
            },
            "erro": None,
        }

        with patch("src.agents.graph.processar_mensagem_usuario", return_value=fake_reply) as mock_proc:
            at = AppTest.from_file(APP_PATH).run()
            assert not at.exception

            at.chat_input[0].set_value("Quero atualizar meu perfil financeiro").run()
            assert not at.exception

            mock_proc.assert_called_once()
            _, kwargs = mock_proc.call_args
            assert kwargs["texto_usuario"] == "Quero atualizar meu perfil financeiro"

            assert at.session_state["ui_messages"] == [
                {"role": "assistant", "content": app.SAUDACAO_INICIAL},
                {"role": "user", "content": "Quero atualizar meu perfil financeiro"},
                {"role": "assistant", "content": fake_reply["resposta"]},
            ]

