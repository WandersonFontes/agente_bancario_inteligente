"""Testes de integração para o fluxo completo das tools com InjectedState e Command."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from filelock import Timeout
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from src.agents.state import AgentState, create_initial_state
from src.config import settings as settings_module
from src.infrastructure.csv_repository import CSVRepository
from src.tools.common_tools import encerrar_atendimento, transferir_atendimento
from src.tools.credit_tools import consultar_limite_credito, solicitar_aumento_limite
from src.tools.exchange_tools import consultar_cotacao_moeda, get_exchange_client
from src.tools.interview_tools import processar_entrevista_score
from src.tools.triage_tools import autenticar_cliente


def _apply_command(state: AgentState, cmd: Command) -> tuple[AgentState, dict[str, Any]]:
    """
    Aplica o dicionário `cmd.update` ao `AgentState` em memória (simulando o reducer do LangGraph)
    e extrai o payload JSON da `ToolMessage` gerada.
    """
    assert isinstance(cmd, Command)
    assert cmd.update is not None
    assert "messages" in cmd.update
    assert len(cmd.update["messages"]) == 1

    tool_msg = cmd.update["messages"][0]
    assert isinstance(tool_msg, ToolMessage)
    assert tool_msg.tool_call_id != ""

    new_state = dict(state)
    for k, v in cmd.update.items():
        if k == "messages":
            new_state["messages"] = list(state.get("messages", [])) + list(v)
        else:
            new_state[k] = v

    payload = json.loads(str(tool_msg.content))
    return new_state, payload  # type: ignore[return-value]


@pytest.fixture(autouse=True)
def patch_settings_data_dir(temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Direciona todas as tools para utilizarem o diretório CSV temporário do teste."""
    monkeypatch.setattr(settings_module.settings, "data_dir", temp_data_dir)


class TestAuthAndTriageToolsWorkflow:
    def test_erro_de_formato_nao_consome_tentativa_e_3_falhas_bloqueiam_sessao(self) -> None:
        state = create_initial_state()

        # 1. Erro de formato (CPF com 8 dígitos): NÃO deve incrementar auth_attempts
        cmd_fmt1 = autenticar_cliente.func(
            cpf_bruto="12345678",
            data_nascimento_bruta="15/05/1990",
            state=state,
            tool_call_id="call_fmt_1",
        )
        state, res_fmt1 = _apply_command(state, cmd_fmt1)
        assert res_fmt1["sucesso"] is False
        assert res_fmt1["erro_formato"] is True
        assert state["auth_attempts"] == 0
        assert state["is_authenticated"] is False
        assert state["conversation_ended"] is False

        # 2. Erro de formato na data (31/02/1990): NÃO deve incrementar auth_attempts
        cmd_fmt2 = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="31/02/1990",
            state=state,
            tool_call_id="call_fmt_2",
        )
        state, res_fmt2 = _apply_command(state, cmd_fmt2)
        assert res_fmt2["erro_formato"] is True
        assert state["auth_attempts"] == 0

        # 3. 1ª falha de credencial (data errada para Ana Beatriz)
        cmd_err1 = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="15/05/1991",
            state=state,
            tool_call_id="call_err_1",
        )
        state, res_err1 = _apply_command(state, cmd_err1)
        assert res_err1["sucesso"] is False
        assert res_err1["erro_formato"] is False
        assert res_err1["tentativas_usadas"] == 1
        assert res_err1["tentativas_restantes"] == 2
        assert res_err1["bloqueado"] is False
        assert state["auth_attempts"] == 1
        assert state["conversation_ended"] is False

        # 4. 2ª falha de credencial
        cmd_err2 = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="15/05/1992",
            state=state,
            tool_call_id="call_err_2",
        )
        state, res_err2 = _apply_command(state, cmd_err2)
        assert res_err2["tentativas_usadas"] == 2
        assert res_err2["tentativas_restantes"] == 1
        assert res_err2["bloqueado"] is False
        assert state["auth_attempts"] == 2
        assert state["conversation_ended"] is False

        # 5. 3ª falha de credencial -> bloqueia imediatamente a conversa
        cmd_err3 = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="15/05/1993",
            state=state,
            tool_call_id="call_err_3",
        )
        state, res_err3 = _apply_command(state, cmd_err3)
        assert res_err3["sucesso"] is False
        assert res_err3["tentativas_usadas"] == 3
        assert res_err3["tentativas_restantes"] == 0
        assert res_err3["bloqueado"] is True
        assert state["auth_attempts"] == 3
        assert state["is_authenticated"] is False
        assert state["conversation_ended"] is True
        assert state["end_reason"] == "max_tentativas_auth"

        # 6. 4ª tentativa mesmo com dados válidos deve continuar bloqueada pela guarda determinística
        cmd_err4 = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="15/05/1990",
            state=state,
            tool_call_id="call_err_4",
        )
        state, res_err4 = _apply_command(state, cmd_err4)
        assert res_err4["sucesso"] is False
        assert res_err4["bloqueado"] is True
        assert state["is_authenticated"] is False
        assert state["conversation_ended"] is True

    def test_bloqueio_transferir_atendimento_sem_autenticacao(self) -> None:
        state = create_initial_state()
        assert state["is_authenticated"] is False

        cmd = transferir_atendimento.func(
            destino="credito",
            contexto_resumo="Cliente pediu aumento de limite sem autenticar",
            state=state,
            tool_call_id="call_handoff_unauth",
        )
        # Não deve redirecionar o nó no grafo (goto deve ser vazio/None)
        assert not cmd.goto
        state, payload = _apply_command(state, cmd)
        assert payload["sucesso"] is False
        assert payload["erro"] == "ACESSO_NEGADO_NAO_AUTENTICADO"
        assert state["active_agent"] == "triagem"

    def test_protecao_contra_loop_infinito_de_handoff_no_mesmo_turno(self) -> None:
        state = create_initial_state()
        state["is_authenticated"] = True
        state["handoff_hops"] = 4  # Já atingiu o limite máximo de saltos

        cmd = transferir_atendimento.func(
            destino="cambio",
            contexto_resumo="Tentativa excessiva de handoff",
            state=state,
            tool_call_id="call_handoff_loop",
        )
        assert not cmd.goto
        _, payload = _apply_command(state, cmd)
        assert payload["sucesso"] is False
        assert payload["erro"] == "LIMITE_REDIRECIONAMENTOS_TURNO"


class TestFullCreditInterviewApprovalWorkflow:
    def test_fluxo_completo_rejeicao_entrevista_atualizacao_score_e_aprovacao_nos_csvs(
        self, temp_data_dir: Path
    ) -> None:
        """
        Testa o fluxo E2E de dados com Ana Beatriz (CPF 12345678901, Score inicial 420, Limite 2000.00):
        1. Autentica com sucesso.
        2. Transfere para 'credito'.
        3. Solicita aumento para R$ 4.500,00 -> REJEITADO (faixa 300-499 permite até 2500.00).
           - Verifica registro 'rejeitado' em solicitacoes_aumento_limite.csv.
           - Verifica pending_limit_request == 4500.0 no estado.
        4. Transfere para 'entrevista'.
        5. Executa entrevista (Renda=8000, formal, Despesas=2000, Dep=1, Dívidas=não) -> Novo score = 600.
           - Verifica score = 600 persistido em clientes.csv e em state['cliente']['score_atual'].
        6. Transfere de volta para 'credito' ('retorno_entrevista').
        7. Solicita novamente aumento para R$ 4.500,00 -> APROVADO (faixa 500-699 permite até 5000.00).
           - Verifica segundo registro 'aprovado' em solicitacoes_aumento_limite.csv.
           - Verifica limite_atual = 4500.00 em clientes.csv e pending_limit_request == None.
        """
        state = create_initial_state()
        repo = CSVRepository(data_dir=temp_data_dir)

        # 1. Autenticação de Ana Beatriz
        cmd_auth = autenticar_cliente.func(
            cpf_bruto="123.456.789-01",
            data_nascimento_bruta="15/05/1990",
            state=state,
            tool_call_id="call_auth_ok",
        )
        state, res_auth = _apply_command(state, cmd_auth)
        assert res_auth["sucesso"] is True
        assert state["is_authenticated"] is True
        assert state["cliente"] is not None
        assert state["cliente"]["cpf"] == "12345678901"
        assert state["cliente"]["score_atual"] == 420
        assert state["cliente"]["limite_atual"] == 2000.00

        # 2. Handoff implícito de Triagem para Crédito
        cmd_to_credit = transferir_atendimento.func(
            destino="credito",
            contexto_resumo="Cliente deseja aumentar limite para 4500",
            valor_limite_pendente=4500.0,
            state=state,
            tool_call_id="call_to_credit",
        )
        assert cmd_to_credit.goto == "agente_credito"
        state, _ = _apply_command(state, cmd_to_credit)
        assert state["active_agent"] == "credito"
        assert state["handoff_hops"] == 1

        # 3. Consulta limite atual e solicita aumento para R$ 4.500,00 (Rejeitado)
        cmd_consulta = consultar_limite_credito.func(state=state, tool_call_id="call_consulta")
        state, res_consulta = _apply_command(state, cmd_consulta)
        assert res_consulta["limite_atual"] == 2000.00

        cmd_req1 = solicitar_aumento_limite.func(
            novo_limite_solicitado=4500.00,
            state=state,
            tool_call_id="call_req_1",
        )
        state, res_req1 = _apply_command(state, cmd_req1)
        assert res_req1["sucesso_operacao"] is True
        assert res_req1["status_pedido"] == "rejeitado"
        assert state["pending_limit_request"] == 4500.00

        solicitacoes_apos_req1 = repo.listar_solicitacoes("12345678901")
        assert len(solicitacoes_apos_req1) == 1
        assert solicitacoes_apos_req1[0].status_pedido == "rejeitado"
        assert solicitacoes_apos_req1[0].novo_limite_solicitado == 4500.00

        # 4. Handoff para Entrevista de Crédito
        cmd_to_interview = transferir_atendimento.func(
            destino="entrevista",
            contexto_resumo="Cliente aceitou entrevista financeira",
            state=state,
            tool_call_id="call_to_interview",
        )
        assert cmd_to_interview.goto == "agente_entrevista"
        state, _ = _apply_command(state, cmd_to_interview)
        assert state["active_agent"] == "entrevista"
        assert state["pending_limit_request"] == 4500.00

        # 5. Processa Entrevista de Score -> Score sobe de 420 para 600
        cmd_score = processar_entrevista_score.func(
            renda_mensal=8000.0,
            tipo_emprego="formal",
            despesas_fixas=2000.0,
            num_dependentes=1,
            tem_dividas="não",
            state=state,
            tool_call_id="call_calc_score",
        )
        state, res_score = _apply_command(state, cmd_score)
        assert res_score["sucesso"] is True
        assert res_score["score_anterior"] == 420
        assert res_score["novo_score"] == 600
        assert state["cliente"]["score_atual"] == 600

        cliente_csv_pos_score = repo.buscar_cliente("12345678901")
        assert cliente_csv_pos_score is not None
        assert cliente_csv_pos_score.score == 600

        # 6. Handoff automático de retorno para Crédito
        cmd_back_credit = transferir_atendimento.func(
            destino="credito",
            contexto_resumo="retorno_entrevista",
            state=state,
            tool_call_id="call_back_credit",
        )
        assert cmd_back_credit.goto == "agente_credito"
        state, _ = _apply_command(state, cmd_back_credit)
        assert state["active_agent"] == "credito"
        assert state["last_handoff_reason"] == "retorno_entrevista"

        # 7. Nova solicitação de R$ 4.500,00 com score 600 -> APROVADO!
        cmd_req2 = solicitar_aumento_limite.func(
            novo_limite_solicitado=4500.00,
            state=state,
            tool_call_id="call_req_2",
        )
        state, res_req2 = _apply_command(state, cmd_req2)
        assert res_req2["sucesso_operacao"] is True
        assert res_req2["status_pedido"] == "aprovado"
        assert res_req2["novo_limite"] == 4500.00
        assert state["cliente"]["limite_atual"] == 4500.00
        assert state["pending_limit_request"] is None

        # Verifica ambos os CSVs após aprovação
        cliente_csv_final = repo.buscar_cliente("12345678901")
        assert cliente_csv_final is not None
        assert cliente_csv_final.score == 600
        assert cliente_csv_final.limite_atual == 4500.00

        solicitacoes_finais = repo.listar_solicitacoes("12345678901")
        assert len(solicitacoes_finais) == 2
        assert solicitacoes_finais[0].status_pedido == "rejeitado"
        assert solicitacoes_finais[1].status_pedido == "aprovado"
        assert solicitacoes_finais[1].novo_limite_solicitado == 4500.00


class TestExchangeAndEndToolsWorkflow:
    @respx.mock
    def test_consultar_cotacao_moeda_exige_autenticacao_e_encerrar_atendimento(self) -> None:
        get_exchange_client().limpar_cache()

        # Sem autenticação deve bloquear imediatamente sem chamar rede
        unauth = consultar_cotacao_moeda.func(
            codigo_ou_nome_moeda="dólar",
            state={"is_authenticated": False},
        )
        assert unauth["sucesso"] is False
        assert "NAO_AUTENTICADO" in str(unauth["erro"])

        respx.get("https://economia.awesomeapi.com.br/json/last/USD-BRL").mock(
            return_value=httpx.Response(
                200,
                json={
                    "USDBRL": {
                        "code": "USD",
                        "codein": "BRL",
                        "name": "Dólar Americano/Real Brasileiro",
                        "bid": "5.7500",
                        "ask": "5.7550",
                        "pctChange": "0.12",
                        "create_date": "2026-11-29 10:00:00",
                    }
                },
            )
        )

        cotacao = consultar_cotacao_moeda.func(
            codigo_ou_nome_moeda="dólar",
            state={"is_authenticated": True},
        )
        assert cotacao["sucesso"] is True
        assert cotacao["moeda_origem"] == "USD"
        assert cotacao["cotacao_compra"] == 5.75

        state = create_initial_state()
        cmd_end = encerrar_atendimento.func(
            motivo="solicitacao_cliente",
            mensagem_despedida="Obrigado por utilizar o Banco Ágil!",
            tool_call_id="call_end",
        )
        state, res_end = _apply_command(state, cmd_end)
        assert res_end["conversation_ended"] is True
        assert state["conversation_ended"] is True
        assert state["end_reason"] == "solicitacao_cliente"

    def test_strings_monetarias_e_tratamento_erros_csv_lock_nas_tools(
        self, temp_data_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state = create_initial_state()
        state["is_authenticated"] = True
        state["cliente"] = {
            "cpf": "12345678901",
            "nome": "Ana Beatriz Souza",
            "data_nascimento": "1990-05-15",
            "score_atual": 420,
            "limite_atual": 2000.00,
        }

        # 1. Aceita strings monetárias em processar_entrevista_score e float inteiro em dependentes
        cmd_score = processar_entrevista_score.func(
            renda_mensal="R$ 8.000,00",
            tipo_emprego="CLT",
            despesas_fixas="R$ 2.000,00",
            num_dependentes=1.0,
            tem_dividas="nao",
            state=state,
            tool_call_id="call_str_score",
        )
        state, res_score = _apply_command(state, cmd_score)
        assert res_score["sucesso"] is True
        assert res_score["novo_score"] == 600

        # 2. Aceita string monetária em solicitar_aumento_limite
        cmd_lim = solicitar_aumento_limite.func(
            novo_limite_solicitado="R$ 4.500,00",
            state=state,
            tool_call_id="call_str_lim",
        )
        state, res_lim = _apply_command(state, cmd_lim)
        assert res_lim["sucesso_operacao"] is True
        assert res_lim["status_pedido"] == "aprovado"

        # 3. Simula Timeout de FileLock em consultar_limite_credito -> retorna ERR_FILE_LOCK_TIMEOUT controlado
        def _raise_timeout(*_args: Any, **_kwargs: Any) -> Any:
            raise Timeout(str(temp_data_dir / "clientes.csv.lock"))

        monkeypatch.setattr(CSVRepository, "buscar_cliente", _raise_timeout)
        cmd_lock = consultar_limite_credito.func(state=state, tool_call_id="call_lock_err")
        _, res_lock = _apply_command(state, cmd_lock)
        assert res_lock["sucesso"] is False
        assert res_lock["erro_tecnico"] == "ERR_FILE_LOCK_TIMEOUT"

        # 4. Simula CSV ausente em solicitar_aumento_limite -> retorna ERR_CSV_MISSING controlado
        def _raise_missing(*_args: Any, **_kwargs: Any) -> Any:
            raise FileNotFoundError("clientes.csv ausente")

        monkeypatch.setattr(CSVRepository, "processar_solicitacao_aumento", _raise_missing)
        cmd_missing = solicitar_aumento_limite.func(
            novo_limite_solicitado=5000.0,
            state=state,
            tool_call_id="call_csv_missing",
        )
        _, res_missing = _apply_command(state, cmd_missing)
        assert res_missing["sucesso"] is False
        assert res_missing["erro_tecnico"] == "ERR_CSV_MISSING"
