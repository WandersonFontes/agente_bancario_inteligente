"""Testes unitários para o repositório CSV (FileLock, atomicidade e zeros à esquerda)."""

import pytest

from src.domain.models import RegraNegocioError, ValidationError
from src.infrastructure.csv_repository import ClienteNaoEncontradoError, CSVRepository


class TestCSVRepositoryClientes:
    def test_busca_e_autentica_cliente_ana_beatriz(self, csv_repo: CSVRepository) -> None:
        cliente = csv_repo.autenticar("123.456.789-01", "15/05/1990")
        assert cliente is not None
        assert cliente.cpf == "12345678901"
        assert cliente.nome == "Ana Beatriz Souza"
        assert cliente.score == 420
        assert cliente.limite_atual == 2000.00

    def test_preserva_zero_a_esquerda_diego(self, csv_repo: CSVRepository) -> None:
        """Garante que o CPF '01928374650' jamais perde o zero à esquerda após leituras e escritas."""
        diego = csv_repo.autenticar("019.283.746-50", "30/12/1978")
        assert diego is not None
        assert diego.cpf == "01928374650"
        assert diego.cpf.startswith("0")

        # Atualiza o score de Diego e verifica que o arquivo CSV manteve os 11 dígitos com 0 inicial
        csv_repo.atualizar_score("01928374650", 920)
        diego_recarregado = csv_repo.buscar_cliente("01928374650")
        assert diego_recarregado is not None
        assert diego_recarregado.cpf == "01928374650"
        assert diego_recarregado.score == 920

        conteudo_bruto = csv_repo.clientes_path.read_text(encoding="utf-8")
        assert "01928374650,Diego Alves Ferreira,1978-12-30,920,15000.00" in conteudo_bruto

    def test_autenticacao_falha_quando_data_nao_confere(self, csv_repo: CSVRepository) -> None:
        assert csv_repo.autenticar("12345678901", "15/05/1991") is None

    def test_autenticacao_levanta_validation_error_em_formato_invalido(
        self, csv_repo: CSVRepository
    ) -> None:
        with pytest.raises(ValidationError):
            csv_repo.autenticar("12345", "15/05/1990")

    def test_atualizar_limite_persiste_atomicamente(self, csv_repo: CSVRepository) -> None:
        atualizado = csv_repo.atualizar_limite("12345678901", 4500.00)
        assert atualizado.limite_atual == 4500.00

        recarregado = csv_repo.buscar_cliente("12345678901")
        assert recarregado is not None
        assert recarregado.limite_atual == 4500.00
        # Garante que nenhum arquivo .tmp sobrou
        assert not csv_repo.clientes_path.with_suffix(".csv.tmp").exists()

    def test_atualizar_cliente_inexistente_levanta_erro(self, csv_repo: CSVRepository) -> None:
        with pytest.raises(ClienteNaoEncontradoError):
            csv_repo.atualizar_score("99999999999", 500)
        with pytest.raises(ClienteNaoEncontradoError):
            csv_repo.atualizar_limite("99999999999", 5000.0)


class TestCSVRepositoryScoreESolicitacoes:
    @pytest.mark.parametrize(
        ("score", "teto_esperado"),
        [
            (0, 1000.00),
            (250, 1000.00),
            (420, 2500.00),
            (600, 5000.00),
            (760, 12000.00),
            (890, 30000.00),
        ],
    )
    def test_buscar_teto_por_score(
        self, csv_repo: CSVRepository, score: int, teto_esperado: float
    ) -> None:
        assert csv_repo.buscar_teto_por_score(score) == teto_esperado

    def test_ciclo_completo_solicitacao_pendente_para_aprovado_e_rejeitado(
        self, csv_repo: CSVRepository
    ) -> None:
        # 1. Cria solicitação pendente para cliente com zero à esquerda
        sol1 = csv_repo.criar_solicitacao_pendente(
            cpf_cliente="01928374650",
            limite_atual=15000.00,
            novo_limite_solicitado=25000.00,
            data_hora_solicitacao="2026-11-29T10:30:00-03:00",
        )
        assert sol1.status_pedido == "pendente"
        assert sol1.cpf_cliente == "01928374650"

        # 2. Atualiza para aprovado
        sol1_aprovada = csv_repo.atualizar_status_solicitacao(
            cpf_cliente="01928374650",
            data_hora_solicitacao="2026-11-29T10:30:00-03:00",
            novo_status="aprovado",
        )
        assert sol1_aprovada.status_pedido == "aprovado"

        # 3. Cria segunda solicitação e atualiza para rejeitado
        sol2 = csv_repo.criar_solicitacao_pendente(
            cpf_cliente="12345678901",
            limite_atual=2000.00,
            novo_limite_solicitado=4000.00,
            data_hora_solicitacao="2026-11-29T10:35:00-03:00",
        )
        assert sol2.status_pedido == "pendente"

        sol2_rejeitada = csv_repo.atualizar_status_solicitacao(
            cpf_cliente="12345678901",
            data_hora_solicitacao="2026-11-29T10:35:00-03:00",
            novo_status="rejeitado",
        )
        assert sol2_rejeitada.status_pedido == "rejeitado"

        # 4. Verifica persistência no CSV
        todas = csv_repo.listar_solicitacoes()
        assert len(todas) == 2
        assert todas[0].cpf_cliente == "01928374650"
        assert todas[0].status_pedido == "aprovado"
        assert todas[1].cpf_cliente == "12345678901"
        assert todas[1].status_pedido == "rejeitado"

    def test_status_invalido_reprovado_eh_rejeitado_pela_validacao(
        self, csv_repo: CSVRepository
    ) -> None:
        csv_repo.criar_solicitacao_pendente(
            cpf_cliente="12345678901",
            limite_atual=2000.00,
            novo_limite_solicitado=3000.00,
            data_hora_solicitacao="2026-11-29T11:00:00-03:00",
        )
        with pytest.raises(ValidationError):
            csv_repo.atualizar_status_solicitacao(
                cpf_cliente="12345678901",
                data_hora_solicitacao="2026-11-29T11:00:00-03:00",
                novo_status="reprovado",  # type: ignore[arg-type]
            )

    def test_processar_solicitacao_aumento_transacao_coesa_e_restaurar_seed(
        self, csv_repo: CSVRepository
    ) -> None:
        # 1. Valor menor ou igual ao atual levanta RegraNegocioError sem sujar solicitacoes
        with pytest.raises(RegraNegocioError):
            csv_repo.processar_solicitacao_aumento("12345678901", 2000.00)
        assert csv_repo.listar_solicitacoes() == []

        # 2. Aprovação atômica executa ciclo real 'pendente' -> 'aprovado' e atualiza ambos os CSVs
        status_gravados: list[str] = []
        orig_write = csv_repo._write_rows_atomic_unlocked

        def _spy_write(csv_path, fieldnames, rows):  # type: ignore[no-untyped-def]
            if csv_path == csv_repo.solicitacoes_path and rows:
                status_gravados.append(rows[-1]["status_pedido"])
            return orig_write(csv_path, fieldnames, rows)

        csv_repo._write_rows_atomic_unlocked = _spy_write  # type: ignore[method-assign]
        try:
            avaliacao, sol, cli = csv_repo.processar_solicitacao_aumento("12345678901", 2400.00)
        finally:
            csv_repo._write_rows_atomic_unlocked = orig_write  # type: ignore[method-assign]

        assert status_gravados == ["pendente", "aprovado"]
        assert avaliacao.status == "aprovado"
        assert sol.status_pedido == "aprovado"
        assert cli.limite_atual == 2400.00
        assert csv_repo.buscar_cliente("12345678901").limite_atual == 2400.00  # type: ignore[union-attr]

        # 3. Restauração dos dados de demonstração limpa solicitações e volta Ana para 2000.00
        csv_repo.restaurar_dados_demonstracao()
        clientes = csv_repo.listar_clientes()
        assert len(clientes) == 4
        ana = next(c for c in clientes if c.cpf == "12345678901")
        assert ana.limite_atual == 2000.00
        assert csv_repo.listar_solicitacoes() == []
