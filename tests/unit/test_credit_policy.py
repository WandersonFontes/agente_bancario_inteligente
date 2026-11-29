"""Testes unitários para a política de avaliação de crédito em src/domain/credit_policy.py."""

import pytest

from src.domain.credit_policy import avaliar_solicitacao_limite, encontrar_faixa_por_score
from src.domain.models import Cliente, FaixaScore, RegraNegocioError, ValidationError

FAIXAS_PADRAO = [
    FaixaScore(score_minimo=0, score_maximo=299, limite_maximo_permitido=1000.00),
    FaixaScore(score_minimo=300, score_maximo=499, limite_maximo_permitido=2500.00),
    FaixaScore(score_minimo=500, score_maximo=699, limite_maximo_permitido=5000.00),
    FaixaScore(score_minimo=700, score_maximo=849, limite_maximo_permitido=12000.00),
    FaixaScore(score_minimo=850, score_maximo=1000, limite_maximo_permitido=30000.00),
]


class TestEncontrarFaixaPorScore:
    @pytest.mark.parametrize(
        ("score", "teto_esperado"),
        [
            (0, 1000.00),
            (299, 1000.00),
            (300, 2500.00),
            (420, 2500.00),
            (499, 2500.00),
            (500, 5000.00),
            (699, 5000.00),
            (700, 12000.00),
            (849, 12000.00),
            (850, 30000.00),
            (1000, 30000.00),
        ],
    )
    def test_cobertura_sem_buracos_0_a_1000(self, score: int, teto_esperado: float) -> None:
        faixa = encontrar_faixa_por_score(score, FAIXAS_PADRAO)
        assert faixa.limite_maximo_permitido == teto_esperado

    @pytest.mark.parametrize("score_invalido", [-1, 1001])
    def test_score_fora_do_intervalo_levanta_erro(self, score_invalido: int) -> None:
        with pytest.raises(ValidationError):
            encontrar_faixa_por_score(score_invalido, FAIXAS_PADRAO)


class TestAvaliarSolicitacaoLimite:
    @pytest.fixture()
    def cliente_ana(self) -> Cliente:
        return Cliente(
            cpf="12345678901",
            nome="Ana Beatriz Souza",
            data_nascimento="1990-05-15",
            score=420,
            limite_atual=2000.00,
        )

    def test_aprovacao_dentro_da_faixa(self, cliente_ana: Cliente) -> None:
        res = avaliar_solicitacao_limite(
            cliente=cliente_ana,
            novo_limite_solicitado=2400.00,
            teto_faixa=2500.00,
        )
        assert res.status == "aprovado"

    def test_aprovacao_no_limite_exato_da_faixa(self, cliente_ana: Cliente) -> None:
        """Caso de borda: novo_limite == limite_maximo_permitido deve ser APROVADO."""
        res = avaliar_solicitacao_limite(
            cliente=cliente_ana,
            novo_limite_solicitado=2500.00,
            teto_faixa=2500.00,
        )
        assert res.status == "aprovado"

    def test_rejeicao_um_centavo_acima_do_limite_da_faixa(self, cliente_ana: Cliente) -> None:
        """Caso de borda: novo_limite == 2500.01 para teto 2500.00 deve ser REJEITADO."""
        res = avaliar_solicitacao_limite(
            cliente=cliente_ana,
            novo_limite_solicitado=2500.01,
            teto_faixa=2500.00,
        )
        assert res.status == "rejeitado"

    @pytest.mark.parametrize("limite_invalido", [2000.00, 1500.00])
    def test_rejeita_novo_limite_menor_ou_igual_ao_atual(
        self, cliente_ana: Cliente, limite_invalido: float
    ) -> None:
        with pytest.raises(RegraNegocioError, match="deve ser superior"):
            avaliar_solicitacao_limite(
                cliente=cliente_ana,
                novo_limite_solicitado=limite_invalido,
                teto_faixa=2500.00,
            )
