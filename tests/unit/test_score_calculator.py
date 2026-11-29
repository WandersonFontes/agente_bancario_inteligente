"""Testes unitários para a fórmula ponderada de score em src/domain/score_calculator.py."""

import pytest

from src.domain.models import ValidationError
from src.domain.score_calculator import calcular_novo_score


class TestCalcularNovoScore:
    def test_tc08_calculo_exato_especificacao(self) -> None:
        """
        TC-08 da SPEC:
        Renda=6000, Despesas=1999, Emprego=formal (300), Dep=1 (80), Dívidas=não (+100)
        (6000 / (1999 + 1)) * 30 + 300 + 80 + 100 = 90 + 480 = 570
        """
        score = calcular_novo_score(
            renda_mensal=6000.0,
            despesas=1999.0,
            tipo_emprego="formal",
            num_dependentes=1,
            tem_dividas="não",
        )
        assert score == 570

    def test_roteiro_ana_beatriz_e2e(self) -> None:
        """
        Roteiro 11.3 da SPEC:
        Renda=8000, Despesas=2000, Emprego=formal (300), Dep=1 (80), Dívidas=não (+100)
        (8000 / 2001) * 30 + 480 = 119.940029... + 480 = 599.94 -> round = 600
        """
        score = calcular_novo_score(
            renda_mensal=8000.0,
            despesas=2000.0,
            tipo_emprego="formal",
            num_dependentes=1,
            tem_dividas="nao",  # sem til
        )
        assert score == 600

    def test_tc09_despesas_zero_e_clamp_teto_1000(self) -> None:
        """
        TC-09 da SPEC:
        Despesas=0 (não divide por zero), Renda=50000, formal, Dep=0, Dívidas=não -> clamp em 1000.
        """
        score = calcular_novo_score(
            renda_mensal=50000.0,
            despesas=0.0,
            tipo_emprego="formal",
            num_dependentes=0,
            tem_dividas="não",
        )
        assert score == 1000

    def test_tc10_clamp_piso_zero_e_dependentes_3_mais(self) -> None:
        """
        TC-10 da SPEC:
        Renda=0, Despesas=1000, desempregado (0), Dep=5 ('3+' -> 30), Dívidas=sim (-100)
        Score bruto = 0 + 0 + 30 - 100 = -70 -> clamp para 0.
        """
        score = calcular_novo_score(
            renda_mensal=0.0,
            despesas=1000.0,
            tipo_emprego="desempregado",
            num_dependentes=5,
            tem_dividas="sim",
        )
        assert score == 0

    def test_normalizacao_autonomo_sem_acento_e_2_dependentes(self) -> None:
        """
        Renda=3000, Despesas=2999 -> (3000/3000)*30 = 30
        autonomo (200) + 2 dep (60) + dividas=sim (-100) = 160 + 30 = 190.
        """
        score = calcular_novo_score(
            renda_mensal=3000.0,
            despesas=2999.0,
            tipo_emprego="autonomo",
            num_dependentes=2,
            tem_dividas="sim",
        )
        assert score == 190

    @pytest.mark.parametrize("dep", [3, 4, 10])
    def test_qualquer_dependente_maior_ou_igual_a_3_usa_peso_30(self, dep: int) -> None:
        score = calcular_novo_score(
            renda_mensal=0.0,
            despesas=100.0,
            tipo_emprego="autônomo",  # 200
            num_dependentes=dep,  # 30
            tem_dividas="não",  # 100
        )
        assert score == 330

    def test_rejeita_valores_negativos(self) -> None:
        with pytest.raises(ValidationError, match="renda"):
            calcular_novo_score(-100.0, 500.0, "formal", 0, "não")

        with pytest.raises(ValidationError, match="despesas"):
            calcular_novo_score(2000.0, -1.0, "formal", 0, "não")

        with pytest.raises(ValidationError, match="dependentes"):
            calcular_novo_score(2000.0, 500.0, "formal", -1, "não")
