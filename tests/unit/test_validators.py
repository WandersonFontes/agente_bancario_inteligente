"""Testes unitários para src/domain/validators.py e filtro LGPD do logger."""

from datetime import date

import pytest

from src.config.logger import mask_cpf_in_text
from src.domain.models import ValidationError
from src.domain.validators import (
    normalizar_e_validar_entradas,
    normalizar_moeda,
    parse_valor_monetario,
    validar_e_normalizar_cpf,
    validar_e_normalizar_data_nascimento,
)


class TestValidarCPF:
    def test_cpf_formatado_com_pontuacao(self) -> None:
        assert validar_e_normalizar_cpf("123.456.789-01") == "12345678901"

    def test_cpf_com_zero_a_esquerda_preservado(self) -> None:
        cpf = validar_e_normalizar_cpf("019.283.746-50")
        assert cpf == "01928374650"
        assert isinstance(cpf, str)
        assert cpf.startswith("0")

    def test_cpf_apenas_digitos_com_espacos(self) -> None:
        assert validar_e_normalizar_cpf("  01928374650  ") == "01928374650"

    @pytest.mark.parametrize(
        "cpf_invalido",
        [
            "",
            "123456789",  # 9 dígitos
            "1234567890",  # 10 dígitos
            "123456789012",  # 12 dígitos
            "abcdefghijk",
        ],
    )
    def test_cpf_com_tamanho_invalido_levanta_erro(self, cpf_invalido: str) -> None:
        with pytest.raises(ValidationError, match="11 dígitos"):
            validar_e_normalizar_cpf(cpf_invalido)


class TestValidarDataNascimento:
    @pytest.mark.parametrize(
        ("entrada", "esperado"),
        [
            ("15/05/1990", "1990-05-15"),
            ("15-05-1990", "1990-05-15"),
            ("15.05.1990", "1990-05-15"),
            ("1990-05-15", "1990-05-15"),
            ("  30/12/1978 ", "1978-12-30"),
            ("01/01/1900", "1900-01-01"),
        ],
    )
    def test_formatos_data_aceitos(self, entrada: str, esperado: str) -> None:
        assert validar_e_normalizar_data_nascimento(entrada) == esperado

    def test_rejeita_data_futura_ou_hoje(self) -> None:
        ref = date(2026, 11, 29)
        with pytest.raises(ValidationError, match="futura"):
            validar_e_normalizar_data_nascimento("29/11/2026", hoje=ref)
        with pytest.raises(ValidationError, match="futura"):
            validar_e_normalizar_data_nascimento("30/11/2026", hoje=ref)

    def test_rejeita_data_anterior_a_1900(self) -> None:
        with pytest.raises(ValidationError, match="1900"):
            validar_e_normalizar_data_nascimento("31/12/1899")

    @pytest.mark.parametrize("data_invalida", ["", "31/02/1990", "99/99/1990", "1990/05/15", "ontem"])
    def test_rejeita_formato_ou_calendario_invalido(self, data_invalida: str) -> None:
        with pytest.raises(ValidationError):
            validar_e_normalizar_data_nascimento(data_invalida)


class TestNormalizarEntradasCombinadas:
    def test_normaliza_cpf_e_data_simultaneamente(self) -> None:
        cpf, dob = normalizar_e_validar_entradas("019.283.746-50", "30/12/1978")
        assert cpf == "01928374650"
        assert dob == "1978-12-30"


class TestNormalizarMoeda:
    @pytest.mark.parametrize(
        ("entrada", "iso_esperado"),
        [
            ("dolar", "USD"),
            ("Dólar", "USD"),
            ("dólar americano", "USD"),
            ("USD", "USD"),
            ("euro", "EUR"),
            ("EUR", "EUR"),
            ("libra", "GBP"),
            ("libra esterlina", "GBP"),
            ("GBP", "GBP"),
            ("peso argentino", "ARS"),
            ("peso", "ARS"),
            ("ARS", "ARS"),
            ("iene", "JPY"),
            ("yen", "JPY"),
            ("JPY", "JPY"),
            ("franco suíço", "CHF"),
            ("franco suico", "CHF"),
            ("CHF", "CHF"),
            ("dólar canadense", "CAD"),
            ("dolar canadense", "CAD"),
            ("CAD", "CAD"),
            ("bitcoin", "BTC"),
            ("BTC", "BTC"),
            ("yuan", "CNY"),
            ("renminbi", "CNY"),
        ],
    )
    def test_mapeamento_moedas_portugues_para_iso(self, entrada: str, iso_esperado: str) -> None:
        assert normalizar_moeda(entrada) == iso_esperado

    def test_rejeita_moeda_vazia_ou_brl_ou_desconhecida(self) -> None:
        with pytest.raises(ValidationError):
            normalizar_moeda("")
        with pytest.raises(ValidationError):
            normalizar_moeda("BRL")
        with pytest.raises(ValidationError):
            normalizar_moeda("moeda inventada xyz123")


class TestParseValorMonetario:
    @pytest.mark.parametrize(
        ("entrada", "esperado"),
        [
            ("R$ 4.500,50", 4500.50),
            ("4500", 4500.0),
            ("2.000,00", 2000.0),
            (3500.75, 3500.75),
            (1000, 1000.0),
        ],
    )
    def test_parse_valores_validos(self, entrada: str | float, esperado: float) -> None:
        assert parse_valor_monetario(entrada) == pytest.approx(esperado)


class TestLoggerCPFMasking:
    def test_mascara_cpf_formatado_e_apenas_digitos(self) -> None:
        texto = "Autenticando CPF 123.456.789-01 e também 01928374650 no sistema."
        mascarado = mask_cpf_in_text(texto)
        assert "123.456.789-01" not in mascarado
        assert "01928374650" not in mascarado
        assert "***.456.789-**" in mascarado
        assert "***.283.746-**" in mascarado
