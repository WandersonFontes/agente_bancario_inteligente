"""Funções puras de validação e normalização de CPF, datas, moedas e valores."""

import math
import re
import unicodedata
from datetime import date, datetime

from src.domain.models import ValidationError

_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d")

# Mapeamento abrangente de nomes/apelidos de moedas em português para códigos ISO 4217
_CURRENCY_SYNONYMS: dict[str, str] = {
    # Dólar Americano
    "usd": "USD",
    "dolar": "USD",
    "dolar americano": "USD",
    "dolar dos eua": "USD",
    "dolar comercial": "USD",
    "dolares": "USD",
    "us$": "USD",
    # Euro
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    # Libra Esterlina
    "gbp": "GBP",
    "libra": "GBP",
    "libras": "GBP",
    "libra esterlina": "GBP",
    "libra britanica": "GBP",
    # Peso Argentino
    "ars": "ARS",
    "peso": "ARS",
    "peso argentino": "ARS",
    "pesos": "ARS",
    "pesos argentinos": "ARS",
    # Iene Japonês
    "jpy": "JPY",
    "iene": "JPY",
    "ienes": "JPY",
    "iene japones": "JPY",
    "yen": "JPY",
    # Franco Suíço
    "chf": "CHF",
    "franco": "CHF",
    "franco suico": "CHF",
    "francos suicos": "CHF",
    # Dólar Canadense
    "cad": "CAD",
    "dolar canadense": "CAD",
    "dolares canadenses": "CAD",
    # Dólar Australiano
    "aud": "AUD",
    "dolar australiano": "AUD",
    "dolares australianos": "AUD",
    # Yuan Chinês
    "cny": "CNY",
    "yuan": "CNY",
    "yuan chines": "CNY",
    "renminbi": "CNY",
    "rmb": "CNY",
    # Bitcoin
    "btc": "BTC",
    "bitcoin": "BTC",
    "bitcoins": "BTC",
    # Outras moedas comuns
    "CLP": "CLP",
    "clp": "CLP",
    "peso chileno": "CLP",
    "uyu": "UYU",
    "peso uruguaio": "UYU",
    "mxn": "MXN",
    "peso mexicano": "MXN",
    "pyg": "PYG",
    "guarani": "PYG",
    "pen": "PEN",
    "sol peruano": "PEN",
}


def remover_acentos(texto: str) -> str:
    """Remove acentos e diacríticos de uma string Unicode."""
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def validar_e_normalizar_cpf(cpf_raw: str) -> str:
    """
    Extrai os dígitos do CPF e valida que possui exatamente 11 dígitos numéricos.
    Preserva zeros à esquerda retornando sempre `str`.

    Args:
        cpf_raw: String contendo o CPF informado (com ou sem máscara).

    Returns:
        String com exatamente 11 dígitos numéricos.

    Raises:
        ValidationError: Se o valor não for string ou não contiver 11 dígitos.
    """
    if not isinstance(cpf_raw, str):
        raise ValidationError("CPF deve ser informado como texto.")

    cpf_limpo = re.sub(r"\D", "", cpf_raw)
    if len(cpf_limpo) != 11:
        raise ValidationError("CPF deve conter exatamente 11 dígitos numéricos.")

    return cpf_limpo


def validar_e_normalizar_data_nascimento(dob_raw: str, hoje: date | None = None) -> str:
    """
    Valida e converte uma data de nascimento para o formato ISO `YYYY-MM-DD`.
    Aceita `DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY` ou `YYYY-MM-DD`.
    Rejeita datas futuras (ou iguais a hoje) e anos anteriores a 1900.

    Args:
        dob_raw: String com a data informada pelo usuário.
        hoje: Data de referência opcional para testes determinísticos (padrão: `date.today()`).

    Returns:
        Data normalizada em formato ISO `YYYY-MM-DD`.

    Raises:
        ValidationError: Se o formato for inválido, data inexistente no calendário,
            futura ou anterior a 1900.
    """
    if not isinstance(dob_raw, str) or not dob_raw.strip():
        raise ValidationError("Data de nascimento não pode ser vazia.")

    texto = dob_raw.strip()
    ref_hoje = hoje if hoje is not None else date.today()

    dt_parsed: date | None = None
    for fmt in _DATE_FORMATS:
        try:
            dt_parsed = datetime.strptime(texto, fmt).date()
            break
        except ValueError:
            continue

    if dt_parsed is None:
        raise ValidationError("Formato de data inválido. Use DD/MM/AAAA ou AAAA-MM-DD.")

    if dt_parsed.year < 1900:
        raise ValidationError("Data de nascimento inválida: o ano deve ser igual ou posterior a 1900.")

    if dt_parsed >= ref_hoje:
        raise ValidationError("Data de nascimento inválida: não pode ser hoje ou uma data futura.")

    return dt_parsed.isoformat()


def normalizar_e_validar_entradas(cpf_raw: str, dob_raw: str) -> tuple[str, str]:
    """
    Valida e normaliza simultaneamente CPF e data de nascimento.

    Returns:
        Tupla `(cpf_limpo_11_digitos, data_iso_yyyy_mm_dd)`.

    Raises:
        ValidationError: Caso qualquer um dos campos apresente formato ou valor inválido.
    """
    cpf_limpo = validar_e_normalizar_cpf(cpf_raw)
    dob_iso = validar_e_normalizar_data_nascimento(dob_raw)
    return cpf_limpo, dob_iso


def normalizar_moeda(moeda_raw: str) -> str:
    """
    Converte nomes de moedas em português ou códigos para o padrão ISO 4217 (3 letras maiúsculas).

    Args:
        moeda_raw: Nome ou código da moeda (ex.: 'dólar', 'dolar', 'euro', 'USD', 'peso argentino').

    Returns:
        Código ISO 4217 em maiúsculas (ex.: 'USD', 'EUR', 'GBP', 'ARS').

    Raises:
        ValidationError: Se a entrada for vazia ou não corresponder a uma moeda conhecida/código ISO.
    """
    if not isinstance(moeda_raw, str) or not moeda_raw.strip():
        raise ValidationError("O nome ou código da moeda não pode ser vazio.")

    chave = remover_acentos(moeda_raw.strip().lower())
    # Remove pontuações extras preservando '$' quando for 'us$'
    chave_limpa = re.sub(r"[^a-z0-9$\s]", " ", chave)
    chave_limpa = re.sub(r"\s+", " ", chave_limpa).strip()

    if chave_limpa in _CURRENCY_SYNONYMS:
        return _CURRENCY_SYNONYMS[chave_limpa]

    # Se já for um código ISO de 3 letras alfabéticas (ex.: "NZD", "SEK", "ZAR")
    if re.fullmatch(r"[a-z]{3}", chave_limpa):
        codigo = chave_limpa.upper()
        if codigo == "BRL":
            raise ValidationError("A moeda de origem não pode ser BRL (Real já é a moeda base).")
        return codigo

    raise ValidationError(f"Moeda não reconhecida: '{moeda_raw}'.")


def parse_valor_monetario(valor_raw: str | float) -> float:
    """
    Converte uma representação monetária (float, int ou string como 'R$ 4.500,50') em float.

    Raises:
        ValidationError: Se o valor não puder ser convertido em número finito.
    """
    if isinstance(valor_raw, bool):
        raise ValidationError("Valor monetário inválido.")
    if isinstance(valor_raw, (int, float)):
        return float(valor_raw)
    if not isinstance(valor_raw, str) or not valor_raw.strip():
        raise ValidationError("Valor monetário vazio.")

    limpo = valor_raw.strip()
    limpo = re.sub(r"[rR]\$\s*", "", limpo).strip()

    if "," in limpo and "." in limpo:
        # Formato brasileiro "4.500,50" -> remove pontos de milhar e troca vírgula por ponto
        if limpo.rfind(",") > limpo.rfind("."):
            limpo = limpo.replace(".", "").replace(",", ".")
        else:
            # Formato americano "4,500.50"
            limpo = limpo.replace(",", "")
    elif "," in limpo:
        limpo = limpo.replace(",", ".")

    try:
        valor_float = float(limpo)
    except ValueError as exc:
        raise ValidationError(f"Não foi possível converter '{valor_raw}' em valor numérico.") from exc

    if not math.isfinite(valor_float):
        raise ValidationError("Valor monetário deve ser um número finito.")

    return valor_float


def formatar_brl(valor: float | None) -> str:
    """Formata um valor numérico em moeda brasileira (ex.: R$ 2.500,00)."""
    if valor is None:
        return "—"
    texto = f"{float(valor):,.2f}"
    return "R$ " + texto.replace(",", "_").replace(".", ",").replace("_", ".")
