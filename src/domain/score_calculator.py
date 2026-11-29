"""Cálculo determinístico do score de crédito a partir da entrevista financeira."""

from typing import Literal

from src.domain.models import ValidationError
from src.domain.validators import remover_acentos

PESO_RENDA: float = 30.0

PESO_EMPREGO: dict[str, int] = {
    "formal": 300,
    "autônomo": 200,
    "desempregado": 0,
}

PESO_DEPENDENTES: dict[int | str, int] = {
    0: 100,
    1: 80,
    2: 60,
    "3+": 30,
}

PESO_DIVIDAS: dict[str, int] = {
    "sim": -100,
    "não": 100,
}


def normalizar_tipo_emprego(tipo_emprego: str) -> Literal["formal", "autônomo", "desempregado"]:
    """Normaliza o tipo de emprego aceitando 'autonomo' com ou sem acento."""
    if not isinstance(tipo_emprego, str) or not tipo_emprego.strip():
        raise ValidationError("Tipo de emprego não pode ser vazio.")

    chave = remover_acentos(tipo_emprego.strip().lower())
    if chave in ("formal", "clt", "servidor publico", "assalariado"):
        return "formal"
    if chave in ("autonomo", "pj", "mei", "freelancer", "empresario"):
        return "autônomo"
    if chave in ("desempregado", "sem emprego", "desocupado"):
        return "desempregado"

    raise ValidationError(
        f"Tipo de emprego inválido: '{tipo_emprego}'. Use 'formal', 'autônomo' ou 'desempregado'."
    )


def normalizar_tem_dividas(tem_dividas: str | bool) -> Literal["sim", "não"]:
    """Normaliza o indicador de dívidas ativas aceitando 'nao' sem til ou booleanos."""
    if isinstance(tem_dividas, bool):
        return "sim" if tem_dividas else "não"
    if not isinstance(tem_dividas, str) or not tem_dividas.strip():
        raise ValidationError("Indicador de dívidas não pode ser vazio.")

    chave = remover_acentos(tem_dividas.strip().lower())
    if chave in ("sim", "s", "true", "1", "possui", "tenho"):
        return "sim"
    if chave in ("nao", "n", "false", "0", "nenhuma", "nao tenho"):
        return "não"

    raise ValidationError(f"Valor inválido para dívidas: '{tem_dividas}'. Use 'sim' ou 'não'.")


def calcular_novo_score(
    renda_mensal: float,
    despesas: float,
    tipo_emprego: str,
    num_dependentes: int,
    tem_dividas: str | bool,
) -> int:
    """
    Calcula deterministicamente o novo score de crédito (0 a 1000) usando a fórmula:
    `score = ((renda_mensal / (despesas + 1)) * 30) + peso_emprego[tipo_emprego] + peso_dependentes[dep_key] + peso_dividas[tem_dividas]`

    Regras:
    - Rejeita valores negativos de renda_mensal, despesas ou num_dependentes.
    - Normaliza 'autonomo' -> 'autônomo' e 'nao' -> 'não'.
    - Qualquer inteiro `num_dependentes >= 3` mapeia para `"3+"` (peso 30).
    - Arredonda para `int` e aplica clamp estrito em `[0, 1000]`.
    """
    if isinstance(renda_mensal, bool) or renda_mensal < 0:
        raise ValidationError("A renda mensal não pode ser negativa.")
    if isinstance(despesas, bool) or despesas < 0:
        raise ValidationError("As despesas mensais não podem ser negativas.")
    if isinstance(num_dependentes, bool) or not isinstance(num_dependentes, int) or num_dependentes < 0:
        raise ValidationError(
            "O número de dependentes deve ser um número inteiro maior ou igual a zero."
        )

    emprego_key = normalizar_tipo_emprego(tipo_emprego)
    dividas_key = normalizar_tem_dividas(tem_dividas)
    dep_key: int | str = "3+" if num_dependentes >= 3 else num_dependentes

    score_bruto = (
        (float(renda_mensal) / (float(despesas) + 1.0)) * PESO_RENDA
        + PESO_EMPREGO[emprego_key]
        + PESO_DEPENDENTES[dep_key]
        + PESO_DIVIDAS[dividas_key]
    )

    score_inteiro = round(score_bruto)
    return max(0, min(1000, score_inteiro))
