"""Política determinística de avaliação de limite de crédito por faixa de score."""

from collections.abc import Sequence

from src.domain.models import (
    Cliente,
    FaixaScore,
    RegraNegocioError,
    ResultadoAvaliacaoCredito,
    ValidationError,
)


def encontrar_faixa_por_score(score: int, faixas: Sequence[FaixaScore]) -> FaixaScore:
    """
    Localiza a faixa de limite correspondente ao score informado.

    Raises:
        ValidationError: Se o score estiver fora de [0, 1000] ou nenhuma faixa cobrir o score.
    """
    if isinstance(score, bool) or not isinstance(score, int) or score < 0 or score > 1000:
        raise ValidationError(f"Score inválido ({score}). Deve ser um inteiro entre 0 e 1000.")

    for faixa in faixas:
        if faixa.contem_score(score):
            return faixa

    raise ValidationError(f"Nenhuma faixa de crédito configurada para o score {score}.")


def avaliar_solicitacao_limite(
    cliente: Cliente,
    novo_limite_solicitado: float,
    teto_faixa: float,
) -> ResultadoAvaliacaoCredito:
    """
    Avalia deterministicamente se o novo limite solicitado pode ser aprovado para o cliente.

    Regras:
    - `novo_limite_solicitado` deve ser estritamente maior que `cliente.limite_atual` (senão lança `RegraNegocioError`).
    - Se `novo_limite_solicitado <= teto_faixa`, retorna status `'aprovado'`.
    - Se `novo_limite_solicitado > teto_faixa`, retorna status `'rejeitado'`.
    """
    if isinstance(novo_limite_solicitado, bool) or novo_limite_solicitado <= 0:
        raise ValidationError("O novo limite solicitado deve ser um valor positivo maior que zero.")

    if novo_limite_solicitado <= cliente.limite_atual:
        raise RegraNegocioError(
            f"O novo limite solicitado (R$ {novo_limite_solicitado:.2f}) deve ser superior "
            f"ao limite atual (R$ {cliente.limite_atual:.2f})."
        )

    if novo_limite_solicitado <= teto_faixa:
        return ResultadoAvaliacaoCredito(
            status="aprovado",
            cpf=cliente.cpf,
            score_atual=cliente.score,
            limite_atual=cliente.limite_atual,
            novo_limite_solicitado=novo_limite_solicitado,
            limite_maximo_faixa=teto_faixa,
            motivo=(
                f"Aprovado: novo limite de R$ {novo_limite_solicitado:.2f} está dentro do teto "
                f"de R$ {teto_faixa:.2f} para o score {cliente.score}."
            ),
        )

    return ResultadoAvaliacaoCredito(
        status="rejeitado",
        cpf=cliente.cpf,
        score_atual=cliente.score,
        limite_atual=cliente.limite_atual,
        novo_limite_solicitado=novo_limite_solicitado,
        limite_maximo_faixa=teto_faixa,
        motivo=(
            f"Rejeitado: novo limite de R$ {novo_limite_solicitado:.2f} excede o teto "
            f"de R$ {teto_faixa:.2f} permitido para o score {cliente.score}."
        ),
    )
