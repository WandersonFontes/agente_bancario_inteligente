"""Modelos de domínio e exceções de negócio do Banco Ágil."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DomainError(Exception):
    """Exceção base para erros na camada de domínio."""


class ValidationError(DomainError, ValueError):
    """Erro de validação sintática de entradas do usuário (CPF, data, moeda, valores)."""


class RegraNegocioError(DomainError):
    """Erro de violação de regra de negócio (ex.: novo limite menor ou igual ao limite atual)."""


class Cliente(BaseModel):
    """Entidade que representa um cliente cadastrado em clientes.csv."""

    model_config = ConfigDict(frozen=False, str_strip_whitespace=True)

    cpf: str = Field(..., pattern=r"^\d{11}$", description="CPF com exatos 11 dígitos numéricos (str)")
    nome: str = Field(..., min_length=1, description="Nome completo do titular")
    data_nascimento: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        description="Data de nascimento em formato ISO YYYY-MM-DD",
    )
    score: int = Field(..., ge=0, le=1000, description="Score de crédito entre 0 e 1000")
    limite_atual: float = Field(..., ge=0.0, description="Limite de crédito vigente em BRL")

    @field_validator("cpf", mode="before")
    @classmethod
    def ensure_cpf_str(cls, v: object) -> str:
        """Garante que o CPF seja sempre string preservando zeros à esquerda."""
        if not isinstance(v, str):
            raise TypeError("CPF deve ser fornecido como string para preservar zeros à esquerda.")
        return v.strip()


class FaixaScore(BaseModel):
    """Faixa da tabela de política de crédito (score_limite.csv)."""

    model_config = ConfigDict(frozen=True)

    score_minimo: int = Field(..., ge=0, le=1000)
    score_maximo: int = Field(..., ge=0, le=1000)
    limite_maximo_permitido: float = Field(..., ge=0.0)

    def contem_score(self, score: int) -> bool:
        """Verifica se o score informado pertence inclusivamente a esta faixa."""
        return self.score_minimo <= score <= self.score_maximo


StatusPedido = Literal["pendente", "aprovado", "rejeitado"]


class SolicitacaoAumentoLimite(BaseModel):
    """Registro de solicitação de aumento de limite (solicitacoes_aumento_limite.csv)."""

    model_config = ConfigDict(frozen=False, str_strip_whitespace=True)

    cpf_cliente: str = Field(..., pattern=r"^\d{11}$")
    data_hora_solicitacao: str = Field(..., min_length=10)
    limite_atual: float = Field(..., ge=0.0)
    novo_limite_solicitado: float = Field(..., gt=0.0)
    status_pedido: StatusPedido = Field(default="pendente")


class DadosEntrevista(BaseModel):
    """Dados coletados na entrevista financeira para recálculo de score."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    renda_mensal: float = Field(..., ge=0.0)
    despesas_fixas: float = Field(..., ge=0.0)
    tipo_emprego: Literal["formal", "autônomo", "desempregado"]
    num_dependentes: int = Field(..., ge=0)
    tem_dividas: Literal["sim", "não"]

    @field_validator("renda_mensal", "despesas_fixas", mode="before")
    @classmethod
    def _parse_moeda(cls, v: object) -> float:
        from src.domain.validators import parse_valor_monetario

        if isinstance(v, (int, float, str)):
            return parse_valor_monetario(v)
        raise ValidationError("Valor monetário inválido.")

    @field_validator("tipo_emprego", mode="before")
    @classmethod
    def _parse_emprego(cls, v: object) -> str:
        from src.domain.score_calculator import normalizar_tipo_emprego

        if not isinstance(v, str):
            raise ValidationError("Tipo de emprego deve ser texto.")
        return normalizar_tipo_emprego(v)

    @field_validator("tem_dividas", mode="before")
    @classmethod
    def _parse_dividas(cls, v: object) -> str:
        from src.domain.score_calculator import normalizar_tem_dividas

        if isinstance(v, (str, bool)):
            return normalizar_tem_dividas(v)
        raise ValidationError("Indicador de dívidas inválido.")

    @field_validator("num_dependentes", mode="before")
    @classmethod
    def _parse_dependentes(cls, v: object) -> int:
        if isinstance(v, bool):
            raise ValidationError("Número de dependentes inválido.")
        if isinstance(v, int):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, str) and v.strip():
            texto = v.strip()
            if texto.lstrip("-").isdigit():
                return int(texto)
        raise ValidationError(
            "O número de dependentes deve ser um número inteiro maior ou igual a zero."
        )


class ResultadoAvaliacaoCredito(BaseModel):
    """Resultado determinístico da avaliação de aumento de limite."""

    model_config = ConfigDict(frozen=True)

    status: Literal["aprovado", "rejeitado"]
    cpf: str
    score_atual: int
    limite_atual: float
    novo_limite_solicitado: float
    limite_maximo_faixa: float
    motivo: str


class CotacaoMoeda(BaseModel):
    """Retorno tipado da consulta de cotação de moeda frente ao Real (BRL)."""

    model_config = ConfigDict(frozen=True)

    sucesso: bool
    moeda_origem: str
    moeda_destino: str = "BRL"
    nome_par: str = ""
    cotacao_compra: float | None = None
    cotacao_venda: float | None = None
    variacao_pct: float | None = None
    data_hora_cotacao: str | None = None
    fonte: str = ""
    erro: str | None = None
