"""Ferramenta do Agente de Câmbio para consulta de cotações em tempo real frente ao Real (BRL)."""

from typing import Any

from langchain_core.tools import tool

from src.infrastructure.exchange_client import ExchangeClient

_default_exchange_client = ExchangeClient()


def get_exchange_client() -> ExchangeClient:
    """Retorna a instância compartilhada do cliente de câmbio (facilita injeção/mock em testes)."""
    return _default_exchange_client


@tool
def consultar_cotacao_moeda(codigo_ou_nome_moeda: str = "USD") -> dict[str, Any]:
    """
    Consulta a cotação atual da moeda solicitada frente ao Real Brasileiro (BRL) em tempo real.
    Aceita códigos ISO 4217 (ex.: 'USD', 'EUR', 'GBP', 'ARS', 'JPY', 'CHF', 'CAD', 'BTC')
    ou nomes em português (ex.: 'dólar', 'euro', 'libra', 'peso argentino', 'iene').

    Args:
        codigo_ou_nome_moeda: Código ISO ou nome da moeda a ser consultada (padrão: 'USD').

    Returns:
        Dicionário estruturado com cotação de compra, venda, variação percentual, horário e fonte.
    """
    client = get_exchange_client()
    cotacao = client.consultar_cotacao(codigo_ou_nome_moeda)
    return cotacao.model_dump()
