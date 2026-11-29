"""Testes unitários para o cliente de câmbio (AwesomeAPI, Fallback Frankfurter e TTLCache)."""

import httpx
import respx

from src.infrastructure.exchange_client import ExchangeClient


class TestExchangeClient:
    @respx.mock
    def test_sucesso_primario_awesomeapi_e_cache_ttl(self) -> None:
        route = respx.get("https://economia.awesomeapi.com.br/json/last/USD-BRL").mock(
            return_value=httpx.Response(
                200,
                json={
                    "USDBRL": {
                        "code": "USD",
                        "codein": "BRL",
                        "name": "Dólar Americano/Real Brasileiro",
                        "bid": "5.8115",
                        "ask": "5.8145",
                        "pctChange": "0.35",
                        "create_date": "2026-11-27 17:59:58",
                    }
                },
            )
        )

        client = ExchangeClient(timeout_seconds=1.0, cache_ttl_seconds=60)
        res1 = client.consultar_cotacao("dólar")

        assert res1.sucesso is True
        assert res1.moeda_origem == "USD"
        assert res1.moeda_destino == "BRL"
        assert res1.cotacao_compra == 5.8115
        assert res1.cotacao_venda == 5.8145
        assert res1.variacao_pct == 0.35
        assert res1.fonte == "AwesomeAPI"
        assert route.call_count == 1

        # Segunda chamada para a mesma moeda deve vir do TTLCache sem nova chamada HTTP
        res2 = client.consultar_cotacao("USD")
        assert res2 == res1
        assert route.call_count == 1

    @respx.mock
    def test_fallback_automatico_frankfurter_quando_awesomeapi_falha_503(self) -> None:
        awesome_route = respx.get("https://economia.awesomeapi.com.br/json/last/EUR-BRL").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        frankfurter_route = respx.get("https://api.frankfurter.app/latest?from=EUR&to=BRL").mock(
            return_value=httpx.Response(
                200,
                json={
                    "amount": 1.0,
                    "base": "EUR",
                    "date": "2026-11-27",
                    "rates": {"BRL": 6.124},
                },
            )
        )

        client = ExchangeClient(timeout_seconds=1.0, cache_ttl_seconds=60)
        res = client.consultar_cotacao("euro")

        assert res.sucesso is True
        assert res.moeda_origem == "EUR"
        assert res.cotacao_compra == 6.124
        assert res.fonte == "Frankfurter"
        # AwesomeAPI deve ter sido chamada 2 vezes (1 inicial + 1 retry curto) antes do fallback
        assert awesome_route.call_count == 2
        assert frankfurter_route.call_count == 1

    @respx.mock
    def test_retorno_controlado_quando_ambas_apis_falham(self) -> None:
        respx.get("https://economia.awesomeapi.com.br/json/last/GBP-BRL").mock(
            side_effect=httpx.ConnectTimeout("Timeout na AwesomeAPI")
        )
        respx.get("https://api.frankfurter.app/latest?from=GBP&to=BRL").mock(
            side_effect=httpx.ConnectError("Erro de conexão na Frankfurter")
        )

        client = ExchangeClient(timeout_seconds=0.5, cache_ttl_seconds=60)
        res = client.consultar_cotacao("libra")

        assert res.sucesso is False
        assert res.moeda_origem == "GBP"
        assert res.erro == "SERVICO_CAMBIO_INDISPONIVEL"

    def test_moeda_invalida_retorna_erro_amigavel_sem_excecao(self) -> None:
        client = ExchangeClient()
        res = client.consultar_cotacao("moeda_inexistente_123")
        assert res.sucesso is False
        assert res.erro is not None
        assert "ERR_UNSUPPORTED_CURRENCY" in res.erro

    @respx.mock
    def test_awesomeapi_503_para_moeda_nao_bce_ars_retorna_indisponibilidade(self) -> None:
        """
        Se a AwesomeAPI falhar com 503 para ARS/BTC e a Frankfurter retornar 404/422
        (pois o BCE não lista ARS/BTC), o erro deve ser SERVICO_CAMBIO_INDISPONIVEL
        e não ERR_UNSUPPORTED_CURRENCY.
        """
        respx.get("https://economia.awesomeapi.com.br/json/last/ARS-BRL").mock(
            return_value=httpx.Response(503, text="Service Unavailable")
        )
        respx.get("https://api.frankfurter.app/latest?from=ARS&to=BRL").mock(
            return_value=httpx.Response(404, json={"message": "not found"})
        )

        client = ExchangeClient(timeout_seconds=0.5, cache_ttl_seconds=60)
        res = client.consultar_cotacao("peso argentino")

        assert res.sucesso is False
        assert res.moeda_origem == "ARS"
        assert res.erro == "SERVICO_CAMBIO_INDISPONIVEL"

    @respx.mock
    def test_404_em_ambas_apis_para_codigo_iso_inexistente_retorna_unsupported(self) -> None:
        respx.get("https://economia.awesomeapi.com.br/json/last/XYZ-BRL").mock(
            return_value=httpx.Response(404, json={"status": 404})
        )
        respx.get("https://api.frankfurter.app/latest?from=XYZ&to=BRL").mock(
            return_value=httpx.Response(422, json={"message": "unprocessable"})
        )

        client = ExchangeClient(timeout_seconds=0.5, cache_ttl_seconds=60)
        res = client.consultar_cotacao("XYZ")

        assert res.sucesso is False
        assert res.erro is not None
        assert "ERR_UNSUPPORTED_CURRENCY" in res.erro
