"""Cliente HTTP resiliente para consulta de câmbio (AwesomeAPI + Fallback Frankfurter + TTLCache)."""

import threading

import httpx
from cachetools import TTLCache
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from src.config.logger import logger
from src.config.settings import settings
from src.domain.models import CotacaoMoeda, ValidationError
from src.domain.validators import normalizar_moeda

AWESOME_API_URL = "https://economia.awesomeapi.com.br/json/last/{moeda}-BRL"
FRANKFURTER_API_URL = "https://api.frankfurter.app/latest?from={moeda}&to=BRL"


class MoedaNaoSuportadaError(Exception):
    """Indica que a moeda retornou HTTP 404 na API de câmbio."""


class ExchangeClient:
    """
    Cliente de cotação de moedas em tempo real frente ao Real Brasileiro (BRL).
    - Primário: AwesomeAPI (`GET https://economia.awesomeapi.com.br/json/last/{MOEDA}-BRL`) com retry curto.
    - Fallback: Frankfurter API (`GET https://api.frankfurter.app/latest?from={MOEDA}&to=BRL`).
    - Cache TTL configurável (padrão 60s) via `cachetools.TTLCache`.
    - Nunca propaga exceção não tratada ao chamador; retorna sempre `CotacaoMoeda`.
    """

    def __init__(
        self,
        timeout_seconds: float | None = None,
        cache_ttl_seconds: int | None = None,
        cache_maxsize: int = 32,
    ) -> None:
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.fx_timeout_seconds
        )
        ttl = cache_ttl_seconds if cache_ttl_seconds is not None else settings.fx_cache_ttl_seconds
        self._cache: TTLCache[str, CotacaoMoeda] = TTLCache(maxsize=cache_maxsize, ttl=ttl)
        self._lock = threading.RLock()

    def limpar_cache(self) -> None:
        """Limpa todas as entradas do cache em memória de forma thread-safe."""
        with self._lock:
            self._cache.clear()

    def _fetch_awesomeapi(self, moeda: str) -> CotacaoMoeda:
        """Executa a chamada na AwesomeAPI com até 2 tentativas (1 retry curto) para erros de rede/5xx."""

        @retry(
            reraise=True,
            stop=stop_after_attempt(2),
            wait=wait_fixed(0.2),
            retry=retry_if_exception_type((httpx.RequestError, httpx.HTTPStatusError)),
        )
        def _do_request() -> dict:
            url = AWESOME_API_URL.format(moeda=moeda)
            with httpx.Client(timeout=self.timeout_seconds) as client:
                response = client.get(url)
                if response.status_code == 404:
                    raise MoedaNaoSuportadaError(f"Moeda '{moeda}' não encontrada na AwesomeAPI.")
                response.raise_for_status()
                return response.json()

        data = _do_request()
        pair_key = f"{moeda}BRL"
        payload = data.get(pair_key) or next(iter(data.values()), None)
        if not isinstance(payload, dict) or "bid" not in payload:
            raise ValueError("Payload inesperado da AwesomeAPI.")

        bid = float(payload["bid"])
        ask = float(payload.get("ask", bid))
        pct_change = float(payload["pctChange"]) if "pctChange" in payload else None

        return CotacaoMoeda(
            sucesso=True,
            moeda_origem=moeda,
            moeda_destino="BRL",
            nome_par=str(payload.get("name", f"{moeda}/BRL")),
            cotacao_compra=bid,
            cotacao_venda=ask,
            variacao_pct=pct_change,
            data_hora_cotacao=str(payload.get("create_date", "")),
            fonte="AwesomeAPI",
            erro=None,
        )

    def _fetch_frankfurter(self, moeda: str) -> CotacaoMoeda:
        """Executa a chamada de fallback na Frankfurter API."""
        url = FRANKFURTER_API_URL.format(moeda=moeda)
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.get(url)
            if response.status_code in (404, 422):
                raise MoedaNaoSuportadaError(f"Moeda '{moeda}' não encontrada na Frankfurter API.")
            response.raise_for_status()
            data = response.json()

        rates = data.get("rates", {})
        if not isinstance(rates, dict) or "BRL" not in rates:
            raise ValueError("Payload inesperado da Frankfurter API.")

        rate_brl = float(rates["BRL"])
        return CotacaoMoeda(
            sucesso=True,
            moeda_origem=moeda,
            moeda_destino="BRL",
            nome_par=f"{moeda}/BRL",
            cotacao_compra=rate_brl,
            cotacao_venda=rate_brl,
            variacao_pct=None,
            data_hora_cotacao=str(data.get("date", "")),
            fonte="Frankfurter",
            erro=None,
        )

    def consultar_cotacao(self, moeda_raw: str = "USD") -> CotacaoMoeda:
        """
        Consulta a cotação da moeda solicitada para BRL usando cache TTL,
        AwesomeAPI como fonte primária e Frankfurter como fallback automático.
        """
        try:
            moeda = normalizar_moeda(moeda_raw)
        except ValidationError as exc:
            return CotacaoMoeda(
                sucesso=False,
                moeda_origem=str(moeda_raw).strip().upper(),
                moeda_destino="BRL",
                erro=f"ERR_UNSUPPORTED_CURRENCY: {exc}",
            )

        with self._lock:
            cached = self._cache.get(moeda)
        if cached is not None:
            return cached

        # 1. Tentativa via AwesomeAPI (Primária)
        try:
            cotacao = self._fetch_awesomeapi(moeda)
            with self._lock:
                self._cache[moeda] = cotacao
            return cotacao
        except MoedaNaoSuportadaError:
            logger.info(
                f"Moeda {moeda} retornou 404 na AwesomeAPI; tentando fallback Frankfurter.",
                extra={"event": "fx_404_primary", "details": {"moeda": moeda}},
            )
            primary_404 = True
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning(
                f"Falha na AwesomeAPI para {moeda} ({exc}); acionando fallback Frankfurter.",
                extra={"event": "fx_fallback_triggered", "details": {"moeda": moeda, "error": str(exc)}},
            )
            primary_404 = False

        # 2. Tentativa via Frankfurter API (Fallback)
        try:
            cotacao = self._fetch_frankfurter(moeda)
            with self._lock:
                self._cache[moeda] = cotacao
            return cotacao
        except MoedaNaoSuportadaError:
            if primary_404:
                return CotacaoMoeda(
                    sucesso=False,
                    moeda_origem=moeda,
                    moeda_destino="BRL",
                    erro="ERR_UNSUPPORTED_CURRENCY: Moeda não encontrada nas fontes de cotação.",
                )
            # A API primária falhou por rede/5xx e o BCE (Frankfurter) não lista esta moeda (ex.: ARS, BTC)
            return CotacaoMoeda(
                sucesso=False,
                moeda_origem=moeda,
                moeda_destino="BRL",
                erro="SERVICO_CAMBIO_INDISPONIVEL",
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.error(
                f"Falha total na consulta de câmbio para {moeda}: {exc}",
                extra={"event": "fx_api_down", "details": {"moeda": moeda, "error": str(exc)}},
            )
            if primary_404:
                return CotacaoMoeda(
                    sucesso=False,
                    moeda_origem=moeda,
                    moeda_destino="BRL",
                    erro="ERR_UNSUPPORTED_CURRENCY: Moeda não suportada.",
                )
            return CotacaoMoeda(
                sucesso=False,
                moeda_origem=moeda,
                moeda_destino="BRL",
                erro="SERVICO_CAMBIO_INDISPONIVEL",
            )
