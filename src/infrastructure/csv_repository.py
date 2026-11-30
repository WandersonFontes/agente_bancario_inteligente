"""Repositório thread/process-safe para manipulação atômica dos arquivos CSV do Banco Ágil."""

import csv
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from filelock import FileLock

from src.config.logger import logger
from src.config.settings import settings
from src.domain.credit_policy import avaliar_solicitacao_limite, encontrar_faixa_por_score
from src.domain.models import (
    Cliente,
    FaixaScore,
    ResultadoAvaliacaoCredito,
    SolicitacaoAumentoLimite,
    StatusPedido,
    ValidationError,
)
from src.domain.validators import normalizar_e_validar_entradas, validar_e_normalizar_cpf

_CLIENTES_FIELDNAMES = ["cpf", "nome", "data_nascimento", "score", "limite_atual"]
_SCORE_LIMITE_FIELDNAMES = ["score_minimo", "score_maximo", "limite_maximo_permitido"]
_SOLICITACOES_FIELDNAMES = [
    "cpf_cliente",
    "data_hora_solicitacao",
    "limite_atual",
    "novo_limite_solicitado",
    "status_pedido",
]

_DEMO_CLIENTES_SEED: list[dict[str, str]] = [
    {
        "cpf": "12345678901",
        "nome": "Ana Beatriz Souza",
        "data_nascimento": "1990-05-15",
        "score": "420",
        "limite_atual": "2000.00",
    },
    {
        "cpf": "23456789012",
        "nome": "Bruno Henrique Lima",
        "data_nascimento": "1985-10-20",
        "score": "760",
        "limite_atual": "7500.00",
    },
    {
        "cpf": "34567890123",
        "nome": "Carla Mendes Rocha",
        "data_nascimento": "1995-01-08",
        "score": "250",
        "limite_atual": "800.00",
    },
    {
        "cpf": "01928374650",
        "nome": "Diego Alves Ferreira",
        "data_nascimento": "1978-12-30",
        "score": "890",
        "limite_atual": "15000.00",
    },
]

_DEMO_SCORE_LIMITE_SEED: list[dict[str, str]] = [
    {"score_minimo": "0", "score_maximo": "299", "limite_maximo_permitido": "1000.00"},
    {"score_minimo": "300", "score_maximo": "499", "limite_maximo_permitido": "2500.00"},
    {"score_minimo": "500", "score_maximo": "699", "limite_maximo_permitido": "5000.00"},
    {"score_minimo": "700", "score_maximo": "849", "limite_maximo_permitido": "12000.00"},
    {"score_minimo": "850", "score_maximo": "1000", "limite_maximo_permitido": "30000.00"},
]

# Timezone padrão de Brasília (UTC-3)
_TZ_BRT = timezone(timedelta(hours=-3))


class CSVRepositoryError(Exception):
    """Exceção base para erros de persistência e leitura de CSV."""


class ClienteNaoEncontradoError(CSVRepositoryError):
    """Exceção lançada quando um CPF não é localizado em clientes.csv."""


class CSVRepository:
    """
    Gerencia leituras e escritas nos arquivos CSV utilizando `FileLock` (.lock)
    e substituição atômica via arquivo temporário (`.tmp` + `os.replace`).
    Preserva estritamente zeros à esquerda em CPFs tratando-os sempre como `str`.
    """

    def __init__(
        self,
        data_dir: Path | str | None = None,
        lock_timeout: float | None = None,
    ) -> None:
        base_dir = Path(data_dir) if data_dir is not None else settings.data_dir
        self.data_dir = base_dir
        self.lock_timeout = lock_timeout if lock_timeout is not None else settings.file_lock_timeout

        self.clientes_path = self.data_dir / "clientes.csv"
        self.score_limite_path = self.data_dir / "score_limite.csv"
        self.solicitacoes_path = self.data_dir / "solicitacoes_aumento_limite.csv"

    def _get_lock(self, csv_path: Path) -> FileLock:
        """Retorna um FileLock associado ao caminho do arquivo CSV."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        lock_path = csv_path.with_suffix(csv_path.suffix + ".lock")
        return FileLock(str(lock_path), timeout=self.lock_timeout)

    def _read_rows_unlocked(self, csv_path: Path) -> list[dict[str, str]]:
        """Lê todas as linhas de um CSV como dicionários de strings (deve ser chamado sob lock)."""
        if not csv_path.exists():
            raise FileNotFoundError(f"Arquivo CSV não encontrado: {csv_path}")

        with csv_path.open(mode="r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [dict(row) for row in reader]

    def _write_rows_atomic_unlocked(
        self,
        csv_path: Path,
        fieldnames: list[str],
        rows: list[dict[str, str]],
    ) -> None:
        """Grava todas as linhas em um arquivo `.tmp` e executa `os.replace` atômico (sob lock)."""
        tmp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
        with tmp_path.open(mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, csv_path)

    @staticmethod
    def _row_to_cliente(row: dict[str, str]) -> Cliente:
        """Converte uma linha bruta de clientes.csv em entidade Cliente."""
        return Cliente(
            cpf=str(row["cpf"]).strip(),
            nome=str(row["nome"]).strip(),
            data_nascimento=str(row["data_nascimento"]).strip(),
            score=int(row["score"]),
            limite_atual=float(row["limite_atual"]),
        )

    @staticmethod
    def _cliente_to_row(cliente: Cliente) -> dict[str, str]:
        """Converte uma entidade Cliente para dicionário de strings pronto para CSV."""
        return {
            "cpf": str(cliente.cpf),
            "nome": cliente.nome,
            "data_nascimento": cliente.data_nascimento,
            "score": str(cliente.score),
            "limite_atual": f"{cliente.limite_atual:.2f}",
        }

    def buscar_cliente(self, cpf: str) -> Cliente | None:
        """
        Busca um cliente pelo CPF em `clientes.csv`.
        Aceita CPF com ou sem pontuação e preserva zeros à esquerda.
        Retorna `None` caso o CPF não seja encontrado.
        """
        cpf_limpo = validar_e_normalizar_cpf(cpf)
        lock = self._get_lock(self.clientes_path)
        with lock:
            rows = self._read_rows_unlocked(self.clientes_path)

        for row in rows:
            if str(row.get("cpf", "")).strip() == cpf_limpo:
                return self._row_to_cliente(row)
        return None

    def autenticar(self, cpf: str, data_nasc: str) -> Cliente | None:
        """
        Autentica um cliente validando CPF e data de nascimento contra `clientes.csv`.

        Args:
            cpf: CPF bruto ou limpo (11 dígitos).
            data_nasc: Data de nascimento em `DD/MM/YYYY`, `DD-MM-YYYY`, `DD.MM.YYYY` ou `YYYY-MM-DD`.

        Returns:
            Instância de `Cliente` se o par (CPF, data_nascimento) coincidir, ou `None` se não conferir.

        Raises:
            ValidationError: Se o CPF não tiver 11 dígitos ou a data tiver formato inválido.
        """
        cpf_limpo, dob_iso = normalizar_e_validar_entradas(cpf, data_nasc)
        cliente = self.buscar_cliente(cpf_limpo)
        if cliente is not None and cliente.data_nascimento == dob_iso:
            logger.info(
                f"Cliente {cpf_limpo} autenticado com sucesso.",
                extra={"event": "auth_success", "details": {"cpf": cpf_limpo}},
            )
            return cliente

        logger.info(
            f"Falha de autenticação para CPF {cpf_limpo}.",
            extra={"event": "auth_failure", "details": {"cpf": cpf_limpo}},
        )
        return None

    def atualizar_score(self, cpf: str, novo_score: int) -> Cliente:
        """
        Atualiza o score de um cliente em `clientes.csv` de forma atômica sob FileLock.

        Raises:
            ValidationError: Se o CPF for inválido ou `novo_score` estiver fora de [0, 1000].
            ClienteNaoEncontradoError: Se o CPF não existir na base.
        """
        cpf_limpo = validar_e_normalizar_cpf(cpf)
        if (
            isinstance(novo_score, bool)
            or not isinstance(novo_score, int)
            or not (0 <= novo_score <= 1000)
        ):
            raise ValidationError("O novo score deve ser um número inteiro entre 0 e 1000.")

        lock = self._get_lock(self.clientes_path)
        with lock:
            rows = self._read_rows_unlocked(self.clientes_path)
            cliente_atualizado: Cliente | None = None
            novas_linhas: list[dict[str, str]] = []

            for row in rows:
                if str(row.get("cpf", "")).strip() == cpf_limpo:
                    cli = self._row_to_cliente(row)
                    cli.score = novo_score
                    cliente_atualizado = cli
                    novas_linhas.append(self._cliente_to_row(cli))
                else:
                    novas_linhas.append(row)

            if cliente_atualizado is None:
                raise ClienteNaoEncontradoError(f"Cliente com CPF {cpf_limpo} não encontrado.")

            self._write_rows_atomic_unlocked(
                self.clientes_path,
                _CLIENTES_FIELDNAMES,
                novas_linhas,
            )

        logger.info(
            f"Score atualizado para CPF {cpf_limpo}: {novo_score}",
            extra={"event": "score_updated", "details": {"cpf": cpf_limpo, "novo_score": novo_score}},
        )
        return cliente_atualizado

    def atualizar_limite(self, cpf: str, novo_limite: float) -> Cliente:
        """
        Atualiza o `limite_atual` de um cliente em `clientes.csv` de forma atômica sob FileLock.

        Raises:
            ValidationError: Se o CPF for inválido ou `novo_limite < 0`.
            ClienteNaoEncontradoError: Se o CPF não existir na base.
        """
        cpf_limpo = validar_e_normalizar_cpf(cpf)
        if isinstance(novo_limite, bool) or novo_limite < 0:
            raise ValidationError("O novo limite não pode ser negativo.")

        lock = self._get_lock(self.clientes_path)
        with lock:
            rows = self._read_rows_unlocked(self.clientes_path)
            cliente_atualizado: Cliente | None = None
            novas_linhas: list[dict[str, str]] = []

            for row in rows:
                if str(row.get("cpf", "")).strip() == cpf_limpo:
                    cli = self._row_to_cliente(row)
                    cli.limite_atual = round(float(novo_limite), 2)
                    cliente_atualizado = cli
                    novas_linhas.append(self._cliente_to_row(cli))
                else:
                    novas_linhas.append(row)

            if cliente_atualizado is None:
                raise ClienteNaoEncontradoError(f"Cliente com CPF {cpf_limpo} não encontrado.")

            self._write_rows_atomic_unlocked(
                self.clientes_path,
                _CLIENTES_FIELDNAMES,
                novas_linhas,
            )

        logger.info(
            f"Limite atualizado para CPF {cpf_limpo}: R$ {novo_limite:.2f}",
            extra={"event": "limit_updated", "details": {"cpf": cpf_limpo, "novo_limite": novo_limite}},
        )
        return cliente_atualizado

    def listar_faixas_score(self) -> list[FaixaScore]:
        """Lê todas as faixas configuradas em `score_limite.csv` sob FileLock."""
        lock = self._get_lock(self.score_limite_path)
        with lock:
            rows = self._read_rows_unlocked(self.score_limite_path)

        return [
            FaixaScore(
                score_minimo=int(r["score_minimo"]),
                score_maximo=int(r["score_maximo"]),
                limite_maximo_permitido=float(r["limite_maximo_permitido"]),
            )
            for r in rows
        ]

    def buscar_teto_por_score(self, score: int) -> float:
        """
        Retorna o `limite_maximo_permitido` em `score_limite.csv` correspondente ao score informado.

        Raises:
            ValidationError: Se o score for inválido ou não estiver coberto pela tabela.
        """
        faixas = self.listar_faixas_score()
        faixa = encontrar_faixa_por_score(score, faixas)
        return faixa.limite_maximo_permitido

    def _criar_solicitacao_pendente_unlocked(
        self,
        cpf_limpo: str,
        limite_atual: float,
        novo_limite_solicitado: float,
        data_hora_solicitacao: str | None = None,
    ) -> SolicitacaoAumentoLimite:
        """Persiste uma solicitação com `status_pedido = 'pendente'` (deve ser chamado sob lock)."""
        timestamp = (
            data_hora_solicitacao
            if data_hora_solicitacao is not None
            else datetime.now(_TZ_BRT).isoformat(timespec="microseconds")
        )
        solicitacao = SolicitacaoAumentoLimite(
            cpf_cliente=cpf_limpo,
            data_hora_solicitacao=timestamp,
            limite_atual=round(float(limite_atual), 2),
            novo_limite_solicitado=round(float(novo_limite_solicitado), 2),
            status_pedido="pendente",
        )
        rows = (
            self._read_rows_unlocked(self.solicitacoes_path) if self.solicitacoes_path.exists() else []
        )
        rows.append(
            {
                "cpf_cliente": solicitacao.cpf_cliente,
                "data_hora_solicitacao": solicitacao.data_hora_solicitacao,
                "limite_atual": f"{solicitacao.limite_atual:.2f}",
                "novo_limite_solicitado": f"{solicitacao.novo_limite_solicitado:.2f}",
                "status_pedido": solicitacao.status_pedido,
            }
        )
        self._write_rows_atomic_unlocked(
            self.solicitacoes_path,
            _SOLICITACOES_FIELDNAMES,
            rows,
        )
        return solicitacao

    def _atualizar_status_solicitacao_unlocked(
        self,
        cpf_limpo: str,
        data_hora_solicitacao: str,
        novo_status: StatusPedido,
    ) -> SolicitacaoAumentoLimite:
        """Atualiza o `status_pedido` de uma solicitação existente (deve ser chamado sob lock)."""
        rows = self._read_rows_unlocked(self.solicitacoes_path)
        solicitacao_atualizada: SolicitacaoAumentoLimite | None = None
        target_idx: int | None = None

        for idx, row in enumerate(rows):
            if (
                str(row.get("cpf_cliente", "")).strip() == cpf_limpo
                and str(row.get("data_hora_solicitacao", "")).strip() == data_hora_solicitacao
            ):
                target_idx = idx

        if target_idx is not None:
            row_copy = dict(rows[target_idx])
            row_copy["status_pedido"] = novo_status
            rows[target_idx] = row_copy
            solicitacao_atualizada = SolicitacaoAumentoLimite(
                cpf_cliente=cpf_limpo,
                data_hora_solicitacao=data_hora_solicitacao,
                limite_atual=float(row_copy["limite_atual"]),
                novo_limite_solicitado=float(row_copy["novo_limite_solicitado"]),
                status_pedido=novo_status,
            )

        if solicitacao_atualizada is None:
            raise CSVRepositoryError(
                f"Solicitação não encontrada para CPF {cpf_limpo} em {data_hora_solicitacao}."
            )

        self._write_rows_atomic_unlocked(
            self.solicitacoes_path,
            _SOLICITACOES_FIELDNAMES,
            rows,
        )
        return solicitacao_atualizada

    def criar_solicitacao_pendente(
        self,
        cpf_cliente: str,
        limite_atual: float,
        novo_limite_solicitado: float,
        data_hora_solicitacao: str | None = None,
    ) -> SolicitacaoAumentoLimite:
        """
        Registra uma nova solicitação de aumento de limite com `status_pedido = 'pendente'`
        em `solicitacoes_aumento_limite.csv` usando escrita atômica sob FileLock.
        """
        cpf_limpo = validar_e_normalizar_cpf(cpf_cliente)
        lock = self._get_lock(self.solicitacoes_path)
        with lock:
            return self._criar_solicitacao_pendente_unlocked(
                cpf_limpo=cpf_limpo,
                limite_atual=limite_atual,
                novo_limite_solicitado=novo_limite_solicitado,
                data_hora_solicitacao=data_hora_solicitacao,
            )

    def atualizar_status_solicitacao(
        self,
        cpf_cliente: str,
        data_hora_solicitacao: str,
        novo_status: StatusPedido,
    ) -> SolicitacaoAumentoLimite:
        """
        Atualiza o `status_pedido` ('pendente', 'aprovado', 'rejeitado') de uma solicitação
        identificada por `(cpf_cliente, data_hora_solicitacao)` de forma atômica sob FileLock.

        Raises:
            ValidationError: Se o status não for um dos valores válidos.
            CSVRepositoryError: Se a solicitação não for encontrada.
        """
        if novo_status not in ("pendente", "aprovado", "rejeitado"):
            raise ValidationError(
                f"Status de pedido inválido: '{novo_status}'. Use 'pendente', 'aprovado' ou 'rejeitado'."
            )

        cpf_limpo = validar_e_normalizar_cpf(cpf_cliente)
        lock = self._get_lock(self.solicitacoes_path)
        with lock:
            return self._atualizar_status_solicitacao_unlocked(
                cpf_limpo=cpf_limpo,
                data_hora_solicitacao=data_hora_solicitacao,
                novo_status=novo_status,
            )

    def listar_clientes(self) -> list[Cliente]:
        """Retorna todos os clientes cadastrados em `clientes.csv` sob FileLock."""
        lock = self._get_lock(self.clientes_path)
        with lock:
            rows = self._read_rows_unlocked(self.clientes_path)
        return [self._row_to_cliente(row) for row in rows]

    def restaurar_dados_demonstracao(self) -> None:
        """
        Restaura atomicamente os 3 arquivos CSV para o estado canônico de demonstração
        sob locks ordenados (`clientes` -> `score_limite` -> `solicitacoes`).
        """
        lock_clientes = self._get_lock(self.clientes_path)
        lock_scores = self._get_lock(self.score_limite_path)
        lock_solicitacoes = self._get_lock(self.solicitacoes_path)

        with lock_clientes, lock_scores, lock_solicitacoes:
            self._write_rows_atomic_unlocked(
                self.clientes_path,
                _CLIENTES_FIELDNAMES,
                [dict(r) for r in _DEMO_CLIENTES_SEED],
            )
            self._write_rows_atomic_unlocked(
                self.score_limite_path,
                _SCORE_LIMITE_FIELDNAMES,
                [dict(r) for r in _DEMO_SCORE_LIMITE_SEED],
            )
            self._write_rows_atomic_unlocked(
                self.solicitacoes_path,
                _SOLICITACOES_FIELDNAMES,
                [],
            )

        logger.info("Dados de demonstração dos arquivos CSV restaurados para o estado inicial.")

    def processar_solicitacao_aumento(
        self,
        cpf: str,
        novo_limite_solicitado: float,
        data_hora_solicitacao: str | None = None,
    ) -> tuple[ResultadoAvaliacaoCredito, SolicitacaoAumentoLimite, Cliente]:
        """
        Executa de forma coesa e atômica sob locks ordenados (`clientes` -> `score_limite` -> `solicitacoes`):
        1. Busca o cliente atualizado e a faixa de teto correspondente ao seu score.
        2. Valida e avalia a elegibilidade do `novo_limite_solicitado` (sem sujar o CSV se inválido).
        3. Cria formalmente a solicitação como `'pendente'` e a transiciona para `'aprovado'` ou `'rejeitado'`.
        4. Caso `'aprovado'`, atualiza imediatamente o `limite_atual` em `clientes.csv` na mesma transação.
        """
        cpf_limpo = validar_e_normalizar_cpf(cpf)
        lock_clientes = self._get_lock(self.clientes_path)
        lock_scores = self._get_lock(self.score_limite_path)
        lock_solicitacoes = self._get_lock(self.solicitacoes_path)

        with lock_clientes, lock_scores, lock_solicitacoes:
            clientes_rows = self._read_rows_unlocked(self.clientes_path)
            cliente_atual: Cliente | None = None
            cliente_idx: int | None = None
            for idx, row in enumerate(clientes_rows):
                if str(row.get("cpf", "")).strip() == cpf_limpo:
                    cliente_atual = self._row_to_cliente(row)
                    cliente_idx = idx
                    break

            if cliente_atual is None or cliente_idx is None:
                raise ClienteNaoEncontradoError(f"Cliente com CPF {cpf_limpo} não encontrado.")

            score_rows = self._read_rows_unlocked(self.score_limite_path)
            faixas = [
                FaixaScore(
                    score_minimo=int(r["score_minimo"]),
                    score_maximo=int(r["score_maximo"]),
                    limite_maximo_permitido=float(r["limite_maximo_permitido"]),
                )
                for r in score_rows
            ]
            faixa = encontrar_faixa_por_score(cliente_atual.score, faixas)

            avaliacao = avaliar_solicitacao_limite(
                cliente=cliente_atual,
                novo_limite_solicitado=round(float(novo_limite_solicitado), 2),
                teto_faixa=faixa.limite_maximo_permitido,
            )

            # 1. Registra formalmente o pedido como 'pendente' em solicitacoes_aumento_limite.csv
            sol_pendente = self._criar_solicitacao_pendente_unlocked(
                cpf_limpo=cpf_limpo,
                limite_atual=cliente_atual.limite_atual,
                novo_limite_solicitado=novo_limite_solicitado,
                data_hora_solicitacao=data_hora_solicitacao,
            )

            # 2. Transiciona o status de 'pendente' para 'aprovado' ou 'rejeitado' sob o mesmo lock
            solicitacao = self._atualizar_status_solicitacao_unlocked(
                cpf_limpo=cpf_limpo,
                data_hora_solicitacao=sol_pendente.data_hora_solicitacao,
                novo_status=avaliacao.status,
            )

            cliente_final = cliente_atual
            if avaliacao.status == "aprovado":
                cliente_atual.limite_atual = round(float(novo_limite_solicitado), 2)
                clientes_rows[cliente_idx] = self._cliente_to_row(cliente_atual)
                self._write_rows_atomic_unlocked(
                    self.clientes_path,
                    _CLIENTES_FIELDNAMES,
                    clientes_rows,
                )
                cliente_final = cliente_atual

        logger.info(
            f"Solicitação de limite processada para CPF {cpf_limpo}: {avaliacao.status} "
            f"(R$ {novo_limite_solicitado:.2f})",
            extra={
                "event": "limit_request_processed",
                "details": {
                    "cpf": cpf_limpo,
                    "status": avaliacao.status,
                    "novo_limite": round(float(novo_limite_solicitado), 2),
                },
            },
        )
        return avaliacao, solicitacao, cliente_final

    def listar_solicitacoes(self, cpf_cliente: str | None = None) -> list[SolicitacaoAumentoLimite]:
        """Lista as solicitações registradas em `solicitacoes_aumento_limite.csv`."""
        lock = self._get_lock(self.solicitacoes_path)
        with lock:
            if not self.solicitacoes_path.exists():
                return []
            rows = self._read_rows_unlocked(self.solicitacoes_path)

        cpf_filtro = validar_e_normalizar_cpf(cpf_cliente) if cpf_cliente else None
        resultado: list[SolicitacaoAumentoLimite] = []
        for r in rows:
            cpf_row = str(r["cpf_cliente"]).strip()
            if cpf_filtro and cpf_row != cpf_filtro:
                continue
            resultado.append(
                SolicitacaoAumentoLimite(
                    cpf_cliente=cpf_row,
                    data_hora_solicitacao=str(r["data_hora_solicitacao"]).strip(),
                    limite_atual=float(r["limite_atual"]),
                    novo_limite_solicitado=float(r["novo_limite_solicitado"]),
                    status_pedido=str(r["status_pedido"]).strip(),  # type: ignore[arg-type]
                )
            )
        return resultado
