"""Configuração de logging JSON estruturado com filtro de mascaramento de CPF (LGPD)."""

import json
import logging
import re
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.config.settings import settings

# Padrões de CPF: formatado (123.456.789-01) ou 11 dígitos isolados (12345678901)
_CPF_FORMATTED_RE = re.compile(r"\b(\d{3})\.(\d{3})\.(\d{3})-(\d{2})\b")
_CPF_DIGITS_RE = re.compile(r"(?<!\d)(\d{3})(\d{3})(\d{3})(\d{2})(?!\d)")


def mask_cpf_in_text(text: str) -> str:
    """Mascara CPFs em uma string para o padrão ***.456.789-**."""
    if not isinstance(text, str):
        return text
    masked = _CPF_FORMATTED_RE.sub(r"***. \2.\3-**".replace(" ", ""), text)
    masked = _CPF_DIGITS_RE.sub(r"***. \2.\3-**".replace(" ", ""), masked)
    return masked


def _mask_value(val: Any) -> Any:
    """Mascara recursivamente CPFs em strings, dicionários e listas."""
    if isinstance(val, str):
        return mask_cpf_in_text(val)
    if isinstance(val, dict):
        return {k: _mask_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_mask_value(item) for item in val]
    if isinstance(val, tuple):
        return tuple(_mask_value(item) for item in val)
    return val


class CPFMaskingFilter(logging.Filter):
    """Filtro de logging que mascara CPFs em msg, args e campos extras para conformidade LGPD."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = mask_cpf_in_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: _mask_value(v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(_mask_value(a) for a in record.args)

        for attr in ("details", "cpf", "event", "thread_id", "active_agent"):
            if hasattr(record, attr):
                setattr(record, attr, _mask_value(getattr(record, attr)))
        return True


class JSONFormatter(logging.Formatter):
    """Formata registros de log como objetos JSON estruturados em linha única (JSONL)."""

    def format(self, record: logging.LogRecord) -> str:
        # Garante que a mensagem formatada também tenha CPFs mascarados
        message = mask_cpf_in_text(record.getMessage())
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }

        for extra_field in ("thread_id", "active_agent", "event", "duration_ms", "details"):
            if hasattr(record, extra_field):
                payload[extra_field] = _mask_value(getattr(record, extra_field))

        if record.exc_info:
            payload["exception"] = mask_cpf_in_text(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "banco_agil", log_dir: Path | None = None) -> logging.Logger:
    """Configura e retorna um logger estruturado com filtro de CPF e rotação de arquivo."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level = getattr(logging, settings.log_level.upper(), logging.INFO)
    logger.setLevel(level)
    logger.propagate = False

    cpf_filter = CPFMaskingFilter()
    json_formatter = JSONFormatter()

    logger.addFilter(cpf_filter)

    # Handler stdout
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.addFilter(cpf_filter)
    stream_handler.setFormatter(json_formatter)
    logger.addHandler(stream_handler)

    # Handler de arquivo rotativo
    target_dir = log_dir if log_dir is not None else settings.log_dir
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            target_dir / "banco_agil.log",
            maxBytes=5 * 1024 * 1024,  # 5 MB
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.addFilter(cpf_filter)
        file_handler.setFormatter(json_formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Caso o diretório não possa ser criado em ambientes restritos, mantém apenas stdout
        pass

    return logger


logger = get_logger()
