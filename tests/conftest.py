"""Fixtures compartilhadas para os testes automatizados do Banco Ágil."""

from pathlib import Path

import pytest

from src.infrastructure.csv_repository import CSVRepository

CLIENTES_CSV_FIXTURE = """cpf,nome,data_nascimento,score,limite_atual
12345678901,Ana Beatriz Souza,1990-05-15,420,2000.00
23456789012,Bruno Henrique Lima,1985-10-20,760,7500.00
34567890123,Carla Mendes Rocha,1995-01-08,250,800.00
01928374650,Diego Alves Ferreira,1978-12-30,890,15000.00
"""

SCORE_LIMITE_CSV_FIXTURE = """score_minimo,score_maximo,limite_maximo_permitido
0,299,1000.00
300,499,2500.00
500,699,5000.00
700,849,12000.00
850,1000,30000.00
"""

SOLICITACOES_CSV_FIXTURE = """cpf_cliente,data_hora_solicitacao,limite_atual,novo_limite_solicitado,status_pedido
"""


@pytest.fixture()
def temp_data_dir(tmp_path: Path) -> Path:
    """Cria um diretório temporário contendo os 3 CSVs de fixture."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    (data_dir / "clientes.csv").write_text(CLIENTES_CSV_FIXTURE, encoding="utf-8")
    (data_dir / "score_limite.csv").write_text(SCORE_LIMITE_CSV_FIXTURE, encoding="utf-8")
    (data_dir / "solicitacoes_aumento_limite.csv").write_text(
        SOLICITACOES_CSV_FIXTURE, encoding="utf-8"
    )
    return data_dir


@pytest.fixture()
def csv_repo(temp_data_dir: Path) -> CSVRepository:
    """Retorna uma instância de CSVRepository apontando para os CSVs temporários."""
    return CSVRepository(data_dir=temp_data_dir, lock_timeout=2.0)
