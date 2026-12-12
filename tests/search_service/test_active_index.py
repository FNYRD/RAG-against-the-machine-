"""Tests de SearchService.active_index (bloque 14, search service, en4 / p6)."""
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from src.logs.run_log import (RunLog)
from src.services.search_service import (SearchService)
from src.store.storekeeper import (StoreKeeper)
from src.shared.models import (SearchInput, ActiveIndexInput, ActiveIndexOutput)


def consultar(run_log: RunLog, processed_dir: str) -> ActiveIndexOutput:
    """Pregunta a un servicio nuevo si hay índice activo."""
    return SearchService(run_log).active_index(
        ActiveIndexInput(processed_dir=processed_dir))


def test_devuelve_active_index_output(
        processed_dir: str, indice_lexico: str, run_log: RunLog) -> None:
    """outputs: active_index -> ActiveIndexOutput(active: bool, failure: Optional[str])."""
    salida: ActiveIndexOutput = consultar(run_log, processed_dir)
    assert isinstance(salida, ActiveIndexOutput)
    assert isinstance(salida.active, bool)


def test_con_indice_activo(
        processed_dir: str, indice_lexico: str, run_log: RunLog) -> None:
    """outputs: con una versión activa legible -> active True y failure None."""
    salida: ActiveIndexOutput = consultar(run_log, processed_dir)
    assert (salida.active, salida.failure) == (True, None)


@pytest.mark.parametrize("crear_carpeta", [False, True])
def test_sin_indice(processed_dir: str, run_log: RunLog,
                    crear_carpeta: bool) -> None:
    """outputs: carpeta procesada ausente o vacía -> active False y failure None."""
    if crear_carpeta:
        Path(processed_dir).mkdir(parents=True)
    salida: ActiveIndexOutput = consultar(run_log, processed_dir)
    assert (salida.active, salida.failure) == (False, None)


def test_sin_indice_no_crea_la_carpeta_procesada(
        processed_dir: str, run_log: RunLog) -> None:
    """definition p6: preguntar por el índice no escribe nada en disco."""
    consultar(run_log, processed_dir)
    assert not Path(processed_dir).exists()


def test_version_que_no_carga_da_su_motivo(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """delivers en4: si la última versión nueva no cargó, failure es el motivo de StoreKeeper (spec 4.7)."""
    servicio: SearchService = SearchService(run_log)
    servicio.search(SearchInput(k=1, query="scheduler", method="lexical",
                                processed_dir=processed_dir))
    motivo: str = ayuda.romper_puntero(processed_dir)
    salida: ActiveIndexOutput = servicio.active_index(
        ActiveIndexInput(processed_dir=processed_dir))
    assert salida.failure == motivo


@pytest.mark.parametrize("valor", [None, 7, b"data/processed",
                                   Path("data/processed")])
def test_active_index_input_estricto(valor: Any) -> None:
    """outputs: ActiveIndexInput es estricto, un tipo no aceptado lanza ValidationError."""
    with pytest.raises(ValidationError):
        ActiveIndexInput(processed_dir=valor)
