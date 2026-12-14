"""Tests de SearchService.search (bloque 14, search service).

Intentan romper la búsqueda con casos del flujo real: queries del corpus
vllm-0.10.1, límites de k frente a N, caché, índice ausente o roto, parte
semántica fallida y reindexado entre búsquedas.
"""
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List

import pytest
from pydantic import ValidationError
from src.indexing.embedder import (Embedder)
from src.logs.run_log import (RunLog)
from src.retrieval.bm25_ranking import (Bm25Ranking)
from src.retrieval.hybrid_ranking import (HybridRanking)
from src.retrieval.semantic_ranking import (SemanticRanking)
from src.services.search_service import (SearchService)
from src.store.storekeeper import (StoreKeeper)
from src.shared.defaults import (MISSING_MODEL_MESSAGE, CHUNKS_FILE, BM25_FILE, VECTORS_FILE, CACHE_DIR)
from src.shared.models import (SearchInput, SearchOutput, MinimalSource, LoadVersionInput)

RUN_INDEX_FIRST: str = "run index first"
SIN_TERMINOS: str = "no indexed term matches the query"
SIN_VECTORES: str = "embeddings not computed yet"


def buscar(servicio: SearchService, processed_dir: str, query: str, k: int,
           metodo: str = "lexical") -> List[MinimalSource]:
    """Ejecuta search y devuelve sus fuentes."""
    salida: SearchOutput = servicio.search(SearchInput(
        k=k, query=query, method=metodo, processed_dir=processed_dir))
    return salida.sources


# ---------------------------------------------------------------- outputs

def test_search_devuelve_search_output_con_minimal_source(
        processed_dir: str, indice_lexico: str, run_log: RunLog) -> None:
    """outputs: SearchService.search -> SearchOutput(sources: List[MinimalSource])."""
    salida: SearchOutput = SearchService(run_log).search(SearchInput(
        k=2, query="fp8 quantization", method="lexical",
        processed_dir=processed_dir))
    assert isinstance(salida, SearchOutput)
    assert isinstance(salida.sources, list)
    assert all(isinstance(f, MinimalSource) for f in salida.sources)


def test_k_cero_devuelve_lista_vacia(
        processed_dir: str, indice_lexico: str, run_log: RunLog) -> None:
    """outputs: SearchService.search, k = 0 gives []."""
    assert buscar(SearchService(run_log), processed_dir, "scheduler", 0) == []


def test_servicio_creado_antes_del_indice_lo_encuentra_despues(
        processed_dir: str, run_log: RunLog, ayuda: Any) -> None:
    """outputs: SearchService, creating it reads nothing (secuencia sin índice -> índice)."""
    servicio: SearchService = SearchService(run_log)
    with pytest.raises(FileNotFoundError, match=RUN_INDEX_FIRST):
        buscar(servicio, processed_dir, "scheduler", 1)
    ayuda.indexar_lexico(processed_dir)
    fuentes: List[MinimalSource] = buscar(servicio, processed_dir,
                                          "scheduler", 1)
    assert [f.file_path for f in fuentes] == [ayuda.RUTA_ENGINE]


# ------------------------------------------------ acceptance MUST 1: ranking

def test_lexico_coincide_con_bm25_ranking(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        oraculo: Any) -> None:
    """acceptance MUST 1: lexical devuelve las fuentes en el orden de Bm25Ranking (bloque 11)."""
    query: str = "how do I enable fp8 quantization in the vllm server"
    esperado: List[MinimalSource] = oraculo.lexico(processed_dir, query, 3)
    assert buscar(SearchService(run_log), processed_dir, query, 3) == esperado


def test_semantico_coincide_con_semantic_ranking(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        oraculo: Any, embedder_contado: Any) -> None:
    """acceptance MUST 1: semantic devuelve las fuentes en el orden de SemanticRanking (bloque 12)."""
    query: str = "which engine class runs the vllm request scheduler"
    esperado: List[MinimalSource] = oraculo.semantico(processed_dir, query, 3)
    assert buscar(SearchService(run_log), processed_dir, query, 3,
                  "semantic") == esperado


def test_hibrido_coincide_con_hybrid_ranking(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        oraculo: Any, embedder_contado: Any) -> None:
    """acceptance MUST 1: hybrid devuelve las fuentes en el orden de HybridRanking (bloque 13)."""
    query: str = "torch version required by vllm with CUDA"
    esperado: List[MinimalSource] = oraculo.hibrido(processed_dir, query, 3)
    assert buscar(SearchService(run_log), processed_dir, query, 3,
                  "hybrid") == esperado


def test_lexico_solo_devuelve_chunks_con_palabras_de_la_query(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 1: con k = N, lexical no rellena con chunks sin palabras de la query."""
    fuentes: List[MinimalSource] = buscar(
        SearchService(run_log), processed_dir, "fp8 quantization",
        ayuda.N_CHUNKS)
    assert {f.file_path for f in fuentes} == {ayuda.RUTA_FP8}
    assert len(fuentes) == 2


@pytest.mark.parametrize("metodo", ["lexical", "semantic", "hybrid"])
def test_k_mayor_que_n_devuelve_como_maximo_n(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        ayuda: Any, embedder_contado: Any, metodo: str) -> None:
    """acceptance MUST 1: como mucho min(k, N) fuentes; "vllm" está en los N chunks."""
    fuentes: List[MinimalSource] = buscar(
        SearchService(run_log), processed_dir, "vllm", 10, metodo)
    assert len(fuentes) == ayuda.N_CHUNKS


def test_fuente_de_2000_caracteres_se_devuelve_sin_recortar(
        processed_dir: str, indice_chunk_maximo: str, run_log: RunLog) -> None:
    """prohibitions 2 / constraints 2: la fuente más ancha posible (2000) sale entera y nunca más ancha."""
    fuentes: List[MinimalSource] = buscar(
        SearchService(run_log), processed_dir, "tensor parallel", 1)
    assert len(fuentes) == 1
    ancho: int = (fuentes[0].last_character_index
                  - fuentes[0].first_character_index)
    assert ancho == 2000


# ------------------------------------------------ acceptance MUST 1: caché

def test_acierto_de_cache_no_carga_el_indice(
        processed_dir: str, indice_lexico: str, tmp_path: Path) -> None:
    """acceptance MUST 1: con acierto de caché vuelve la misma lista sin cargar el índice (spec 4.8)."""
    primero: List[MinimalSource] = buscar(
        SearchService(RunLog(str(tmp_path / "logs1"), "search")),
        processed_dir, "fp8 quantization", 2)
    version: Path = Path(processed_dir) / indice_lexico
    (version / CHUNKS_FILE).write_text("{", encoding="utf-8")
    (version / BM25_FILE).write_text("{", encoding="utf-8")
    segundo: List[MinimalSource] = buscar(
        SearchService(RunLog(str(tmp_path / "logs2"), "search")),
        processed_dir, "fp8 quantization", 2)
    assert segundo == primero


def test_acierto_de_cache_semantico_no_crea_embedder(
        processed_dir: str, indice_completo: str, tmp_path: Path,
        embedder_contado: Any) -> None:
    """acceptance MUST 1 / definition c1: el acierto de caché vuelve antes de convertir la query."""
    query: str = "fp8 checkpoint on the vllm server"
    buscar(SearchService(RunLog(str(tmp_path / "logs1"), "search")),
           processed_dir, query, 2, "semantic")
    embedder_contado.creados = 0
    buscar(SearchService(RunLog(str(tmp_path / "logs2"), "search")),
           processed_dir, query, 2, "semantic")
    assert embedder_contado.creados == 0


def test_cache_no_mezcla_metodos(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        oraculo: Any, embedder_contado: Any) -> None:
    """constraints 13: la clave de caché incluye el método; semantic no recibe la entrada de lexical."""
    query: str = "requirements torch xformers vllm"
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, query, 2, "lexical")
    esperado: List[MinimalSource] = oraculo.semantico(processed_dir, query, 2)
    assert buscar(servicio, processed_dir, query, 2, "semantic") == esperado


def test_cache_no_mezcla_k(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        oraculo: Any) -> None:
    """constraints 13: la clave de caché incluye k; k = 1 tras k = 2 no devuelve 2 fuentes."""
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, "fp8 quantization", 2)
    esperado: List[MinimalSource] = oraculo.lexico(
        processed_dir, "fp8 quantization", 1)
    assert buscar(servicio, processed_dir, "fp8 quantization", 1) == esperado


def test_reindexado_no_sirve_la_cache_de_la_version_vieja(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        reindexar_v2: Callable[[str], str], ayuda: Any) -> None:
    """constraints 13: tras reindexar, la misma query se recalcula con la versión nueva."""
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, "scheduler", 1)
    reindexar_v2(processed_dir)
    fuentes: List[MinimalSource] = buscar(servicio, processed_dir,
                                          "scheduler", 1)
    assert [f.file_path for f in fuentes] == [ayuda.RUTA_SCHEDULER]


def test_reindexado_borra_la_cache_de_la_version_vieja(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        reindexar_v2: Callable[[str], str]) -> None:
    """constraints 13: tras buscar en la versión nueva no queda entrada de la versión borrada."""
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, "scheduler", 1)
    reindexar_v2(processed_dir)
    buscar(servicio, processed_dir, "scheduler", 1)
    assert not (Path(processed_dir) / CACHE_DIR / indice_lexico).exists()


# ---------------------------------------- acceptance MUST 2: entradas inválidas

@pytest.mark.parametrize("k", [-1, -5])
def test_k_negativo_rechazado(processed_dir: str, k: int) -> None:
    """acceptance MUST 2: k < 0 lanza ValidationError con el mensaje de la spec 4.2."""
    with pytest.raises(ValidationError, match="k must be >= 0"):
        SearchInput(k=k, query="fp8 quantization", method="lexical",
                    processed_dir=processed_dir)


@pytest.mark.parametrize("query", ["", "   ", "\n\t  \n"])
def test_query_vacia_o_solo_espacios_rechazada(
        processed_dir: str, query: str) -> None:
    """acceptance MUST 2: query vacía o solo espacios -> "query must not be empty" (spec 4.2 caso 2)."""
    with pytest.raises(ValidationError, match="query must not be empty"):
        SearchInput(k=3, query=query, method="lexical",
                    processed_dir=processed_dir)


@pytest.mark.parametrize("metodo", ["bm25", "Lexical", "HYBRID", "", "dense"])
def test_metodo_desconocido_rechazado(processed_dir: str, metodo: str) -> None:
    """acceptance MUST 2: método desconocido -> "method must be lexical, semantic or hybrid"."""
    with pytest.raises(ValidationError,
                       match="method must be lexical, semantic or hybrid"):
        SearchInput(k=3, query="fp8 quantization", method=metodo,
                    processed_dir=processed_dir)


@pytest.mark.parametrize("campo, valor", [
    ("k", True), ("k", "5"), ("k", 5.0), ("k", None),
    ("query", b"fp8 quantization"), ("query", None),
    ("method", None), ("processed_dir", Path("data/processed")),
    ("processed_dir", None),
])
def test_search_input_estricto_no_convierte_tipos(
        processed_dir: str, campo: str, valor: Any) -> None:
    """outputs: SearchInput es estricto, un tipo no aceptado lanza ValidationError sin convertir."""
    datos: Dict[str, Any] = {"k": 3, "query": "fp8 quantization",
                             "method": "lexical",
                             "processed_dir": processed_dir}
    datos[campo] = valor
    with pytest.raises(ValidationError):
        SearchInput(**datos)


@pytest.mark.parametrize("campo", ["k", "query", "method", "processed_dir"])
def test_search_input_sin_campo_obligatorio_rechazado(
        processed_dir: str, campo: str) -> None:
    """definition: todos los valores son obligatorios y sin default (también processed_dir)."""
    datos: Dict[str, Any] = {"k": 3, "query": "fp8 quantization",
                             "method": "lexical",
                             "processed_dir": processed_dir}
    del datos[campo]
    with pytest.raises(ValidationError):
        SearchInput(**datos)


@pytest.mark.parametrize("crear_carpeta", [False, True])
def test_sin_indice_run_index_first(
        processed_dir: str, run_log: RunLog, crear_carpeta: bool) -> None:
    """acceptance MUST 2: sin índice (carpeta procesada ausente o vacía) -> FileNotFoundError "run index first"."""
    if crear_carpeta:
        Path(processed_dir).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match=RUN_INDEX_FIRST):
        buscar(SearchService(run_log), processed_dir, "scheduler", 3)


def test_sin_indice_no_crea_nada_en_la_carpeta_procesada(
        processed_dir: str, run_log: RunLog) -> None:
    """acceptance MUST 2: el error de índice ausente no escribe ningún archivo."""
    with pytest.raises(FileNotFoundError):
        buscar(SearchService(run_log), processed_dir, "scheduler", 3)
    assert not Path(processed_dir).exists()


@pytest.mark.parametrize("metodo", ["lexical", "semantic", "hybrid"])
@pytest.mark.parametrize("query", ["zzqx blorf", "the and of it"])
def test_query_sin_terminos_indexados_rechazada(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any, metodo: str, query: str) -> None:
    """acceptance MUST 2: ninguna palabra de la query en el índice (o solo stop words) -> ValueError en todo método."""
    with pytest.raises(ValueError, match=SIN_TERMINOS):
        buscar(SearchService(run_log), processed_dir, query, 3, metodo)


def test_query_sin_terminos_no_guarda_en_cache(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 2: la query sin sentido falla sin escribir ninguna entrada de caché."""
    with pytest.raises(ValueError):
        buscar(SearchService(run_log), processed_dir, "zzqx blorf", 3)
    assert ayuda.entradas_cache(processed_dir) == []


# ------------------------------- acceptance MUST 3 / MUST NOT 2: semántica

@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_sin_vectores_metodo_no_disponible(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        embedder_contado: Any, metodo: str) -> None:
    """acceptance MUST 3 / MUST NOT 2: versión sin vectores -> RuntimeError que nombra el motivo, sin caer a BM25."""
    mensaje: str = f"method {metodo} is not available: {SIN_VECTORES}"
    with pytest.raises(RuntimeError, match=re.escape(mensaje)):
        buscar(SearchService(run_log), processed_dir, "fp8 quantization", 2,
               metodo)


@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_sin_modelo_metodo_no_disponible(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_sin_modelo: None, metodo: str) -> None:
    """acceptance MUST 3 / MUST NOT 2: sin modelo de embeddings -> RuntimeError con el mensaje del Embedder."""
    mensaje: str = f"method {metodo} is not available: {MISSING_MODEL_MESSAGE}"
    with pytest.raises(RuntimeError, match=re.escape(mensaje)):
        buscar(SearchService(run_log), processed_dir, "fp8 quantization", 2,
               metodo)


@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_vectores_ilegibles_metodo_no_disponible(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any, metodo: str) -> None:
    """acceptance MUST 3: vectors.npy dañado -> RuntimeError con el motivo de StoreKeeper."""
    (Path(processed_dir) / indice_completo / VECTORS_FILE).write_bytes(
        b"vectores truncados por kill -9")
    motivo: Any = StoreKeeper().load_version(
        LoadVersionInput(processed_dir=processed_dir)).failure
    assert motivo
    mensaje: str = f"method {metodo} is not available: {motivo}"
    with pytest.raises(RuntimeError, match=re.escape(mensaje)):
        buscar(SearchService(run_log), processed_dir, "fp8 quantization", 2,
               metodo)


@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_metodo_fallido_no_guarda_en_cache(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        embedder_contado: Any, ayuda: Any, metodo: str) -> None:
    """acceptance MUST NOT 2: el fallo semántico no deja un resultado de otro método en la caché."""
    with pytest.raises(RuntimeError):
        buscar(SearchService(run_log), processed_dir, "fp8 quantization", 2,
               metodo)
    assert ayuda.entradas_cache(processed_dir) == []


# ----------------------------------------------- Embedder (definition p3)

def test_embedder_se_crea_una_vez_en_varias_busquedas(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any) -> None:
    """definition: el Embedder se crea una vez, la primera vez que hay que convertir la query, y se reutiliza."""
    servicio: SearchService = SearchService(run_log)
    for query in ["fp8 checkpoint", "vllm engine scheduler",
                  "cuda torch requirements"]:
        buscar(servicio, processed_dir, query, 1, "semantic")
    buscar(servicio, processed_dir, "fp8 quantization memory", 1, "hybrid")
    assert embedder_contado.creados == 1


def test_dos_hilos_a_la_vez_crean_el_embedder_una_vez(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """definition: dos hilos que buscan a la vez en el mismo servicio crean el Embedder una sola vez."""
    crear: Callable[[Any], None] = embedder_contado.__init__

    def crear_lento(doble: Any) -> None:
        """Cuenta la creación y tarda, como cargar el modelo."""
        crear(doble)
        time.sleep(1.0)

    monkeypatch.setattr(embedder_contado, "__init__", crear_lento)
    servicio: SearchService = SearchService(run_log)
    salida: threading.Barrier = threading.Barrier(2, timeout=10)

    def buscar_a_la_vez(query: str) -> List[MinimalSource]:
        """Espera al otro hilo y busca con semantic."""
        salida.wait()
        return buscar(servicio, processed_dir, query, 1, "semantic")

    with ThreadPoolExecutor(max_workers=2) as hilos:
        primero: Future[List[MinimalSource]] = hilos.submit(
            buscar_a_la_vez, "fp8 checkpoint")
        segundo: Future[List[MinimalSource]] = hilos.submit(
            buscar_a_la_vez, "vllm engine scheduler")
        assert len(primero.result()) == 1
        assert len(segundo.result()) == 1
    assert embedder_contado.creados == 1


def test_lexico_no_crea_embedder(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any) -> None:
    """definition p3: lexical solo llama a BM25 y no convierte la query."""
    buscar(SearchService(run_log), processed_dir, "fp8 quantization", 2)
    assert embedder_contado.creados == 0


# ------------------------------------------------ acceptance MUST 5: avisos

def test_k_mayor_que_n_registra_results_n_n(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 5: k > N registra info "results N/N" (spec 4.4 caso 1)."""
    buscar(SearchService(run_log), processed_dir, "vllm", 10)
    assert ayuda.mensajes(run_log, "info").count("results 4/4") == 1


def test_k_igual_a_n_no_registra_results_n_n(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 5: justo en el límite k = N no hay aviso "results N/N"."""
    buscar(SearchService(run_log), processed_dir, "vllm", 4)
    assert "results 4/4" not in ayuda.mensajes(run_log, "info")


def test_pocos_chunks_registra_only_n_of_k(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 5: menos de min(k, N) chunks rankeados -> warning "only n of k"."""
    buscar(SearchService(run_log), processed_dir, "scheduler", 3)
    assert ("only 1 of 3 results found: no more chunks hold a query word"
            in ayuda.mensajes(run_log, "warning"))


def test_only_n_of_k_usa_min_k_n_cuando_k_supera_n(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 5: con k > N el aviso cuenta sobre min(k, N), no sobre k."""
    buscar(SearchService(run_log), processed_dir, "fp8 quantization", 10)
    assert ("only 2 of 4 results found: no more chunks hold a query word"
            in ayuda.mensajes(run_log, "warning"))


def test_semantico_k_mayor_que_n_no_registra_only_n_of_k(
        processed_dir: str, indice_completo: str, run_log: RunLog,
        embedder_contado: Any, ayuda: Any) -> None:
    """acceptance MUST 5: semantic rankea los N chunks, así que no hay aviso "only n of k"."""
    buscar(SearchService(run_log), processed_dir, "scheduler", 10,
           "semantic")
    avisos: List[str] = ayuda.mensajes(run_log, "warning")
    assert not any(m.startswith("only ") for m in avisos)


def test_version_que_no_carga_registra_warning_con_su_motivo(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        ayuda: Any) -> None:
    """acceptance MUST 5: una versión nueva que no carga deja un warning con el motivo de StoreKeeper (spec 4.7)."""
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, "scheduler", 1)
    motivo: str = ayuda.romper_puntero(processed_dir)
    buscar(servicio, processed_dir, "scheduler", 1)
    assert motivo in ayuda.mensajes(run_log, "warning")


# --------------------------------------------- acceptance MUST NOT 3: caché

def test_resultado_incompleto_no_se_guarda_y_repite_su_aviso(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        ayuda: Any) -> None:
    """acceptance MUST NOT 3: menos de k fuentes no se guarda, la segunda búsqueda vuelve a avisar."""
    buscar(SearchService(RunLog(str(tmp_path / "logs1"), "search")),
           processed_dir, "scheduler", 3)
    segundo_log: RunLog = RunLog(str(tmp_path / "logs2"), "search")
    buscar(SearchService(segundo_log), processed_dir, "scheduler", 3)
    assert ("only 1 of 3 results found: no more chunks hold a query word"
            in ayuda.mensajes(segundo_log, "warning"))


def test_k_mayor_que_n_no_se_guarda_y_repite_results_n_n(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        ayuda: Any) -> None:
    """acceptance MUST NOT 3: con k > N el resultado tiene menos de k fuentes y no se guarda."""
    buscar(SearchService(RunLog(str(tmp_path / "logs1"), "search")),
           processed_dir, "vllm", 10)
    segundo_log: RunLog = RunLog(str(tmp_path / "logs2"), "search")
    buscar(SearchService(segundo_log), processed_dir, "vllm", 10)
    assert "results 4/4" in ayuda.mensajes(segundo_log, "info")


# ------------------------------------------------ acceptance MUST NOT 5

def test_search_no_escribe_en_stdout(
        processed_dir: str, indice_lexico: str, run_log: RunLog,
        capsys: pytest.CaptureFixture[str]) -> None:
    """acceptance MUST NOT 5: búsquedas con avisos y con error no imprimen nada en stdout."""
    servicio: SearchService = SearchService(run_log)
    buscar(servicio, processed_dir, "fp8 quantization", 10)
    with pytest.raises(ValueError):
        buscar(servicio, processed_dir, "zzqx blorf", 3)
    assert capsys.readouterr().out == ""
