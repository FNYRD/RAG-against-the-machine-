"""Tests de SearchService.search_dataset (bloque 14, search service).

Intentan romperlo con datasets del flujo real (UnansweredQuestions y
AnsweredQuestions sobre vllm-0.10.1): rutas y JSON inválidos, carpeta de
salida inservible, preguntas vacías, sin sentido o repetidas, dataset vacío,
parte semántica fallida y escritura interrumpida.
"""
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError
from src.indexing.embedder import (Embedder)
from src.logs.run_log import (RunLog)
from src.services.search_service import (SearchService)
from src.shared.defaults import (MISSING_MODEL_MESSAGE)
from src.shared.models import (SearchInput, SearchDatasetInput, SearchDatasetOutput, MinimalSource, StudentSearchResults)

NOMBRE_DATASET: str = "dataset_code_public.json"
PREGUNTAS_VLLM: List[Dict[str, Any]] = [
    {"question_id": "q-001",
     "question": "How do I enable FP8 quantization in vllm?"},
    {"question_id": "q-002",
     "question": "Which vllm class runs the scheduler?"},
    {"question_id": "q-003",
     "question": "Which torch version does vllm require for CUDA?"},
]


def entrada(dataset_path: str, save_directory: str, processed_dir: str,
            k: int = 2, metodo: str = "lexical") -> SearchDatasetInput:
    """Construye la entrada validada de search_dataset."""
    return SearchDatasetInput(k=k, method=metodo, dataset_path=dataset_path,
                              save_directory=save_directory,
                              processed_dir=processed_dir)


def ejecutar(run_log: RunLog, dataset_path: str, save_directory: str,
             processed_dir: str, k: int = 2,
             metodo: str = "lexical") -> SearchDatasetOutput:
    """Ejecuta search_dataset con un servicio nuevo."""
    return SearchService(run_log).search_dataset(
        entrada(dataset_path, save_directory, processed_dir, k, metodo))


def leer_resultado(ruta: Path) -> StudentSearchResults:
    """Lee el JSON escrito validándolo como StudentSearchResults."""
    return StudentSearchResults.model_validate_json(
        ruta.read_text(encoding="utf-8"))


def eventos_de_pregunta(ayuda: Any, run_log: RunLog) -> List[Dict[str, Any]]:
    """Eventos del run log que llevan question_id."""
    return [e for e in ayuda.leer_eventos(run_log)
            if e["question_id"] is not None]


@pytest.fixture
def save_directory(tmp_path: Path) -> Path:
    """Carpeta de salida tipo data/output/search_results/<DatasetScope>."""
    return tmp_path / "output" / "search_results" / "code_public"


@pytest.fixture
def dataset_vllm(tmp_path: Path, ayuda: Any) -> str:
    """Dataset de tres preguntas del código y docs de vLLM."""
    return ayuda.escribir_dataset(
        tmp_path / "datasets" / "UnansweredQuestions" / NOMBRE_DATASET,
        PREGUNTAS_VLLM)


# ---------------------------------------------------------------- outputs

def test_devuelve_preguntas_y_ruta_del_json(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """outputs: search_dataset -> SearchDatasetOutput(questions, path), path = save_directory/<nombre del dataset>."""
    salida: SearchDatasetOutput = ejecutar(
        run_log_dataset, dataset_vllm, str(save_directory), processed_dir)
    assert isinstance(salida, SearchDatasetOutput)
    assert salida.questions == 3
    assert Path(salida.path) == save_directory / NOMBRE_DATASET


def test_crea_save_directory_con_sus_padres(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """outputs: una save_directory que no existe se crea con sus carpetas padre."""
    assert not save_directory.parent.exists()
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir)
    assert (save_directory / NOMBRE_DATASET).is_file()


def test_muestra_barra_tqdm(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        capsys: pytest.CaptureFixture[str]) -> None:
    """outputs / constraints 4: search_dataset muestra una barra tqdm del progreso por pregunta."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir)
    assert "3/3" in capsys.readouterr().err


@pytest.mark.parametrize("campo, valor", [
    ("k", -1), ("k", True), ("k", "5"), ("method", "bm25"),
    ("method", None), ("dataset_path", None),
    ("dataset_path", Path("data/datasets/UnansweredQuestions/x.json")),
    ("save_directory", None), ("processed_dir", None),
])
def test_search_dataset_input_rechaza_valores_y_tipos(
        processed_dir: str, campo: str, valor: Any) -> None:
    """outputs: SearchDatasetInput estricto; k < 0, método desconocido o tipo no aceptado -> ValidationError."""
    datos: Dict[str, Any] = {
        "k": 3, "method": "lexical",
        "dataset_path": "data/datasets/UnansweredQuestions/x.json",
        "save_directory": "data/output/search_results/x",
        "processed_dir": processed_dir}
    datos[campo] = valor
    with pytest.raises(ValidationError):
        SearchDatasetInput(**datos)


@pytest.mark.parametrize("campo", ["k", "method", "dataset_path",
                                   "save_directory", "processed_dir"])
def test_search_dataset_input_sin_campo_obligatorio_rechazado(
        processed_dir: str, campo: str) -> None:
    """definition: todos los valores son obligatorios y sin default."""
    datos: Dict[str, Any] = {
        "k": 3, "method": "lexical",
        "dataset_path": "data/datasets/UnansweredQuestions/x.json",
        "save_directory": "data/output/search_results/x",
        "processed_dir": processed_dir}
    del datos[campo]
    with pytest.raises(ValidationError):
        SearchDatasetInput(**datos)


# ------------------------------------------ acceptance MUST 2: errores de p1

def test_dataset_inexistente(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """acceptance MUST 2: dataset_path ausente -> FileNotFoundError "dataset_path not found" sin escribir salida."""
    ruta: str = str(tmp_path / "datasets" / NOMBRE_DATASET)
    with pytest.raises(FileNotFoundError,
                       match=re.escape(f"dataset_path not found: {ruta}")):
        ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    assert not (save_directory / NOMBRE_DATASET).exists()


def test_dataset_que_es_una_carpeta(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """acceptance MUST 2: dataset_path es una carpeta -> IsADirectoryError "dataset_path is a folder"."""
    carpeta: Path = tmp_path / "datasets" / "UnansweredQuestions"
    carpeta.mkdir(parents=True)
    with pytest.raises(IsADirectoryError, match=re.escape(
            f"dataset_path is a folder: {carpeta}")):
        ejecutar(run_log_dataset, str(carpeta), str(save_directory),
                 processed_dir)


@pytest.mark.parametrize("contenido", [
    '{"rag_questions": [\n  {"question_id": "q-001",\n',
    '{"rag_questions": [{"question_id": "q-001", "question": "fp8?"},]}',
    "",
])
def test_json_malformado_con_linea_y_columna(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog,
        contenido: str) -> None:
    """acceptance MUST 2: JSON malformado (cortado, coma final o vacío) -> ValueError con línea y columna."""
    ruta: Path = tmp_path / "datasets" / NOMBRE_DATASET
    ruta.parent.mkdir(parents=True)
    ruta.write_text(contenido, encoding="utf-8")
    linea: int = 0
    columna: int = 0
    try:
        json.loads(contenido)
    except json.JSONDecodeError as error:
        linea = error.lineno
        columna = error.colno
    mensaje: str = f"malformed JSON in {ruta} at line {linea}, column {columna}"
    with pytest.raises(ValueError, match=re.escape(mensaje)):
        ejecutar(run_log_dataset, str(ruta), str(save_directory),
                 processed_dir)


@pytest.mark.parametrize("datos", [
    {"questions": []},
    [],
    {"rag_questions": [{"question_id": "q-001", "question": "fp8?",
                        "sources": []}]},
    {"rag_questions": [{"question_id": 1, "question": "fp8?"}]},
])
def test_json_que_no_es_rag_dataset(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, datos: Any) -> None:
    """acceptance MUST 2: JSON válido que no es RagDataset -> ValueError "<ruta> is not a RagDataset"."""
    ruta: Path = tmp_path / "datasets" / NOMBRE_DATASET
    ruta.parent.mkdir(parents=True)
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    patron: str = (re.escape(f"{ruta} is not a RagDataset: ")
                   + r".+\(\d+ errors\)")
    with pytest.raises(ValueError, match=patron):
        ejecutar(run_log_dataset, str(ruta), str(save_directory),
                 processed_dir)


def test_save_directory_que_es_un_archivo(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        tmp_path: Path, run_log_dataset: RunLog) -> None:
    """acceptance MUST 2: save_directory es un archivo -> OSError "save_directory not usable"."""
    archivo: Path = tmp_path / "search_results"
    archivo.write_text("no soy una carpeta", encoding="utf-8")
    with pytest.raises(OSError, match=re.escape(
            f"save_directory not usable: {archivo}: ")):
        ejecutar(run_log_dataset, dataset_vllm, str(archivo), processed_dir)


def test_save_directory_inservible_se_comprueba_antes_de_buscar(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        tmp_path: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """outputs: save_directory se comprueba antes de buscar; ninguna pregunta llega a la caché."""
    archivo: Path = tmp_path / "search_results"
    archivo.write_text("no soy una carpeta", encoding="utf-8")
    with pytest.raises(OSError):
        ejecutar(run_log_dataset, dataset_vllm, str(archivo), processed_dir)
    assert ayuda.entradas_cache(processed_dir) == []


def test_dataset_sin_indice_run_index_first(
        processed_dir: str, dataset_vllm: str, save_directory: Path,
        run_log_dataset: RunLog) -> None:
    """acceptance MUST 2: dataset con preguntas y sin índice -> FileNotFoundError "run index first" sin salida."""
    with pytest.raises(FileNotFoundError, match="run index first"):
        ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
                 processed_dir)
    assert not (save_directory / NOMBRE_DATASET).exists()


def test_dataset_inexistente_y_sin_indice_da_error_del_dataset(
        processed_dir: str, tmp_path: Path, save_directory: Path,
        run_log_dataset: RunLog) -> None:
    """definition p1: el dataset se valida antes de llamar a otro bloque (combinación de dos fallos)."""
    ruta: str = str(tmp_path / "datasets" / NOMBRE_DATASET)
    with pytest.raises(FileNotFoundError, match="dataset_path not found"):
        ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)


def test_save_directory_inservible_y_sin_indice_da_error_de_salida(
        processed_dir: str, dataset_vllm: str, tmp_path: Path,
        run_log_dataset: RunLog) -> None:
    """definition p1: la carpeta de salida se valida antes de cargar el índice (combinación de dos fallos)."""
    archivo: Path = tmp_path / "search_results"
    archivo.write_text("no soy una carpeta", encoding="utf-8")
    with pytest.raises(OSError, match="save_directory not usable"):
        ejecutar(run_log_dataset, dataset_vllm, str(archivo), processed_dir)


# ------------------------------------------------- acceptance MUST 3

@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_sin_vectores_no_procesa_ninguna_pregunta(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        embedder_contado: Any, ayuda: Any, metodo: str) -> None:
    """acceptance MUST 3: sin vectores -> RuntimeError, ninguna pregunta procesada ni archivo escrito."""
    with pytest.raises(RuntimeError, match=re.escape(
            f"method {metodo} is not available: embeddings not computed yet")):
        ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
                 processed_dir, metodo=metodo)
    assert not (save_directory / NOMBRE_DATASET).exists()
    assert eventos_de_pregunta(ayuda, run_log_dataset) == []


def test_sin_modelo_no_procesa_ni_la_pregunta_vacia(
        processed_dir: str, indice_completo: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog,
        embedder_sin_modelo: None, ayuda: Any) -> None:
    """acceptance MUST 3: sin modelo, ni siquiera la primera pregunta (vacía) deja su warning."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        [{"question_id": "q-000", "question": ""}] + PREGUNTAS_VLLM)
    with pytest.raises(RuntimeError, match=re.escape(
            f"method hybrid is not available: {MISSING_MODEL_MESSAGE}")):
        ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir,
                 metodo="hybrid")
    assert eventos_de_pregunta(ayuda, run_log_dataset) == []


# ------------------------------------------------- acceptance MUST 4

def test_json_escrito_valida_como_student_search_results(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4 / constraints 5: el JSON valida con file_hashes, index_version, max_chunk_size, method y processed_dir."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=2)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert resultado.k == 2
    assert resultado.file_hashes == ayuda.hashes_corpus(ayuda.CORPUS_VLLM)
    assert resultado.index_version == indice_lexico
    assert resultado.max_chunk_size == 2000
    assert resultado.method == "lexical"
    assert resultado.processed_dir == processed_dir


def test_unico_archivo_sin_temporales(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """acceptance MUST 4: se escribe un solo archivo y no queda ningún temporal en save_directory."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir)
    assert os.listdir(save_directory) == [NOMBRE_DATASET]


def test_resultados_coinciden_con_search(
        processed_dir: str, indice_completo: str, dataset_vllm: str,
        save_directory: Path, tmp_path: Path, run_log_dataset: RunLog,
        embedder_contado: Any) -> None:
    """definition p5: cada pregunta da las mismas fuentes que search con el mismo método y k, en el orden del dataset."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=3, metodo="hybrid")
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    servicio: SearchService = SearchService(
        RunLog(str(tmp_path / "logs_search"), "search"))
    esperado: List[List[MinimalSource]] = [
        servicio.search(SearchInput(k=3, query=p["question"], method="hybrid",
                                    processed_dir=processed_dir)).sources
        for p in PREGUNTAS_VLLM]
    assert [r.question_id for r in resultado.search_results] == [
        p["question_id"] for p in PREGUNTAS_VLLM]
    assert [r.retrieved_sources for r in resultado.search_results] == esperado


def test_preguntas_answered_tambien_se_buscan(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4: un dataset de AnsweredQuestions (RagDataset válido) se busca igual y su answer no pasa al JSON."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / "AnsweredQuestions" / NOMBRE_DATASET,
        [{"question_id": "a-001", "question": "Which class runs the scheduler?",
          "sources": [{"file_path": ayuda.RUTA_ENGINE,
                       "first_character_index": 0,
                       "last_character_index": 50}],
          "answer": "LLMEngine"}])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir, k=1)
    datos: Dict[str, Any] = json.loads(
        (save_directory / NOMBRE_DATASET).read_text(encoding="utf-8"))
    assert [r["question_id"] for r in datos["search_results"]] == ["a-001"]
    assert "answer" not in datos["search_results"][0]
    assert [f["file_path"] for f in
            datos["search_results"][0]["retrieved_sources"]] == [
        ayuda.RUTA_ENGINE]


def test_pregunta_vacia_queda_sin_fuentes_con_warning(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4 / MUST 5: pregunta vacía -> sin fuentes y warning con su question_id."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        [{"question_id": "q-vacia", "question": ""}] + PREGUNTAS_VLLM)
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert resultado.search_results[0].retrieved_sources == []
    assert {"type": "warning", "message": "empty question, no sources",
            "question_id": "q-vacia"} in [
        {c: e[c] for c in ("type", "message", "question_id")}
        for e in ayuda.leer_eventos(run_log_dataset)]


def test_pregunta_sin_sentido_queda_sin_fuentes_con_warning(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4 / MUST 5: pregunta sin términos indexados -> sin fuentes y warning, el resto sigue."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        PREGUNTAS_VLLM[:1] + [{"question_id": "q-ruido",
                               "question": "zzqx blorf"}]
        + PREGUNTAS_VLLM[1:])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert resultado.search_results[1].question_id == "q-ruido"
    assert resultado.search_results[1].retrieved_sources == []
    assert len(resultado.search_results) == 4
    assert {"type": "warning",
            "message": "no indexed term matches the question, no sources",
            "question_id": "q-ruido"} in [
        {c: e[c] for c in ("type", "message", "question_id")}
        for e in ayuda.leer_eventos(run_log_dataset)]


def test_question_id_repetido_se_salta_y_se_queda_el_primero(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4: question_id repetido -> se salta, se conserva la primera aparición."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        PREGUNTAS_VLLM + [{"question_id": "q-001",
                           "question": "Which class runs the scheduler?"}])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert [(r.question_id, r.question) for r in resultado.search_results] == [
        (p["question_id"], p["question"]) for p in PREGUNTAS_VLLM]


def test_question_id_repetido_deja_warning(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 5: la pregunta saltada deja un warning con su question_id."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        PREGUNTAS_VLLM + [{"question_id": "q-002",
                           "question": "Where is FP8 documented?"}])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    assert {"type": "warning",
            "message": "duplicated question_id, question skipped",
            "question_id": "q-002"} in [
        {c: e[c] for c in ("type", "message", "question_id")}
        for e in ayuda.leer_eventos(run_log_dataset)]


def test_dataset_vacio_sin_indice_da_resultado_vacio(
        processed_dir: str, tmp_path: Path, save_directory: Path,
        run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 4: dataset vacío sin índice -> search_results [] con index_version y max_chunk_size null (spec 4.3 caso 6)."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET, [])
    salida: SearchDatasetOutput = ejecutar(
        run_log_dataset, ruta, str(save_directory), processed_dir)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert salida.questions == 0
    assert resultado.search_results == []
    assert resultado.index_version is None
    assert resultado.max_chunk_size is None


def test_dataset_vacio_registra_0_questions(
        processed_dir: str, tmp_path: Path, save_directory: Path,
        run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 5: dataset vacío -> warning "0 questions"."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET, [])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir)
    assert "0 questions" in ayuda.mensajes(run_log_dataset, "warning")


@pytest.mark.parametrize("metodo", ["semantic", "hybrid"])
def test_dataset_vacio_semantico_sin_vectores_no_falla(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog,
        embedder_contado: Any, ayuda: Any, metodo: str) -> None:
    """definition p1: el dataset vacío termina en p1 con salida válida, antes de comprobar la parte semántica."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET, [])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir,
             metodo=metodo)
    assert leer_resultado(save_directory / NOMBRE_DATASET).search_results == []


def test_segunda_ejecucion_reemplaza_el_json(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog) -> None:
    """acceptance MUST 4: volver a ejecutar sobre la misma carpeta deja solo el resultado nuevo."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=2)
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=1)
    resultado: StudentSearchResults = leer_resultado(
        save_directory / NOMBRE_DATASET)
    assert resultado.k == 1
    assert all(len(r.retrieved_sources) <= 1
               for r in resultado.search_results)


def test_segunda_ejecucion_sirve_desde_cache(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, tmp_path: Path, ayuda: Any) -> None:
    """definition p5: c1 se repite por pregunta; la segunda ejecución sirve de la caché las preguntas con k fuentes."""
    ejecutar(RunLog(str(tmp_path / "logs1"), "search_dataset"),
             dataset_vllm, str(save_directory), processed_dir, k=1)
    segundo_log: RunLog = RunLog(str(tmp_path / "logs2"), "search_dataset")
    ejecutar(segundo_log, dataset_vllm, str(save_directory), processed_dir,
             k=1)
    servidas: List[str] = [m for m in ayuda.mensajes(segundo_log, "info")
                           if m == f"served from cache: {indice_lexico}"]
    assert len(servidas) == 3


def test_embedder_se_crea_una_vez_por_comando(
        processed_dir: str, indice_completo: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        embedder_contado: Any) -> None:
    """definition: el Embedder se crea una vez y se reutiliza para todas las preguntas del comando."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, metodo="semantic")
    assert embedder_contado.creados == 1


# ------------------------------------------------- acceptance MUST 5

def test_results_n_n_una_vez_por_ejecucion(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 5: con k > N el info "results N/N" sale una sola vez aunque haya varias preguntas."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=10)
    assert ayuda.mensajes(run_log_dataset, "info").count("results 4/4") == 1


def test_only_n_of_k_lleva_el_question_id(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any) -> None:
    """acceptance MUST 5: el aviso "only n of k" de una pregunta lleva su question_id."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        [{"question_id": "q-sched", "question": "scheduler"}])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir, k=3)
    assert {"type": "warning",
            "message": ("only 1 of 3 results found: no more chunks hold a "
                        "query word"),
            "question_id": "q-sched"} in [
        {c: e[c] for c in ("type", "message", "question_id")}
        for e in ayuda.leer_eventos(run_log_dataset)]


# ------------------------------------------------- acceptance MUST NOT 4

class ReemplazoQueFalla:
    """Doble de os.replace que falla solo al publicar en save_directory."""

    def __init__(self, carpeta: Path, error: BaseException) -> None:
        """Guarda la carpeta vigilada, el error y el os.replace original."""
        self.carpeta: str = str(carpeta)
        self.error: BaseException = error
        self.original: Any = os.replace

    def __call__(self, origen: Any, destino: Any) -> None:
        """Lanza el error si el destino está en la carpeta de salida."""
        if os.fspath(destino).startswith(self.carpeta):
            raise self.error
        self.original(origen, destino)


def test_fallo_de_escritura_no_deja_archivo_a_medias(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 4: disco lleno al publicar el JSON -> OSError y save_directory sin restos."""
    monkeypatch.setattr(os, "replace", ReemplazoQueFalla(
        save_directory, OSError(28, "No space left on device")))
    with pytest.raises(OSError):
        ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
                 processed_dir)
    assert os.listdir(save_directory) == []


def test_fallo_de_escritura_conserva_el_json_anterior(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 4: si falla la reescritura, el JSON de la ejecución anterior queda intacto."""
    ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
             processed_dir, k=2)
    anterior: str = (save_directory / NOMBRE_DATASET).read_text(
        encoding="utf-8")
    monkeypatch.setattr(os, "replace", ReemplazoQueFalla(
        save_directory, OSError(28, "No space left on device")))
    with pytest.raises(OSError):
        ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
                 processed_dir, k=1)
    assert os.listdir(save_directory) == [NOMBRE_DATASET]
    assert (save_directory / NOMBRE_DATASET).read_text(
        encoding="utf-8") == anterior


def test_ctrl_c_al_escribir_no_deja_archivo_a_medias(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, run_log_dataset: RunLog,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 4: Ctrl+C al publicar el JSON -> KeyboardInterrupt y save_directory sin restos."""
    monkeypatch.setattr(os, "replace", ReemplazoQueFalla(
        save_directory, KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        ejecutar(run_log_dataset, dataset_vllm, str(save_directory),
                 processed_dir)
    assert os.listdir(save_directory) == []


# ------------------------------------- acceptance MUST NOT 5 / prohibitions 3

def test_search_dataset_no_escribe_en_stdout(
        processed_dir: str, indice_lexico: str, tmp_path: Path,
        save_directory: Path, run_log_dataset: RunLog, ayuda: Any,
        capsys: pytest.CaptureFixture[str]) -> None:
    """acceptance MUST NOT 5: con avisos (vacía, sin sentido, repetida, k > N) no imprime nada en stdout."""
    ruta: str = ayuda.escribir_dataset(
        tmp_path / "datasets" / NOMBRE_DATASET,
        PREGUNTAS_VLLM + [{"question_id": "q-vacia", "question": ""},
                          {"question_id": "q-ruido", "question": "zzqx"},
                          {"question_id": "q-001", "question": "fp8"}])
    ejecutar(run_log_dataset, ruta, str(save_directory), processed_dir,
             k=10)
    assert capsys.readouterr().out == ""


def test_no_escribe_en_las_rutas_por_defecto(
        processed_dir: str, indice_lexico: str, dataset_vllm: str,
        save_directory: Path, tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """prohibitions 3: solo escribe en las rutas recibidas, nunca en data/ ni logs/ del directorio actual."""
    trabajo: Path = tmp_path / "cwd"
    trabajo.mkdir()
    monkeypatch.chdir(trabajo)
    ejecutar(RunLog(str(tmp_path / "logs"), "search_dataset"), dataset_vllm,
             str(save_directory), processed_dir)
    assert os.listdir(trabajo) == []
