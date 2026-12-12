"""Fixtures, dobles y cierre automático de los tests del bloque 14 (search service).

Corpus de prueba: trozos reales del dominio del proyecto (código y docs de
vllm-0.10.1, descriptions 1), indexados con los bloques de los que depende el
bloque 14: Bm25DataMiner (estadísticas BM25), StoreKeeper (bloque 7, versión
activa) y Embedder (bloque 6, vectores).
"""
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np
import pytest
from numpy.typing import NDArray
from src.indexing.bm25_data_miner import (Bm25DataMiner)
from src.indexing.embedder import (Embedder)
from src.logs.run_log import (RunLog)
from src.retrieval.bm25_ranking import (Bm25Ranking)
from src.retrieval.hybrid_ranking import (HybridRanking)
from src.retrieval.semantic_ranking import (SemanticRanking)
from src.shared.tokenizer import (tokenize)
from src.store.storekeeper import (StoreKeeper)
from src.shared.defaults import (MAX_CHUNK_SIZE, EMBEDDING_MODEL, MISSING_MODEL_MESSAGE, POINTER_FILE, CACHE_DIR)
from src.shared.models import (MinimalSource, Chunk, IndexSettings, SaveVersionInput, SaveVersionOutput, AddVectorsInput, LoadVersionInput, VersionData, Bm25DataMinerInput, Bm25DataMinerOutput, EmbedIndexInput, EmbedIndexOutput, EmbedQuestionInput, EmbedQuestionOutput, Bm25RankingInput, SemanticRankingInput, HybridRankingInput, TokenizeInput)

RUTA_PROJECT_DB: str = (
    "/Users/jesusrosales/Documents/RAG-against-the-machine-/project.db"
)
ID_BLOQUE: int = 14
SEPARADOR_CHUNKS: str = "\n\n"
VERSION_ROTA: str = "v9_2000"

Corpus = Dict[str, List[str]]
Vectores = Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]

RUTA_FP8: str = "data/raw/vllm-0.10.1/docs/features/quantization/fp8.md"
RUTA_ENGINE: str = "data/raw/vllm-0.10.1/vllm/engine/llm_engine.py"
RUTA_CUDA: str = "data/raw/vllm-0.10.1/requirements/cuda.txt"
RUTA_SCHEDULER: str = "data/raw/vllm-0.10.1/vllm/core/scheduler.py"
RUTA_LARGA: str = "data/raw/vllm-0.10.1/docs/serving/distributed_serving.md"

# N = 4 chunks; "vllm" aparece en los 4, "scheduler" solo en el de
# llm_engine.py, "fp8" y "quantization" solo en los dos de fp8.md.
CORPUS_VLLM: Corpus = {
    RUTA_FP8: [
        "FP8 quantization in vllm reduces the memory of model weights "
        "on supported GPUs.",
        "Start the vllm server with the --quantization fp8 flag to load "
        "an FP8 checkpoint.",
    ],
    RUTA_ENGINE: [
        "class LLMEngine:\n    \"\"\"A vllm engine that receives requests "
        "and runs the scheduler.\"\"\"\n",
    ],
    RUTA_CUDA: [
        "# vllm CUDA requirements\ntorch==2.7.1\nxformers==0.0.30",
    ],
}

# Corpus cambiado: desaparece llm_engine.py y "scheduler" pasa a scheduler.py.
CORPUS_VLLM_V2: Corpus = {
    RUTA_FP8: CORPUS_VLLM[RUTA_FP8],
    RUTA_SCHEDULER: [
        "class Scheduler:\n    \"\"\"Picks which vllm requests the "
        "scheduler runs next.\"\"\"\n",
    ],
    RUTA_CUDA: CORPUS_VLLM[RUTA_CUDA],
}

FRASE_LARGA: str = (
    "Run vllm with tensor parallel inference across several GPUs of one "
    "node. "
)
CORPUS_CHUNK_MAXIMO: Corpus = {
    RUTA_LARGA: [(FRASE_LARGA * 40)[:MAX_CHUNK_SIZE]],
}


def trocear_corpus(corpus: Corpus) -> Dict[str, Tuple[str, List[Chunk]]]:
    """Convierte el corpus en {ruta: (hash del contenido, [Chunk])}."""
    resultado: Dict[str, Tuple[str, List[Chunk]]] = {}
    for ruta, piezas in corpus.items():
        contenido: str = SEPARADOR_CHUNKS.join(piezas)
        hash_contenido: str = hashlib.sha256(
            contenido.encode("utf-8")).hexdigest()
        chunks: List[Chunk] = []
        inicio: int = 0
        for pieza in piezas:
            fin: int = inicio + len(pieza)
            chunks.append(Chunk(
                id=f"{ruta}:{inicio}-{fin}",
                text=pieza,
                source=MinimalSource(file_path=ruta,
                                     first_character_index=inicio,
                                     last_character_index=fin),
                max_chunk_size=MAX_CHUNK_SIZE,
                header=None,
            ))
            inicio = fin + len(SEPARADOR_CHUNKS)
        resultado[ruta] = (hash_contenido, chunks)
    return resultado


def hashes_corpus(corpus: Corpus) -> Dict[str, str]:
    """Devuelve {ruta: hash del contenido} del corpus."""
    troceado: Dict[str, Tuple[str, List[Chunk]]] = trocear_corpus(corpus)
    return {ruta: par[0] for ruta, par in troceado.items()}


def guardar_version(processed_dir: str, corpus: Corpus,
                    embedder: Optional[Embedder]) -> str:
    """Escribe una versión activa del corpus y, si hay embedder, sus vectores.

    Devuelve el nombre de la versión que nombra ACTIVE.
    """
    chunks: Dict[str, Tuple[str, List[Chunk]]] = trocear_corpus(corpus)
    todos: List[Chunk] = []
    for par in chunks.values():
        todos.extend(par[1])
    bm25: Bm25DataMinerOutput = Bm25DataMiner().get_stats(
        Bm25DataMinerInput(chunks=todos))
    ajustes: IndexSettings = IndexSettings(max_chunk_size=MAX_CHUNK_SIZE,
                                           embedding_model=EMBEDDING_MODEL)
    guardado: SaveVersionOutput = StoreKeeper().save_version(
        SaveVersionInput(processed_dir=processed_dir, chunks=chunks,
                         bm25=bm25, settings=ajustes))
    if embedder is not None:
        vectores: Vectores = embedder.embed_index(EmbedIndexInput(
            new_index=chunks, new_added=chunks, old_vectors={})).vectors
        StoreKeeper().add_vectors(AddVectorsInput(
            processed_dir=processed_dir, version=guardado.version,
            vectors=vectores))
    return guardado.version


def indexar_lexico(processed_dir: str) -> str:
    """Indexa el corpus vLLM sin vectores y devuelve la versión."""
    return guardar_version(processed_dir, CORPUS_VLLM, None)


def cargar_version(processed_dir: str) -> VersionData:
    """Carga la versión activa con un StoreKeeper nuevo."""
    datos: Optional[VersionData] = StoreKeeper().load_version(
        LoadVersionInput(processed_dir=processed_dir)).data
    assert datos is not None
    return datos


def leer_eventos(run_log: RunLog) -> List[Dict[str, Any]]:
    """Devuelve los eventos JSONL escritos por el RunLog ([] si no hay)."""
    ruta: str = run_log.run_file()
    if not os.path.isfile(ruta):
        return []
    eventos: List[Dict[str, Any]] = []
    with open(ruta, encoding="utf-8") as archivo:
        for linea in archivo:
            if linea.strip():
                eventos.append(json.loads(linea))
    return eventos


def mensajes(run_log: RunLog, tipo: str) -> List[str]:
    """Mensajes de los eventos de un tipo (info, warning...)."""
    return [e["message"] for e in leer_eventos(run_log) if e["type"] == tipo]


def entradas_cache(processed_dir: str) -> List[str]:
    """Rutas de las entradas de caché guardadas en la carpeta procesada."""
    carpeta: Path = Path(processed_dir) / CACHE_DIR
    if not carpeta.is_dir():
        return []
    return sorted(str(p) for p in carpeta.rglob("*.json"))


def romper_puntero(processed_dir: str) -> str:
    """Hace que ACTIVE nombre una versión que no existe.

    Devuelve el motivo que da StoreKeeper.load_version a un StoreKeeper que
    ya había cargado la versión anterior (mismo estado que el servicio).
    """
    guardian: StoreKeeper = StoreKeeper()
    guardian.load_version(LoadVersionInput(processed_dir=processed_dir))
    puntero: Path = Path(processed_dir) / POINTER_FILE
    contenido: str = puntero.read_text(encoding="utf-8")
    activa: str = contenido.strip()
    puntero.write_text(contenido.replace(activa, VERSION_ROTA),
                       encoding="utf-8")
    motivo: Optional[str] = guardian.load_version(
        LoadVersionInput(processed_dir=processed_dir)).failure
    assert motivo
    return motivo


def escribir_dataset(ruta: Path, preguntas: List[Dict[str, Any]]) -> str:
    """Escribe un RagDataset JSON con esas preguntas y devuelve su ruta."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps({"rag_questions": preguntas}),
                    encoding="utf-8")
    return str(ruta)


class OraculoRanking:
    """Calcula el ranking esperado con los bloques 11, 12 y 13."""

    def __init__(self, embedder: Embedder) -> None:
        """Guarda el embedder real para convertir la query."""
        self.embedder: Embedder = embedder

    def _fuentes(self, datos: VersionData,
                 ranking: List[Tuple[str, float]]) -> List[MinimalSource]:
        """Traduce ids de chunk a sus MinimalSource, en el mismo orden."""
        por_id: Dict[str, MinimalSource] = {}
        for par in datos.chunks.values():
            for chunk in par[1]:
                por_id[chunk.id] = chunk.source
        return [por_id[par_ranking[0]] for par_ranking in ranking]

    def _palabras(self, datos: VersionData, query: str) -> List[str]:
        """Palabras de la query con el tokenizer del proyecto."""
        return tokenize(TokenizeInput(text=query,
                                      keywords=datos.bm25.keywords))

    def _vectores_query(self, query: str) -> NDArray[np.float32]:
        """Vectores de la query con el Embedder real."""
        return self.embedder.embed_question(
            EmbedQuestionInput(question=query)).vectors

    def lexico(self, processed_dir: str, query: str,
               k: int) -> List[MinimalSource]:
        """Fuentes esperadas de Bm25Ranking (bloque 11)."""
        datos: VersionData = cargar_version(processed_dir)
        bm25: Bm25DataMinerOutput = datos.bm25
        ranking: List[Tuple[str, float]] = Bm25Ranking().rank(
            Bm25RankingInput(query=self._palabras(datos, query), tf=bm25.tf,
                             idf=bm25.idf, lengths=bm25.lengths,
                             avgdl=bm25.avgdl, k=k)).ranking
        return self._fuentes(datos, ranking)

    def semantico(self, processed_dir: str, query: str,
                  k: int) -> List[MinimalSource]:
        """Fuentes esperadas de SemanticRanking (bloque 12)."""
        datos: VersionData = cargar_version(processed_dir)
        assert datos.vectors is not None
        ranking: List[Tuple[str, float]] = SemanticRanking().rank(
            SemanticRankingInput(query=self._vectores_query(query),
                                 vectors=datos.vectors, k=k)).ranking
        return self._fuentes(datos, ranking)

    def hibrido(self, processed_dir: str, query: str,
                k: int) -> List[MinimalSource]:
        """Fuentes esperadas de HybridRanking (bloque 13)."""
        datos: VersionData = cargar_version(processed_dir)
        assert datos.vectors is not None
        bm25: Bm25DataMinerOutput = datos.bm25
        ranking: List[Tuple[str, float]] = HybridRanking().rank(
            HybridRankingInput(query=self._palabras(datos, query),
                               query_vectors=self._vectores_query(query),
                               tf=bm25.tf, idf=bm25.idf,
                               lengths=bm25.lengths, avgdl=bm25.avgdl,
                               vectors=datos.vectors, k=k)).ranking
        return self._fuentes(datos, ranking)


class EmbedderContado:
    """Doble del Embedder (bloque 6): cuenta creaciones y delega en el real."""

    real: Optional[Embedder] = None
    creados: int = 0

    def __init__(self) -> None:
        """Cuenta una creación más."""
        EmbedderContado.creados += 1

    def embed_question(self, data: EmbedQuestionInput) -> EmbedQuestionOutput:
        """Delegado al Embedder real."""
        assert EmbedderContado.real is not None
        return EmbedderContado.real.embed_question(data)

    def embed_index(self, data: EmbedIndexInput) -> EmbedIndexOutput:
        """Delegado al Embedder real."""
        assert EmbedderContado.real is not None
        return EmbedderContado.real.embed_index(data)


class EmbedderSinModelo:
    """Doble del Embedder: el modelo no está descargado y no hay red."""

    def __init__(self) -> None:
        """Falla como Embedder() sin modelo (outputs del bloque 6)."""
        raise FileNotFoundError(MISSING_MODEL_MESSAGE)


class Ayuda:
    """Constantes del corpus y helpers, accesibles desde los tests."""

    RUTA_FP8: str = RUTA_FP8
    RUTA_ENGINE: str = RUTA_ENGINE
    RUTA_CUDA: str = RUTA_CUDA
    RUTA_SCHEDULER: str = RUTA_SCHEDULER
    RUTA_LARGA: str = RUTA_LARGA
    CORPUS_VLLM: Corpus = CORPUS_VLLM
    N_CHUNKS: int = 4
    indexar_lexico = staticmethod(indexar_lexico)
    cargar_version = staticmethod(cargar_version)
    hashes_corpus = staticmethod(hashes_corpus)
    leer_eventos = staticmethod(leer_eventos)
    mensajes = staticmethod(mensajes)
    entradas_cache = staticmethod(entradas_cache)
    romper_puntero = staticmethod(romper_puntero)
    escribir_dataset = staticmethod(escribir_dataset)


@pytest.fixture
def ayuda() -> Type[Ayuda]:
    """Acceso a las constantes del corpus y a los helpers."""
    return Ayuda


@pytest.fixture(scope="session")
def embedder_real() -> Embedder:
    """Un único Embedder real para toda la sesión."""
    return Embedder()


@pytest.fixture
def embedder_contado(monkeypatch: pytest.MonkeyPatch,
                     embedder_real: Embedder) -> Type[EmbedderContado]:
    """Sustituye el Embedder por el doble que cuenta creaciones."""
    EmbedderContado.real = embedder_real
    EmbedderContado.creados = 0
    monkeypatch.setattr("src.indexing.embedder.Embedder", EmbedderContado)
    return EmbedderContado


@pytest.fixture
def embedder_sin_modelo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sustituye el Embedder por uno que no encuentra el modelo."""
    monkeypatch.setattr("src.indexing.embedder.Embedder", EmbedderSinModelo)


@pytest.fixture
def oraculo(embedder_real: Embedder) -> OraculoRanking:
    """Ranking esperado calculado con los bloques 11, 12 y 13."""
    return OraculoRanking(embedder_real)


@pytest.fixture
def processed_dir(tmp_path: Path) -> str:
    """Carpeta procesada fuera de la ruta por defecto, aún sin crear."""
    return str(tmp_path / "indices" / "processed")


@pytest.fixture
def indice_lexico(processed_dir: str) -> str:
    """Versión activa del corpus vLLM sin vectores (solo léxica)."""
    return guardar_version(processed_dir, CORPUS_VLLM, None)


@pytest.fixture
def indice_completo(processed_dir: str, embedder_real: Embedder) -> str:
    """Versión activa del corpus vLLM con vectores."""
    return guardar_version(processed_dir, CORPUS_VLLM, embedder_real)


@pytest.fixture
def indice_chunk_maximo(processed_dir: str) -> str:
    """Versión con un único chunk de exactamente 2000 caracteres."""
    return guardar_version(processed_dir, CORPUS_CHUNK_MAXIMO, None)


@pytest.fixture
def reindexar_v2() -> Callable[[str], str]:
    """Devuelve la función que reindexa con el corpus cambiado (v2)."""
    def reindexar(processed_dir: str) -> str:
        return guardar_version(processed_dir, CORPUS_VLLM_V2, None)
    return reindexar


@pytest.fixture
def run_log(tmp_path: Path) -> RunLog:
    """RunLog del comando search en una carpeta temporal."""
    return RunLog(str(tmp_path / "logs"), "search")


@pytest.fixture
def run_log_dataset(tmp_path: Path) -> RunLog:
    """RunLog del comando search_dataset en una carpeta temporal."""
    return RunLog(str(tmp_path / "logs"), "search_dataset")


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Cierre automático: marca el bloque 14 solo si todo pasó."""
    if exitstatus == 0 and session.testscollected > 0:
        conexion: sqlite3.Connection = sqlite3.connect(RUTA_PROJECT_DB)
        conexion.execute('UPDATE blocks SET constraints = 1, prohibitions = 1, '
                         f'descriptions = 1 WHERE id = {ID_BLOQUE}')
        conexion.commit()
        conexion.close()
