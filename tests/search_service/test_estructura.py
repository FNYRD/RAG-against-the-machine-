"""Tests de estructura del bloque 14 sobre el código de src/ (análisis con ast)."""
import ast
from pathlib import Path
from typing import List, Set

RAIZ: Path = Path(__file__).resolve().parents[2]
SRC: Path = RAIZ / "src"
SERVICIO: Path = SRC / "services" / "search_service.py"
RETRIEVERS: Set[str] = {"Bm25Retriever", "SemanticRetriever",
                        "HybridRetriever"}
SALIDAS_PROHIBIDAS: Set[str] = {"print", "exit", "quit", "_exit",
                                "SystemExit"}


def nombres_usados(ruta: Path) -> Set[str]:
    """Nombres, atributos e imports que aparecen en el código del archivo."""
    arbol: ast.AST = ast.parse(ruta.read_text(encoding="utf-8"))
    nombres: Set[str] = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Name):
            nombres.add(nodo.id)
        elif isinstance(nodo, ast.Attribute):
            nombres.add(nodo.attr)
        elif isinstance(nodo, ast.alias):
            nombres.add(nodo.name.split(".")[-1])
    return nombres


def archivos_del_bloque() -> List[Path]:
    """search_service.py y los archivos de retriever de src/retrieval/."""
    return [SERVICIO] + sorted((SRC / "retrieval").glob("*retriever.py"))


def test_ningun_otro_archivo_nombra_un_retriever_concreto() -> None:
    """acceptance MUST NOT 1 / constraints 9: fuera de search_service.py y los retrievers nadie nombra un retriever concreto."""
    permitidos: Set[Path] = set(archivos_del_bloque())
    culpables: List[str] = [
        str(ruta.relative_to(RAIZ)) for ruta in sorted(SRC.rglob("*.py"))
        if ruta not in permitidos and nombres_usados(ruta) & RETRIEVERS]
    assert culpables == []


def test_servicio_y_retrievers_no_imprimen_ni_salen() -> None:
    """acceptance MUST NOT 5: ni el servicio ni los retrievers usan print, exit ni SystemExit."""
    culpables: List[str] = [
        str(ruta.relative_to(RAIZ)) for ruta in archivos_del_bloque()
        if nombres_usados(ruta) & SALIDAS_PROHIBIDAS]
    assert culpables == []
