"""Default values and fixed limits (e.g. max_chunk_size ceiling 2000); filled
only by the cli and the api server.
"""

MAX_CHUNK_SIZE: int = 2000

INDEXED_EXTENSIONS: tuple[str, ...] = (".py", ".md", ".txt")

METHODS: tuple[str, ...] = ("lexical", "semantic", "hybrid")
DEFAULT_METHOD: str = "lexical"

DEFAULT_RAW_DIR: str = "data/raw"
DEFAULT_PROCESSED_DIR: str = "data/processed"
DEFAULT_LOG_DIR: str = "logs"

EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
GENERATION_MODEL: str = "Qwen/Qwen3-0.6B"
