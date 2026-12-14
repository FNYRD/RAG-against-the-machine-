"""Default values, fixed limits and constants of every module (e.g.
max_chunk_size ceiling 2000)."""

import ast
import pickle
import re
from typing import Dict, FrozenSet, Pattern, Tuple, Type

MAX_CHUNK_SIZE: int = 2000

INDEXED_EXTENSIONS: tuple[str, ...] = (".py", ".md", ".txt")

METHODS: tuple[str, ...] = ("lexical", "semantic", "hybrid")
DEFAULT_METHOD: str = "lexical"

DEFAULT_RAW_DIR: str = "data/raw"
DEFAULT_PROCESSED_DIR: str = "data/processed"
DEFAULT_LOG_DIR: str = "logs"

EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384
WINDOW_TOKENS: int = 254
MISSING_MODEL_MESSAGE: str = (
    f"embedding model {EMBEDDING_MODEL} not available: not downloaded and "
    "no connection; run make install"
)
GENERATION_MODEL: str = "Qwen/Qwen3-0.6B"

POINTER_FILE: str = "ACTIVE"
POINTER_TEMP_FILE: str = "ACTIVE.tmp"
WRITING_DIR: str = "v_writing"
CHUNKS_FILE: str = "chunks.json"
BM25_FILE: str = "bm25.json"
SETTINGS_FILE: str = "settings.json"
VECTORS_FILE: str = "vectors.npy"
VECTORS_TEMP_FILE: str = "vectors.npy.tmp"
VERSION_NAME: Pattern[str] = re.compile(r"v(\d+)_(\d+)")
STORE_READ_ERRORS: Tuple[Type[BaseException], ...] = (
    OSError,
    ValueError,
    KeyError,
    TypeError,
    AttributeError,
    IndexError,
    EOFError,
    pickle.UnpicklingError,
)

MAX_CHUNK_SIZE_MESSAGE: str = (
    f"max_chunk_size must be between 1 and {MAX_CHUNK_SIZE}")
EMPTY_RAW_MESSAGE: str = "{raw_dir} not found or empty"
OUT_OF_MEMORY_MESSAGE: str = (
    "index failed: the machine ran out of memory")
BACKGROUND_PID_FILE: str = "EMBEDDING.pid"
BACKGROUND_MODULE: str = "src"

BM25_K1: float = 1.2
BM25_B: float = 0.75

RRF_C: int = 100

WORD_PATTERN: Pattern[str] = re.compile(r"[^\W_]+")

ALWAYS_WHOLE_WORDS: FrozenSet[str] = frozenset({"qwen", "minilm", "loras"})
MIN_SPLITS: int = 100
STOP_WORDS: FrozenSet[str] = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such "
    "that the their then there these they this to was will with".split()
)

MD_PYTHON_LABELS: Tuple[str, str] = ("python", "py")
MD_NOT_PARAGRAPH: Pattern[str] = re.compile(
    r"\||<|>|!!!|\?\?\?|\s|\[|!\[|---|\$\$|([-*+]|\d+[.)])\s"
)
MD_TITLE: Pattern[str] = re.compile(r"(#+) ")
MD_ADMONITION: Pattern[str] = re.compile(r"\s*(!!!|\?\?\?)")

BLANKS: str = " \t\r\n"
PY_FUNCTION_NODES: Tuple[Type[ast.FunctionDef], Type[ast.AsyncFunctionDef]] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
)
PY_TRY_NODES: Tuple[Type[ast.Try], Type[ast.Try]] = (
    ast.Try,
    getattr(ast, "TryStar", ast.Try),
)

CMAKE_FILE_NAME: str = "CMakeLists.txt"
CMAKE_PAIRS: Dict[str, str] = {
    "if": "endif",
    "foreach": "endforeach",
    "while": "endwhile",
    "function": "endfunction",
    "macro": "endmacro",
    "block": "endblock",
}
CMAKE_MIDDLES: Tuple[str, ...] = ("elseif", "else")
CMAKE_BLOCK_COMMANDS: Tuple[str, ...] = (
    "elseif",
    "endif",
    "endforeach",
    "endwhile",
    "endfunction",
    "endmacro",
    "endblock",
    "if",
    "else",
    "foreach",
    "while",
    "function",
    "macro",
    "block",
)

HEADER_LABELS: Pattern[str] = re.compile(
    r"^(?:belongs to|description): |(?<=: |, )(?:class|function) ",
    re.MULTILINE,
)
CMAKE_OPERATORS: Pattern[str] = re.compile(
    r"\b(?:STREQUAL|STRLESS|STRGREATER|EQUAL|LESS|GREATER"
    r"|LESS_EQUAL|GREATER_EQUAL|VERSION_EQUAL|VERSION_LESS|VERSION_GREATER"
    r"|VERSION_LESS_EQUAL|VERSION_GREATER_EQUAL|MATCHES|DEFINED|EXISTS"
    r"|IN_LIST|AND|OR|NOT)\b"
)

LOG_TYPES: Tuple[str, ...] = ("warning", "error", "info", "final")
LOG_FINAL_TYPE: str = "final"
LOG_TYPE_MESSAGE: str = "type must be one of: warning, error, info, final"
LOG_FILE_SUFFIX: str = ".jsonl"
LOG_TIME_FORMAT: str = "%Y-%m-%d_%H-%M-%S"
NO_LOG_FILE: str = "no file"
LOG_WRITE_FAILED_MESSAGE: str = (
    "cannot write the run log ({cause}); events stay in memory and go only "
    "to stderr until the write works again"
)

LOG_WARNING_TYPE: str = "warning"
LOG_INFO_TYPE: str = "info"

CACHE_DIR: str = "cache"
CACHE_SUFFIX: str = ".json"
CACHE_TEMP_SUFFIX: str = ".tmp"
CACHE_KEY_SEPARATOR: str = "k"
CACHE_ANSWER_FIELD: str = "answer"
CACHE_NO_ENTRY: object = object()
CACHE_READ_ERRORS: Tuple[Type[BaseException], ...] = (
    OSError,
    ValueError,
    RecursionError,
)
CACHE_HIT_MESSAGE: str = "served from cache: {version}"
CACHE_CORRUPT_MESSAGE: str = (
    "ignored an unreadable cache entry ({path}: {cause}); the result is "
    "computed again"
)
CACHE_WRITE_FAILED_MESSAGE: str = (
    "cannot write the cache entry ({path}: {cause}); the result is returned "
    "but not stored"
)
CACHE_VERSION_FAILED_MESSAGE: str = (
    "cannot read the active version ({cause}); the cache is not used"
)

NEGATIVE_COUNT_MESSAGE: str = "k must be >= 0"
EMPTY_QUERY_MESSAGE: str = "query must not be empty"
METHOD_MESSAGE: str = "method must be lexical, semantic or hybrid"
NO_INDEX_MESSAGE: str = "run index first"
NO_TERM_MESSAGE: str = "no indexed term matches the query"
METHOD_UNAVAILABLE_MESSAGE: str = "method {method} is not available: {reason}"
NO_VECTORS_REASON: str = "embeddings not computed yet"
RESULTS_CAPPED_MESSAGE: str = "results {total}/{total}"
FEWER_RESULTS_MESSAGE: str = (
    "only {found} of {k} results found: no more chunks hold a query word")
NO_DATASET_MESSAGE: str = "dataset_path not found: {path}"
DATASET_FOLDER_MESSAGE: str = "dataset_path is a folder: {path}"
BAD_JSON_MESSAGE: str = (
    "malformed JSON in {path} at line {line}, column {column}")
BAD_TEXT_MESSAGE: str = "cannot read {path} as JSON: {cause}"
BAD_DATASET_MESSAGE: str = (
    "{path} is not a RagDataset: {location}: {cause} ({count} errors)")
SAVE_DIRECTORY_MESSAGE: str = "save_directory not usable: {path}: {cause}"
NO_QUESTIONS_MESSAGE: str = "0 questions"
DUPLICATE_QUESTION_MESSAGE: str = "duplicated question_id, question skipped"
EMPTY_QUESTION_MESSAGE: str = "empty question, no sources"
NONSENSE_QUESTION_MESSAGE: str = (
    "no indexed term matches the question, no sources")
SEARCH_PROGRESS_LABEL: str = "Searching"

ANSWER_ZERO_MESSAGE: str = "k must be >= 1 for answer"
ANSWER_INSTRUCTIONS: str = (
    "Answer the question using only the sources. Be short and precise.")
ANSWER_TOKENS: int = 200
PROMPT_TOKEN_LIMIT: int = 3200
THINK_BLOCK: Pattern[str] = re.compile(
    r"<think>.*?(</think>|\Z)", re.DOTALL)
GENERATION_PARAMETERS: str = (
    f"thinking=off;max_new_tokens={ANSWER_TOKENS};"
    f"max_prompt_tokens={PROMPT_TOKEN_LIMIT};{ANSWER_INSTRUCTIONS}")
SOURCE_BLOCK: str = "Source {number}: {path}\n{text}"
QUESTION_BLOCK: str = "Question: {question}"
MISSING_GENERATOR_MESSAGE: str = (
    "generation model " + GENERATION_MODEL + " cannot be loaded: {cause}; "
    "check the connection and the free disk space, or run make install"
)
BROKEN_SOURCE_MESSAGE: str = (
    "source not used and removed from the answer ({path}: {reason})")
INVALID_SOURCE_MESSAGE: str = (
    "source not used ({path}: {reason}); run index and search_dataset again")
UNREADABLE_REASON: str = "the file cannot be read"
NOT_UTF8_REASON: str = "the file is not UTF-8"
BAD_RANGE_REASON: str = "the range is empty, inverted or too wide"
OUTSIDE_RANGE_REASON: str = "the range is outside the file"
NO_HASH_REASON: str = "no hash of the file in file_hashes"
CHANGED_REASON: str = "the file changed since the search"
CONTEXT_LIMIT_MESSAGE: str = (
    "only {used}/{total} sources were used to generate the answer "
    "(context limit)")
NO_SOURCE_MESSAGE: str = "no valid source, the answer is empty"
EMPTY_ANSWER_MESSAGE: str = "the model gave an empty answer"
UNANSWERED_MESSAGE: str = (
    "{unanswered}/{total} questions have no answer; details in {log}")
NO_RESULTS_FILE_MESSAGE: str = (
    "student_search_results_path not found: {path}")
RESULTS_FOLDER_MESSAGE: str = (
    "student_search_results_path is a folder: {path}")
BAD_RESULTS_MESSAGE: str = (
    "{path} is not a StudentSearchResults: {location}: {cause} "
    "({count} errors)")
ANSWER_PROGRESS_LABEL: str = "Answering"

DEFAULT_REPORT_DIR: str = "data/output/evaluation_reports"
RECALL_CUTOFFS: Tuple[int, ...] = (1, 3, 5, 10)
IOU_THRESHOLD: float = 0.05
UNKNOWN_VALUE: str = "unknown"
REPORT_NAME: str = "{dataset}_{index_version}_{method}_k{k}.json"
UNANSWERED_DATASET_MESSAGE: str = (
    "dataset_path must be an AnsweredQuestions dataset")
NO_COMMON_ID_MESSAGE: str = "no common question_id"
NO_SOURCES_MESSAGE: str = (
    "no question of the dataset has sources: recall cannot be computed")
WIDE_SOURCE_MESSAGE: str = (
    "source {path}:{first}-{last} has {width} characters, more than {limit}")
EXTRA_QUESTION_MESSAGE: str = "question not in the dataset, ignored"
NO_SOURCES_WARNING: str = "question without sources, left out of the average"
MISSING_RECALL_MESSAGE: str = "recall@{n} needs k >= {n} (file has k = {k})"
REPORT_DIR_MESSAGE: str = "report_dir not usable: {path}: {cause}"
LOG_ERROR_TYPE: str = "error"

SEARCH_SAVE_DIR: str = "data/output/search_results/search"
SEARCH_FILE_NAME: str = "search_{stamp}{tail}.json"
BACKGROUND_COMMAND: str = "_embed"
EMBED_LOG_NAME: str = "embed"
INDEX_DONE_MESSAGE: str = (
    "Ingestion complete! Indexed {chunks} chunks under {processed_dir} "
    "(version {version}: {reprocessed} files reprocessed, {copied} copied)")
INDEX_UP_TO_DATE_MESSAGE: str = "index already up to date: {version}"
SERVER_NOTICE_MESSAGE: str = (
    "if the API server is running, it will load {version} on its next "
    "request")
NO_PERMISSION_FOLDER_MESSAGE: str = "folder skipped, no permission: {path}"
SKIPPED_FILE_MESSAGE: str = "file skipped: {path}: {reason}"
REBUILD_MESSAGE: str = (
    "previous index version not reused, full rebuild: {reason}")
SAVED_SEARCH_MESSAGE: str = "Saved student_search_results to {path}"
SEARCHED_MESSAGE: str = "Processed {questions} questions"
SAVED_ANSWERS_MESSAGE: str = (
    "Saved student_search_results_and_answer to {path}")
ANSWERED_MESSAGE: str = (
    "Processed {questions} questions, {unanswered} without answer")
RECALL_LINE: str = "Recall@{n}: {recall:.3f}"
REPORT_PATH_MESSAGE: str = "Report: {path}"
INTERRUPTED_MESSAGE: str = "interrupted by Ctrl+C"

API_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 1024
MIN_PORT: int = 1024
MAX_PORT: int = 65535
SERVER_SEARCH_LOG_NAME: str = "server_search"
SERVER_ANSWER_LOG_NAME: str = "server_answer"
SERVER_HEALTH_LOG_NAME: str = "server_health"
QUEUE_FULL_MESSAGE: str = "the answer queue is full, try again later"
GENERATION_FAILED_MESSAGE: str = "answer generation failed: {reason}"
SHUTTING_DOWN_MESSAGE: str = "server is shutting down"
SECOND_INTERRUPT_MESSAGE: str = "interrupted by a second Ctrl+C"
NO_READABLE_SOURCE_ANSWER: str = "the answer does not match any source"
LISTENING_MESSAGE: str = "server listening on http://{host}:{port}"
INVALID_PORT_MESSAGE: str = "port not valid: {port}"
NOT_SERVED_MESSAGE: str = "{count} request not served"
ANSWER_INTERRUPTED_MESSAGE: str = "answer interrupted by the user"
SERVER_CLOSED_MESSAGE: str = "server closed"
NO_INDEX_SUGGESTION: str = "no index found: run index"
FAILED_VERSION_SUGGESTION: str = (
    "{failure}; still serving the previous version; run index again")
