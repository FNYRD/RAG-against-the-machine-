"""Pydantic models of spec point 4.9 and the internal models (chunk, version
settings, BM25 data, run log event).
"""

import uuid
from typing import (Any, ClassVar, Dict, FrozenSet, List, NamedTuple,
                    Optional, Tuple)

import numpy as np
from numpy.typing import NDArray
from pydantic import (AliasChoices, BaseModel, ConfigDict, Field,
                      field_validator, model_validator)

from src.shared.defaults import (ANSWER_ZERO_MESSAGE,
                                 EMBEDDING_DIMENSION,
                                 EMPTY_QUERY_MESSAGE,
                                 INDEXED_EXTENSIONS,
                                 INVALID_PORT_MESSAGE,
                                 LOG_TYPES,
                                 LOG_TYPE_MESSAGE,
                                 MAX_CHUNK_SIZE,
                                 MAX_CHUNK_SIZE_MESSAGE,
                                 MAX_PORT,
                                 METHODS,
                                 METHOD_MESSAGE,
                                 MIN_PORT,
                                 NEGATIVE_COUNT_MESSAGE)


class MinimalSource(BaseModel):
    """Character range of a corpus file; no range is rejected here.

    Attributes:
        file_path: Path of the corpus file.
        first_character_index: Position of the first character.
        last_character_index: Position after the last character.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    file_path: str
    first_character_index: int
    last_character_index: int

    def has_valid_range(self, max_chunk_size: int = MAX_CHUNK_SIZE) -> bool:
        """Tell if the range is in order and fits in a maximum size.

        Args:
            max_chunk_size: Greatest width allowed, in characters; a value
                above MAX_CHUNK_SIZE counts as MAX_CHUNK_SIZE.

        Returns:
            True if the last index is greater than the first one and their
            difference does not exceed the allowed width.
        """
        width: int = self.last_character_index - self.first_character_index
        return 0 < width <= min(max_chunk_size, MAX_CHUNK_SIZE)


class Chunk(BaseModel):
    """Piece of a corpus file made by index.

    The header is context kept apart from the text and not counted in
    max_chunk_size; it is required, and None means the chunk has none.

    Attributes:
        id: Identifier of the chunk, "file_path:first-last" made of the
            file path and the character range of its source.
        text: Characters of the file inside the range of the source.
        source: File path and character range of the chunk.
        max_chunk_size: Maximum chunk size it was cut with.
        header: Context of the chunk, or None when it has none.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    id: str
    text: str
    source: MinimalSource
    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)
    header: str | None

    @model_validator(mode="after")
    def check_text_and_range(self) -> "Chunk":
        """Reject a range or a text that index could only produce by a bug.

        Returns:
            The chunk, unchanged.

        Raises:
            ValueError: If the range starts below 0 or is not valid, if
                the text length differs from the range width, or if the id
                differs from "file_path:first-last" of the source.
        """
        first: int = self.source.first_character_index
        if first < 0 or not self.source.has_valid_range(self.max_chunk_size):
            raise ValueError("chunk range is not valid")
        if len(self.text) != self.source.last_character_index - first:
            raise ValueError("chunk text length differs from its range")
        expected_id: str = (
            f"{self.source.file_path}:{first}"
            f"-{self.source.last_character_index}"
        )
        if self.id != expected_id:
            raise ValueError("chunk id differs from its path and range")
        return self


class IndexSettings(BaseModel):
    """Settings an index version was built with.

    Attributes:
        max_chunk_size: Maximum chunk size, from 1 to MAX_CHUNK_SIZE.
        embedding_model: Name of the embedding model, or None.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)
    embedding_model: str | None


class TokenizeInput(BaseModel):
    """Input of tokenize: a text and the words that stay whole.

    Attributes:
        text: Text to split into words.
        keywords: Lowercase words that are not split.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    text: str
    keywords: FrozenSet[str]


class FindKeywordsInput(BaseModel):
    """Input of find_keywords: the texts of a knowledge base.

    Attributes:
        texts: Texts where the keywords are searched.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    texts: List[str]


class ContentHashInput(BaseModel):
    """Input of content_hash: the bytes of a file.

    Attributes:
        content: Bytes to hash.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    content: bytes


class KeywordsHashInput(BaseModel):
    """Input of keywords_hash: the words that stay whole.

    Attributes:
        keywords: Words to hash.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    keywords: FrozenSet[str]


class FindPathsInput(BaseModel):
    """Input of find_paths: the folder with the corpus to index.

    Attributes:
        raw_dir: Path of the folder with the corpus.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    raw_dir: str


class ChunkTextInput(BaseModel):
    """Input of chunk_text: a file text, its path and the chunk size.

    Attributes:
        text: Text of the file; it may be empty.
        file_path: Path of the file; it ends in one of INDEXED_EXTENSIONS.
        max_chunk_size: Maximum chunk size, from 1 to MAX_CHUNK_SIZE.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    text: str
    file_path: str
    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)

    @field_validator("file_path")
    @classmethod
    def check_extension(cls, file_path: str) -> str:
        """Reject a file that no chunker can cut.

        Args:
            file_path: Path of the file, already checked to be a str.

        Returns:
            The path, unchanged.

        Raises:
            ValueError: If the path does not end in one of
                INDEXED_EXTENSIONS, in lowercase.
        """
        if not file_path.endswith(INDEXED_EXTENSIONS):
            raise ValueError("file path extension is not indexed")
        return file_path


class ChunkInput(BaseModel):
    """Input of Chunking.chunking: the files to index, the previous version
    and the chunk size.

    Only the types are checked: a path that does not exist or is a folder
    is accepted here and skipped when it is read.

    Attributes:
        paths: Paths of the files to index.
        old_index: Previous index version, path to (content hash, chunks);
            empty means full rebuild.
        max_chunk_size: Maximum chunk size, from 1 to MAX_CHUNK_SIZE.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    paths: List[str]
    old_index: Dict[str, Tuple[str, List[Chunk]]]
    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)


class ChunkingOutput(NamedTuple):
    """Output of Chunking.chunking; not validated, mypy checks its types.

    Attributes:
        new_index: Every valid file that exists now, path to (content hash,
            chunks); the next run receives it as old_index.
        new_added: Only the new or changed files, same shape as new_index.
        logs: Files skipped because they could not be used, path to reason.
    """

    new_index: Dict[str, Tuple[str, List[Chunk]]]
    new_added: Dict[str, Tuple[str, List[Chunk]]]
    logs: Dict[str, str]


class Bm25DataMinerInput(BaseModel):
    """Input of Bm25DataMiner.get_stats: every chunk of the index.

    Attributes:
        chunks: The chunks of every file, in one flat list; at least one.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    chunks: List[Chunk] = Field(min_length=1)


class Bm25DataMinerOutput(NamedTuple):
    """Output of Bm25DataMiner.get_stats; not validated, mypy checks its
    types.

    Attributes:
        tf: Word to {chunk id: times the word is in that chunk}.
        idf: Word to its idf, computed from df and the number of chunks.
        lengths: Chunk id to its number of tokens.
        avgdl: Average number of tokens of a chunk.
        keywords: Words that tokenize keeps whole, to tokenize queries.
    """

    tf: Dict[str, Dict[str, int]]
    idf: Dict[str, float]
    lengths: Dict[str, int]
    avgdl: float
    keywords: FrozenSet[str]


class Bm25RankingInput(BaseModel):
    """Input of Bm25Ranking.rank: the tokenized query, the BM25 data of the
    active version and k.

    Attributes:
        query: The tokenized query, repeated words allowed.
        tf: Word to {chunk id: times the word is in that chunk}.
        idf: Word to its idf.
        lengths: Chunk id to its number of tokens.
        avgdl: Average number of tokens of a chunk.
        k: How many chunks to return at most.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    query: List[str]
    tf: Dict[str, Dict[str, int]]
    idf: Dict[str, float]
    lengths: Dict[str, int]
    avgdl: float
    k: int


class Bm25RankingOutput(NamedTuple):
    """Output of Bm25Ranking.rank; not validated, mypy checks its types.

    Attributes:
        ranking: (chunk id, score) pairs from the highest score to the
            lowest, equal scores by chunk id ascending; at most k.
    """

    ranking: List[Tuple[str, float]]


def _check_embedding_matrix(name: str, matrix: NDArray[np.float32]) -> None:
    """Reject a matrix that is not float32 (rows, 384) with a row.

    Args:
        name: What the matrix is, for the error message.
        matrix: The matrix to check.

    Raises:
        ValueError: If the matrix has another dtype or shape.
    """
    if (matrix.dtype != np.float32 or matrix.ndim != 2
            or matrix.shape[0] < 1
            or matrix.shape[1] != EMBEDDING_DIMENSION):
        raise ValueError(
            f"{name} is not a float32 matrix (rows, {EMBEDDING_DIMENSION})"
        )


class SemanticRankingInput(BaseModel):
    """Input of SemanticRanking.rank: the query vectors, the chunk vectors of
    the active version and k.

    Attributes:
        query: Query vectors, float32 matrix (windows, 384), length 1 rows.
        vectors: Every file of the version, path to (content hash,
            {chunk id: float32 matrix (windows, 384)}).
        k: How many chunks to return at most.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore", arbitrary_types_allowed=True)

    query: NDArray[np.float32]
    vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    k: int

    @field_validator("query")
    @classmethod
    def check_query(
        cls, value: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Reject a query that is not a float32 matrix (rows, 384).

        Args:
            value: The query vectors.

        Returns:
            The same query vectors, not converted.

        Raises:
            ValueError: If the matrix has another dtype or shape.
        """
        _check_embedding_matrix("query", value)
        return value

    @field_validator("vectors")
    @classmethod
    def check_matrices(
        cls, value: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    ) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
        """Reject a chunk matrix that is not float32 (rows, 384).

        Args:
            value: The chunk vectors.

        Returns:
            The same chunk vectors, not converted.

        Raises:
            ValueError: If a matrix has another dtype or shape.
        """
        entry: Tuple[str, Dict[str, NDArray[np.float32]]]
        chunk_id: str
        matrix: NDArray[np.float32]
        for entry in value.values():
            for chunk_id, matrix in entry[1].items():
                _check_embedding_matrix(f"vectors of chunk {chunk_id}", matrix)
        return value


class SemanticRankingOutput(NamedTuple):
    """Output of SemanticRanking.rank; not validated, mypy checks its types.

    Attributes:
        ranking: (chunk id, score) pairs from the highest score to the
            lowest, equal scores by chunk id ascending; at most k.
    """

    ranking: List[Tuple[str, float]]


class HybridRankingInput(BaseModel):
    """Input of HybridRanking.rank: the query as words and as vectors, the
    BM25 data and the chunk vectors of the active version and k.

    Attributes:
        query: The tokenized query, repeated words allowed.
        query_vectors: Query vectors, float32 matrix (windows, 384), length
            1 rows.
        tf: Word to {chunk id: times the word is in that chunk}.
        idf: Word to its idf.
        lengths: Chunk id to its number of tokens.
        avgdl: Average number of tokens of a chunk.
        vectors: Every file of the version, path to (content hash,
            {chunk id: float32 matrix (windows, 384)}).
        k: How many chunks to return at most.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore", arbitrary_types_allowed=True)

    query: List[str]
    query_vectors: NDArray[np.float32]
    tf: Dict[str, Dict[str, int]]
    idf: Dict[str, float]
    lengths: Dict[str, int]
    avgdl: float
    vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    k: int

    @field_validator("query_vectors")
    @classmethod
    def check_query_vectors(
        cls, value: NDArray[np.float32]
    ) -> NDArray[np.float32]:
        """Reject query vectors that are not a float32 matrix (rows, 384).

        Args:
            value: The query vectors.

        Returns:
            The same query vectors, not converted.

        Raises:
            ValueError: If the matrix has another dtype or shape.
        """
        _check_embedding_matrix("query_vectors", value)
        return value

    @field_validator("vectors")
    @classmethod
    def check_matrices(
        cls, value: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    ) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
        """Reject a chunk matrix that is not float32 (rows, 384).

        Args:
            value: The chunk vectors.

        Returns:
            The same chunk vectors, not converted.

        Raises:
            ValueError: If a matrix has another dtype or shape.
        """
        entry: Tuple[str, Dict[str, NDArray[np.float32]]]
        chunk_id: str
        matrix: NDArray[np.float32]
        for entry in value.values():
            for chunk_id, matrix in entry[1].items():
                _check_embedding_matrix(f"vectors of chunk {chunk_id}", matrix)
        return value


class HybridRankingOutput(NamedTuple):
    """Output of HybridRanking.rank; not validated, mypy checks its types.

    Attributes:
        ranking: (chunk id, fused score) pairs from the highest score to the
            lowest, equal scores by chunk id ascending; at most k.
    """

    ranking: List[Tuple[str, float]]


class EmbedIndexInput(BaseModel):
    """Input of Embedder.embed_index: the new version and the old vectors.

    Attributes:
        new_index: Every valid file of the new version, path to (content
            hash, chunks).
        new_added: Only the new or changed files, same shape as new_index.
        old_vectors: Vectors of the previous version, path to (content
            hash, {chunk id: float32 matrix (windows, 384)}); may be empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore", arbitrary_types_allowed=True)

    new_index: Dict[str, Tuple[str, List[Chunk]]]
    new_added: Dict[str, Tuple[str, List[Chunk]]]
    old_vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]

    @field_validator("old_vectors")
    @classmethod
    def check_matrices(
        cls, value: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    ) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
        """Reject a matrix that is not float32 (rows, 384) with a row.

        Args:
            value: The old vectors.

        Returns:
            The same old vectors, not converted.

        Raises:
            ValueError: If a matrix has another dtype or shape.
        """
        entry: Tuple[str, Dict[str, NDArray[np.float32]]]
        chunk_id: str
        matrix: NDArray[np.float32]
        for entry in value.values():
            for chunk_id, matrix in entry[1].items():
                if (matrix.dtype != np.float32 or matrix.ndim != 2
                        or matrix.shape[0] < 1
                        or matrix.shape[1] != EMBEDDING_DIMENSION):
                    raise ValueError(
                        f"vectors of chunk {chunk_id} are not a float32 "
                        f"matrix (rows, {EMBEDDING_DIMENSION})"
                    )
        return value


class EmbedIndexOutput(NamedTuple):
    """Output of Embedder.embed_index; not validated, mypy checks its types.

    Attributes:
        vectors: Every file of new_index, path to (content hash,
            {chunk id: float32 matrix (windows, 384)}).
    """

    vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]


class EmbedQuestionInput(BaseModel):
    """Input of Embedder.embed_question: the text of the query.

    Attributes:
        question: The query to turn into vectors.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    question: str


class EmbedQuestionOutput(NamedTuple):
    """Output of Embedder.embed_question; not validated, mypy checks its
    types.

    Attributes:
        vectors: float32 matrix (windows, 384), one row per window of the
            query.
    """

    vectors: NDArray[np.float32]


class LoadVersionInput(BaseModel):
    """Input of StoreKeeper.load_version: the store to load from.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str


class ActiveVersionInput(BaseModel):
    """Input of StoreKeeper.active_version: the store to ask.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str


class SaveVersionInput(BaseModel):
    """Input of StoreKeeper.save_version: a lexical version to save.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
        chunks: Every file of the version, path to (content hash, chunks).
        bm25: BM25 data of every chunk of the version.
        settings: Settings the version was built with.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str
    chunks: Dict[str, Tuple[str, List[Chunk]]]
    bm25: Bm25DataMinerOutput
    settings: IndexSettings

    @field_validator("bm25", mode="before")
    @classmethod
    def check_bm25_type(cls, value: Any) -> Any:
        """Reject BM25 data that is not a Bm25DataMinerOutput, such as a dict
        or a plain tuple, which pydantic would convert.

        Args:
            value: The BM25 data received.

        Returns:
            The same value, checked field by field afterwards.

        Raises:
            ValueError: If it is not a Bm25DataMinerOutput.
        """
        if not isinstance(value, Bm25DataMinerOutput):
            raise ValueError("bm25 must be a Bm25DataMinerOutput")
        return value


class AddVectorsInput(BaseModel):
    """Input of StoreKeeper.add_vectors: the vectors of one version.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
        version: Name of the version that receives the vectors.
        vectors: Every file of the version, path to (content hash,
            {chunk id: float32 matrix (windows, 384)}).
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore", arbitrary_types_allowed=True)

    processed_dir: str
    version: str
    vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]

    @field_validator("vectors")
    @classmethod
    def check_matrices(
        cls, value: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]
    ) -> Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]:
        """Reject a matrix that is not float32 (rows, 384) with a row.

        Args:
            value: The vectors.

        Returns:
            The same vectors, not converted.

        Raises:
            ValueError: If a matrix has another dtype or shape.
        """
        entry: Tuple[str, Dict[str, NDArray[np.float32]]]
        chunk_id: str
        matrix: NDArray[np.float32]
        for entry in value.values():
            for chunk_id, matrix in entry[1].items():
                if (matrix.dtype != np.float32 or matrix.ndim != 2
                        or matrix.shape[0] < 1
                        or matrix.shape[1] != EMBEDDING_DIMENSION):
                    raise ValueError(
                        f"vectors of chunk {chunk_id} are not a float32 "
                        f"matrix (rows, {EMBEDDING_DIMENSION})"
                    )
        return value


class VersionData(NamedTuple):
    """Content of one loaded index version; not validated, mypy checks its
    types.

    Attributes:
        version: Name of the version, e.g. "v1_2000".
        chunks: Every file, path to (content hash, chunks).
        bm25: BM25 data of every chunk.
        vectors: Every file, path to (content hash, {chunk id: float32
            matrix}), or None until the background process adds them.
        settings: Settings the version was built with.
    """

    version: str
    chunks: Dict[str, Tuple[str, List[Chunk]]]
    bm25: Bm25DataMinerOutput
    vectors: Optional[Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]]
    settings: IndexSettings


class LoadVersionOutput(NamedTuple):
    """Output of StoreKeeper.load_version; not validated, mypy checks its
    types.

    Attributes:
        data: The loaded version, or None when there is no index.
        failure: Why the active version could not be loaded, or None.
    """

    data: Optional[VersionData]
    failure: Optional[str]


class ActiveVersionOutput(NamedTuple):
    """Output of StoreKeeper.active_version; not validated, mypy checks its
    types.

    Attributes:
        version: Name of the active version, or None when there is none.
    """

    version: Optional[str]


class SaveVersionOutput(NamedTuple):
    """Output of StoreKeeper.save_version; not validated, mypy checks its
    types.

    Attributes:
        version: Name of the version left active.
        up_to_date: True when that version was already active.
    """

    version: str
    up_to_date: bool


class AddVectorsOutput(NamedTuple):
    """Output of StoreKeeper.add_vectors; not validated, mypy checks its
    types.

    Attributes:
        version: Name of the version that now has vectors.
    """

    version: str


class IndexInput(BaseModel):
    """Input of IndexBuilder.build: the values of the index command, already
    resolved.

    Attributes:
        raw_dir: Folder with the corpus to index.
        max_chunk_size: Maximum chunk size, from 1 to MAX_CHUNK_SIZE.
        processed_dir: Processed folder that holds the index versions.
        log_dir: Folder of the run log of the background process.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    raw_dir: str
    max_chunk_size: int
    processed_dir: str
    log_dir: str

    @field_validator("max_chunk_size")
    @classmethod
    def check_max_chunk_size(cls, value: int) -> int:
        """Reject a chunk size outside 1..MAX_CHUNK_SIZE with the message of
        spec point 4.1 case 1.

        Args:
            value: The chunk size, already checked to be an int.

        Returns:
            The chunk size, unchanged.

        Raises:
            ValueError: If it is below 1 or above MAX_CHUNK_SIZE.
        """
        if not 1 <= value <= MAX_CHUNK_SIZE:
            raise ValueError(MAX_CHUNK_SIZE_MESSAGE)
        return value


class IndexOutput(NamedTuple):
    """Output of IndexBuilder.build; not validated, mypy checks its types.

    Attributes:
        version: Name of the version left active.
        chunks: Number of chunks of that version.
        processed_dir: Processed folder that holds it.
        reprocessed: Files chunked again (new or changed).
        copied: Files whose chunks were copied from the previous version.
        up_to_date: True when that version was already active.
        non_permission_dir: Folders of the raw folder without read
            permission.
        skipped: Files skipped, path to reason.
        load_failure: Why the previous version could not be loaded (full
            rebuild), or None.
    """

    version: str
    chunks: int
    processed_dir: str
    reprocessed: int
    copied: int
    up_to_date: bool
    non_permission_dir: List[str]
    skipped: Dict[str, str]
    load_failure: Optional[str]


class BackgroundInput(BaseModel):
    """Input of IndexBuilder.run_background: the version that receives the
    vectors.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
        version: Name of the version that receives the vectors.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str
    version: str


class EmbedVersionInput(BaseModel):
    """Input of IndexBuilder.embed_version: the version that receives the
    vectors and the vectors of the previous version.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
        version: Name of the version that receives the vectors.
        old_vectors: Vectors of the previous version, path to (content
            hash, {chunk id: float32 matrix}); may be empty.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore", arbitrary_types_allowed=True)

    processed_dir: str
    version: str
    old_vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]


class EmbedVersionOutput(NamedTuple):
    """Output of IndexBuilder.embed_version; not validated, mypy checks its
    types.

    Attributes:
        version: Name of the version that has vectors.
        embedded: False when the version already had vectors.
    """

    version: str
    embedded: bool


class RunLogInput(BaseModel):
    """Input of RunLog.record: one event of the run log.

    Attributes:
        type: Kind of event: warning, error, info or final (the final
            message of index).
        message: Text of the event; for an error it holds the cause.
        question_id: Identifier of the question the event is about, None
            when it does not apply.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    type: str
    message: str
    question_id: Optional[str] = None

    @field_validator("type")
    @classmethod
    def check_type(cls, value: str) -> str:
        """Reject a type that is not one of LOG_TYPES.

        Args:
            value: The type, already checked to be a str.

        Returns:
            The type, unchanged.

        Raises:
            ValueError: If it is not in LOG_TYPES.
        """
        if value not in LOG_TYPES:
            raise ValueError(LOG_TYPE_MESSAGE)
        return value


class UnansweredQuestion(BaseModel):
    """Question without sources nor answer.

    Attributes:
        question_id: Identifier of the question; a new uuid if not given.
        question: Text of the question.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str

    @model_validator(mode="before")
    @classmethod
    def reject_partial_answered(cls, data: Any) -> Any:
        """Stop a broken answered question from passing as unanswered.

        Args:
            data: Raw input of the model.

        Returns:
            The input, unchanged.

        Raises:
            ValueError: If an UnansweredQuestion gets sources or answer.
        """
        if (
            cls is UnansweredQuestion
            and isinstance(data, dict)
            and {"sources", "answer"} & data.keys()
        ):
            raise ValueError(
                "a question with sources or answer must be a valid "
                "AnsweredQuestion"
            )
        return data


class AnsweredQuestion(UnansweredQuestion):
    """Question with its correct sources and answer.

    Attributes:
        sources: Correct sources of the question.
        answer: Correct answer of the question.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset of questions.

    Attributes:
        rag_questions: Questions of the dataset, answered or not.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Sources retrieved for one question.

    Attributes:
        question_id: Identifier of the question.
        question: Text of the question.
        retrieved_sources: Sources found for the question.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources of one question plus the generated answer.

    Attributes:
        answer: Generated answer.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset.

    Attributes:
        search_results: Retrieved sources of each question.
        k: Number of sources asked for each question.
        file_hashes: Content hash of files, by file path.
        index_version: Index version used by the search, or None.
        max_chunk_size: Maximum chunk size of that version, or None.
        method: Retrieval method used, or None.
        processed_dir: Folder of the processed data, or None.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    search_results: List[MinimalSearchResults]
    k: int
    file_hashes: Dict[str, str] = Field(default_factory=dict)
    index_version: str | None = None
    max_chunk_size: int | None = None
    method: str | None = None
    processed_dir: str | None = None


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset.

    Attributes:
        search_results: Retrieved sources and answer of each question.
        k: Number of sources asked for each question.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    search_results: List[MinimalAnswer]
    k: int


class HealthStatus(BaseModel):
    """Response of /health.

    Attributes:
        index_loaded: True if the server has an index loaded.
        action_suggest: Action suggested to the user, or None.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    index_loaded: bool
    action_suggest: str | None


class GetSearchInput(BaseModel):
    """Input of Cache.get_search: the data that identify a search.

    Attributes:
        processed_dir: Processed folder that holds the cache.
        method: Retrieval method of the search.
        query: Text of the question.
        k: Number of sources asked for.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str
    method: str
    query: str
    k: int


class PutSearchInput(GetSearchInput):
    """Input of Cache.put_search: a search and its result.

    Attributes:
        version: Index version the result was computed with.
        sources: The k sources found.
    """

    version: str
    sources: List[MinimalSource]


class GetAnswerInput(GetSearchInput):
    """Input of Cache.get_answer: a search plus the generation settings.

    Attributes:
        model: Name of the generation model.
        parameters: Text that holds the generation settings, such as the
            thinking mode.
    """

    model: str
    parameters: str


class PutAnswerInput(GetAnswerInput):
    """Input of Cache.put_answer: an answer and what identifies it.

    Attributes:
        version: Index version the answer was computed with.
        answer: Text of the answer.
    """

    version: str
    answer: str


class GetSearchOutput(NamedTuple):
    """Output of Cache.get_search; not validated, mypy checks its types.

    Attributes:
        sources: The stored sources, or None when there is no entry.
    """

    sources: Optional[List[MinimalSource]]


class PutSearchOutput(NamedTuple):
    """Output of Cache.put_search; not validated, mypy checks its types.

    Attributes:
        stored: True if the entry was written.
    """

    stored: bool


class GetAnswerOutput(NamedTuple):
    """Output of Cache.get_answer; not validated, mypy checks its types.

    Attributes:
        answer: The stored answer, or None when there is no entry.
    """

    answer: Optional[str]


class PutAnswerOutput(NamedTuple):
    """Output of Cache.put_answer; not validated, mypy checks its types.

    Attributes:
        stored: True if the entry was written.
    """

    stored: bool


class SearchInput(BaseModel):
    """Input of SearchService.search: the values of the search command,
    already resolved.

    Attributes:
        k: Number of sources asked for, 0 or more.
        query: Text of the question, not blank.
        method: One of METHODS.
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    k: int
    query: str
    method: str
    processed_dir: str

    @field_validator("k")
    @classmethod
    def check_k(cls, value: int) -> int:
        """Reject a negative k.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if value < 0:
            raise ValueError(NEGATIVE_COUNT_MESSAGE)
        return value

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        """Reject an empty query.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if not value.strip():
            raise ValueError(EMPTY_QUERY_MESSAGE)
        return value

    @field_validator("method")
    @classmethod
    def check_method(cls, value: str) -> str:
        """Reject an unknown method.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if value not in METHODS:
            raise ValueError(METHOD_MESSAGE)
        return value


class SearchDatasetInput(BaseModel):
    """Input of SearchService.search_dataset: the values of the
    search_dataset command, already resolved.

    Attributes:
        k: Number of sources asked for each question, 0 or more.
        method: One of METHODS.
        dataset_path: JSON file with the questions.
        save_directory: Folder of the results file.
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    k: int
    method: str
    dataset_path: str
    save_directory: str
    processed_dir: str

    @field_validator("k")
    @classmethod
    def check_k(cls, value: int) -> int:
        """Reject a negative k.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if value < 0:
            raise ValueError(NEGATIVE_COUNT_MESSAGE)
        return value

    @field_validator("method")
    @classmethod
    def check_method(cls, value: str) -> str:
        """Reject an unknown method.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if value not in METHODS:
            raise ValueError(METHOD_MESSAGE)
        return value


class ActiveIndexInput(BaseModel):
    """Input of SearchService.active_index: the store to ask.

    Attributes:
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    processed_dir: str


class SearchOutput(NamedTuple):
    """Output of SearchService.search; not validated, mypy checks its types.

    Attributes:
        sources: Sources found, best first.
    """

    sources: List[MinimalSource]


class SearchDatasetOutput(NamedTuple):
    """Output of SearchService.search_dataset; not validated, mypy checks its
    types.

    Attributes:
        questions: Number of questions written in the results file.
        path: Path of the results file.
    """

    questions: int
    path: str


class ActiveIndexOutput(NamedTuple):
    """Output of SearchService.active_index; not validated, mypy checks its
    types.

    Attributes:
        active: True when there is an index version that can be searched.
        failure: Reason the last version could not be loaded, or None.
    """

    active: bool
    failure: Optional[str]


class AnswerInput(BaseModel):
    """Input of AnswerService.answer: the values of the answer command,
    already resolved.

    Attributes:
        k: Number of sources asked for, 1 or more.
        query: Text of the question, not blank.
        method: One of METHODS.
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    k: int
    query: str
    method: str
    processed_dir: str

    @field_validator("k")
    @classmethod
    def check_k(cls, value: int) -> int:
        """Reject a k below 1.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the messages of spec points 4.2 and 4.4.
        """
        if value < 0:
            raise ValueError(NEGATIVE_COUNT_MESSAGE)
        if value == 0:
            raise ValueError(ANSWER_ZERO_MESSAGE)
        return value

    @field_validator("query")
    @classmethod
    def check_query(cls, value: str) -> str:
        """Reject an empty query.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if not value.strip():
            raise ValueError(EMPTY_QUERY_MESSAGE)
        return value

    @field_validator("method")
    @classmethod
    def check_method(cls, value: str) -> str:
        """Reject an unknown method.

        Args:
            value: The value, already checked for its type.

        Returns:
            The same value.

        Raises:
            ValueError: With the message of spec point 4.2.
        """
        if value not in METHODS:
            raise ValueError(METHOD_MESSAGE)
        return value


class AnswerDatasetInput(BaseModel):
    """Input of AnswerService.answer_dataset: the values of the
    answer_dataset command, already resolved.

    Attributes:
        student_search_results_path: JSON file written by search_dataset.
        save_directory: Folder of the answers file.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    student_search_results_path: str
    save_directory: str


class AnswerOutput(NamedTuple):
    """Output of AnswerService.answer; not validated, mypy checks its types.

    Attributes:
        answer: The question, its readable sources and the answer.
    """

    answer: MinimalAnswer


class AnswerDatasetOutput(NamedTuple):
    """Output of AnswerService.answer_dataset; not validated, mypy checks its
    types.

    Attributes:
        questions: Number of questions written in the answers file.
        unanswered: Number of them with an empty answer.
        path: Path of the answers file.
        log_path: Path of the run log, or NO_LOG_FILE.
    """

    questions: int
    unanswered: int
    path: str
    log_path: str


class EvaluateInput(BaseModel):
    """Input of EvaluationService.evaluate: the values of the evaluate
    command, already resolved.

    Attributes:
        student_search_results_path: JSON file written by search_dataset.
        dataset_path: JSON file with the answered questions.
        report_dir: Folder of the report file.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    student_search_results_path: str
    dataset_path: str
    report_dir: str


class EvaluateOutput(NamedTuple):
    """Output of EvaluationService.evaluate; not validated, mypy checks its
    types.

    Attributes:
        report_path: Path of the JSON report.
        recalls: N to averaged Recall@N, for each N up to k.
        explanations: One message for each N above k.
        log_path: Path of the run log, or NO_LOG_FILE.
    """

    report_path: str
    recalls: Dict[int, float]
    explanations: List[str]
    log_path: str


class ReportRecall(BaseModel):
    """Averaged Recall@N of the evaluation report.

    Attributes:
        Recall_N: The N.
        recall: The average, written as "Recall@N".
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    Recall_N: int
    recall: float = Field(
        validation_alias=AliasChoices("recall", "Recall@N"),
        serialization_alias="Recall@N")


class ReportCorrectSource(BaseModel):
    """Correct source of a question of the evaluation report.

    Attributes:
        id: Number of the source inside its question, from 1.
        file_path: Path of the corpus file.
        first_character_index: Position of the first character.
        last_character_index: Position after the last character.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    id: int
    file_path: str
    first_character_index: int
    last_character_index: int


class ReportFirstCorrect(BaseModel):
    """First hit of a correct source.

    Attributes:
        correct_id: Number of the correct source.
        position: Position of the first retrieved source that hits it, from
            1, or None when none does.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    correct_id: int
    position: Optional[int]


class ReportTouch(BaseModel):
    """Correct source that shares characters with a retrieved source.

    Attributes:
        correct_id: Number of the correct source.
        IoU: Shared characters divided by the characters both cover.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    correct_id: int
    IoU: float


class ReportFoundSource(BaseModel):
    """Retrieved source of a question of the evaluation report.

    Attributes:
        file_path: Path of the corpus file.
        first_character_index: Position of the first character.
        last_character_index: Position after the last character.
        touches: Correct sources that share characters with it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    file_path: str
    first_character_index: int
    last_character_index: int
    touches: List[ReportTouch]


class ReportQuestion(BaseModel):
    """Part of the evaluation report about one question.

    Attributes:
        question_id: Identifier of the question.
        question: Text of the question.
        correct: Correct sources.
        first_correct: First hit of each correct source.
        n_corrects: Correct sources hit by some retrieved source.
        total: Number of correct sources.
        percent_correct: n_corrects divided by total, written as
            "%_correct"; None when total is 0.
        found: Retrieved sources in ranking order.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    question_id: str
    question: str
    correct: List[ReportCorrectSource]
    first_correct: List[ReportFirstCorrect]
    n_corrects: int
    total: int
    percent_correct: Optional[float] = Field(
        validation_alias=AliasChoices("percent_correct", "%_correct"),
        serialization_alias="%_correct")
    found: List[ReportFoundSource]


class EvaluationReport(BaseModel):
    """JSON report written by evaluate.

    Attributes:
        recalls_k: Averaged Recall@N for each N up to k.
        questions: One part for each question of the dataset.
        index_version: Copied from the results file, or None.
        max_chunk_size: Copied from the results file, or None.
        method: Copied from the results file, or None.
        student_search_results_path: Results file evaluated.
        dataset_path: Dataset used.
        date: Local date and time of the run, ISO 8601.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    recalls_k: List[ReportRecall]
    questions: List[ReportQuestion]
    index_version: str | None
    max_chunk_size: int | None
    method: str | None
    student_search_results_path: str
    dataset_path: str
    date: str


class ServerInput(BaseModel):
    """Input of the start of the API server: the values of its command line,
    already resolved.

    Attributes:
        port: Port asked for, from MIN_PORT to MAX_PORT.
        log_dir: Folder of the run logs.
        processed_dir: Processed folder that holds the index versions.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    port: int
    log_dir: str
    processed_dir: str

    @field_validator("port", mode="before")
    @classmethod
    def check_port(cls, value: object) -> int:
        """Reject a port that is not a whole number from MIN_PORT to
        MAX_PORT.

        Args:
            value: The port as the command line gave it.

        Returns:
            The port, unchanged.

        Raises:
            ValueError: If it is not an int or is outside the range.
        """
        if type(value) is not int or not MIN_PORT <= value <= MAX_PORT:
            raise ValueError(INVALID_PORT_MESSAGE.format(port=value))
        return value
