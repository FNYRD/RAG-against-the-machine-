"""Pydantic models of spec point 4.9 and the internal models (chunk, version
settings, BM25 data, run log event).
"""

import uuid
from typing import Any, ClassVar, Dict, FrozenSet, List

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.shared.defaults import MAX_CHUNK_SIZE


class MinimalSource(BaseModel):
    """Character range of a corpus file; no range is rejected here."""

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
    """Piece of a corpus file made by index."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    text: str
    source: MinimalSource
    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)

    @model_validator(mode="after")
    def check_text_and_range(self) -> "Chunk":
        """Reject a range or a text that index could only produce by a bug.

        Returns:
            The chunk, unchanged.

        Raises:
            ValueError: If the range starts below 0 or is not valid, or if
                the text length differs from the range width.
        """
        first: int = self.source.first_character_index
        if first < 0 or not self.source.has_valid_range(self.max_chunk_size):
            raise ValueError("chunk range is not valid")
        if len(self.text) != self.source.last_character_index - first:
            raise ValueError("chunk text length differs from its range")
        return self


class IndexSettings(BaseModel):
    """Settings an index version was built with."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    max_chunk_size: int = Field(ge=1, le=MAX_CHUNK_SIZE)
    embedding_model: str | None


class TokenizeInput(BaseModel):
    """Input of tokenize: a text and the words that stay whole."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    text: str
    keywords: FrozenSet[str]


class FindKeywordsInput(BaseModel):
    """Input of find_keywords: the texts of a knowledge base."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    texts: List[str]


class ContentHashInput(BaseModel):
    """Input of content_hash: the bytes of a file."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    content: bytes


class KeywordsHashInput(BaseModel):
    """Input of keywords_hash: the words that stay whole."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    keywords: FrozenSet[str]


class FindPathsInput(BaseModel):
    """Input of find_paths: the folder with the corpus to index."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    raw_dir: str


class UnansweredQuestion(BaseModel):
    """Question without sources nor answer."""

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
    """Question with its correct sources and answer."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Dataset of questions."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Sources retrieved for one question."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources of one question plus the generated answer."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset."""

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
    """Output of answer_dataset."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    search_results: List[MinimalAnswer]
    k: int


class HealthStatus(BaseModel):
    """Response of /health."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        strict=True, extra="ignore")

    index_loaded: bool
    loaded_version: str | None
    active_version: str | None
    action_suggest: str | None
