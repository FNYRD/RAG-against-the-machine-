"""Embedder: turns the chunks and the query into vectors with the
embedding model.
"""

from typing import Dict, List, Tuple

import numpy as np
from numpy.typing import NDArray
from huggingface_hub.utils import disable_progress_bars
from huggingface_hub.utils import logging as hub_logging
from sentence_transformers import SentenceTransformer
from transformers import BatchEncoding, PreTrainedTokenizerBase
from transformers.utils import logging as transformers_logging

from src.shared.defaults import (EMBEDDING_DIMENSION, EMBEDDING_MODEL,
                                 MISSING_MODEL_MESSAGE, WINDOW_TOKENS)
from src.shared.models import (Chunk, EmbedIndexInput, EmbedIndexOutput,
                               EmbedQuestionInput, EmbedQuestionOutput)


class Embedder:
    """Loads the embedding model once and turns texts into vectors of
    length 1, one row per window of 254 tokens; it never ranks.
    """

    def __init__(self) -> None:
        """Load the embedding model on the CPU.

        Raises:
            FileNotFoundError: If the model is not in the cache and cannot
                be downloaded.
        """
        transformers_logging.disable_progress_bar()
        transformers_logging.set_verbosity_error()
        hub_logging.set_verbosity_error()
        disable_progress_bars()
        self._model: SentenceTransformer = self._load()
        self._tokenizer: PreTrainedTokenizerBase = self._model.tokenizer

    @staticmethod
    def _load() -> SentenceTransformer:
        """Load the model from the cache, or download it when missing.

        Returns:
            The model on the CPU.

        Raises:
            FileNotFoundError: If it is not in the cache and the download
                fails.
        """
        try:
            return SentenceTransformer(
                EMBEDDING_MODEL, device="cpu", local_files_only=True)
        except OSError:
            pass
        try:
            return SentenceTransformer(EMBEDDING_MODEL, device="cpu")
        except OSError as error:
            raise FileNotFoundError(MISSING_MODEL_MESSAGE) from error

    def embed_index(self, data: EmbedIndexInput) -> EmbedIndexOutput:
        """Give vectors to every file of the new version.

        A path in new_added, or without old vectors, is embedded; every
        other path keeps its old vectors; deleted paths are dropped.

        Args:
            data: The new version and the vectors of the previous one.

        Returns:
            Every path of new_index with its hash and its vectors.
        """
        vectors: Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]] = {}
        texts: List[str] = []
        spans: List[Tuple[str, str, int, int]] = []
        path: str
        file_hash: str
        chunks: List[Chunk]
        for path, (file_hash, chunks) in data.new_index.items():
            if path not in data.new_added and path in data.old_vectors:
                vectors[path] = (file_hash,
                                 dict(data.old_vectors[path][1]))
                continue
            vectors[path] = (file_hash, {})
            chunk: Chunk
            for chunk in chunks:
                windows: List[str] = self._windows(self._chunk_text(chunk))
                spans.append((path, chunk.id, len(texts),
                              len(texts) + len(windows)))
                texts.extend(windows)
        matrix: NDArray[np.float32] = self._encode(texts)
        chunk_id: str
        start: int
        end: int
        for path, chunk_id, start, end in spans:
            vectors[path][1][chunk_id] = matrix[start:end]
        return EmbedIndexOutput(vectors=vectors)

    def embed_question(self, data: EmbedQuestionInput) -> EmbedQuestionOutput:
        """Turn the query into one vector per window.

        Args:
            data: The query.

        Returns:
            A float32 matrix (windows, 384) of rows of length 1.
        """
        return EmbedQuestionOutput(
            vectors=self._encode(self._windows(data.question)))

    @staticmethod
    def _chunk_text(chunk: Chunk) -> str:
        """Join the header and the text of a chunk.

        Args:
            chunk: The chunk.

        Returns:
            The header, a line break and the text, or only the text when
            the chunk has no header.
        """
        if chunk.header is None:
            return chunk.text
        return chunk.header + "\n" + chunk.text

    def _windows(self, text: str) -> List[str]:
        """Cut a text into pieces of at most 254 tokens of the model.

        Args:
            text: The text.

        Returns:
            The text alone when it fits, else its pieces in order, cut on
            token limits of the original text.
        """
        encoding: BatchEncoding = self._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True,
            verbose=False)
        offsets: List[Tuple[int, int]] = encoding["offset_mapping"]
        if len(offsets) <= WINDOW_TOKENS:
            return [text]
        windows: List[str] = []
        first: int
        for first in range(0, len(offsets), WINDOW_TOKENS):
            last: int = min(first + WINDOW_TOKENS, len(offsets)) - 1
            windows.append(text[offsets[first][0]:offsets[last][1]])
        return windows

    def _encode(self, texts: List[str]) -> NDArray[np.float32]:
        """Run the model on the texts.

        Args:
            texts: The texts, each one at most 254 tokens.

        Returns:
            A float32 matrix (texts, 384) of rows of length 1; (0, 384)
            when there is no text.
        """
        if not texts:
            return np.zeros((0, EMBEDDING_DIMENSION), dtype=np.float32)
        matrix: NDArray[np.float32] = self._model.encode(
            texts, batch_size=32, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False)
        return matrix.astype(np.float32, copy=False)
