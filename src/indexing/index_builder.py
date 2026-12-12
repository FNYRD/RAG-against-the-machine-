"""Index builder: chains the index pieces and launches the embeddings in a
background process.
"""

import os
import pickle
import signal
import subprocess
import sys
from typing import IO, ClassVar, Dict, List, Optional, Tuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from src.indexing.bm25_data_miner import Bm25DataMiner
from src.indexing.chunking.chunking import Chunking
from src.indexing.embedder import Embedder
from src.indexing.path_finder import find_paths
from src.shared.defaults import (BACKGROUND_COMMAND, BACKGROUND_MODULE,
                                 BACKGROUND_PID_FILE,
                                 EMBEDDING_MODEL, EMPTY_RAW_MESSAGE,
                                 OUT_OF_MEMORY_MESSAGE)
from src.shared.models import (AddVectorsInput, BackgroundInput,
                               Bm25DataMinerInput,
                               Bm25DataMinerOutput, Chunk, ChunkingOutput,
                               ChunkInput, EmbedIndexInput, EmbedIndexOutput,
                               EmbedVersionInput, EmbedVersionOutput,
                               FindPathsInput, IndexInput, IndexOutput,
                               IndexSettings, LoadVersionInput,
                               LoadVersionOutput, SaveVersionInput,
                               SaveVersionOutput, VersionData)
from src.store.storekeeper import StoreKeeper

Vectors: TypeAlias = Dict[str, Tuple[str, Dict[str, NDArray[np.float32]]]]


class IndexBuilder:
    """Builds and activates a lexical index version, then gives it its
    vectors in a background process.
    """

    _launched: ClassVar[List["subprocess.Popen[bytes]"]] = []

    def __init__(self) -> None:
        """Create the storekeeper shared by every call of the object."""
        self._store: StoreKeeper = StoreKeeper()

    def build(self, data: IndexInput) -> IndexOutput:
        """Build, verify and activate the lexical version of the raw folder,
        then launch the background process that adds its vectors.

        Args:
            data: The raw folder, the chunk size and the processed folder.

        Returns:
            The data of the final message of index and its warnings.

        Raises:
            FileNotFoundError: If the raw folder is missing or has no
                indexable file with text.
            RuntimeError: If the new version fails its verification.
            OSError: If the disk cannot be written.
            MemoryError: If the machine runs out of memory.
            KeyboardInterrupt: Raised again on Ctrl+C.
        """
        try:
            return self._build(data)
        except MemoryError as error:
            raise MemoryError(OUT_OF_MEMORY_MESSAGE) from error

    def embed_version(self, data: EmbedVersionInput) -> EmbedVersionOutput:
        """Embed the chunks of the active version and add the vectors to it,
        reusing the old vectors of unchanged files.

        Args:
            data: The processed folder, the version and the old vectors.

        Returns:
            The version and whether vectors were computed.

        Raises:
            RuntimeError: If the version is not the active one or cannot be
                loaded.
            FileNotFoundError: If the embedding model is not available.
            ValueError: If the vectors do not match the chunks.
            OSError: If the disk cannot be written.
        """
        loaded: LoadVersionOutput = self._store.load_version(
            LoadVersionInput(processed_dir=data.processed_dir))
        version: Optional[VersionData] = loaded.data
        if (loaded.failure is not None or version is None
                or version.version != data.version):
            raise RuntimeError(
                f"index version {data.version} is not the active one "
                f"of {data.processed_dir}")
        if version.vectors is not None:
            return EmbedVersionOutput(version=data.version, embedded=False)
        new_added: Dict[str, Tuple[str, List[Chunk]]] = {
            path: entry for path, entry in version.chunks.items()
            if path not in data.old_vectors
            or data.old_vectors[path][0] != entry[0]}
        embedded: EmbedIndexOutput = Embedder().embed_index(EmbedIndexInput(
            new_index=version.chunks, new_added=new_added,
            old_vectors=data.old_vectors))
        self._store.add_vectors(AddVectorsInput(
            processed_dir=data.processed_dir, version=data.version,
            vectors=embedded.vectors))
        return EmbedVersionOutput(version=data.version, embedded=True)

    def run_background(self, data: BackgroundInput) -> EmbedVersionOutput:
        """Work of the background process: read the old vectors from the
        standard input, add the vectors to the version and remove the pid
        file if it still names this process.

        Args:
            data: The processed folder and the version.

        Returns:
            The version and whether vectors were computed.

        Raises:
            Every error of IndexBuilder.embed_version, and EOFError or
            pickle.UnpicklingError when the old vectors cannot be read.
        """
        try:
            old_vectors: Vectors = pickle.load(sys.stdin.buffer)
            return self.embed_version(EmbedVersionInput(
                processed_dir=data.processed_dir, version=data.version,
                old_vectors=old_vectors))
        finally:
            self._remove_own_pid(
                os.path.join(data.processed_dir, BACKGROUND_PID_FILE))

    def _build(self, data: IndexInput) -> IndexOutput:
        """Run the lexical flow and launch the background process.

        Args:
            data: The raw folder, the chunk size and the processed folder.

        Returns:
            The data of the final message of index and its warnings.
        """
        settings: IndexSettings = IndexSettings(
            max_chunk_size=data.max_chunk_size,
            embedding_model=EMBEDDING_MODEL)
        loaded: LoadVersionOutput = self._store.load_version(
            LoadVersionInput(processed_dir=data.processed_dir))
        previous: Optional[VersionData] = (
            loaded.data if loaded.failure is None else None)
        same_settings: bool = (
            previous is not None and previous.settings == settings)
        paths: List[str]
        non_permission_dir: List[str]
        paths, non_permission_dir = find_paths(
            FindPathsInput(raw_dir=data.raw_dir))
        chunked: ChunkingOutput = Chunking().chunking(ChunkInput(
            paths=paths,
            old_index=(previous.chunks if previous is not None
                       and same_settings else {}),
            max_chunk_size=data.max_chunk_size))
        chunks: List[Chunk] = [
            chunk for entry in chunked.new_index.values()
            for chunk in entry[1]]
        if not chunks:
            raise FileNotFoundError(
                EMPTY_RAW_MESSAGE.format(raw_dir=data.raw_dir))
        bm25: Bm25DataMinerOutput = Bm25DataMiner().get_stats(
            Bm25DataMinerInput(chunks=chunks))
        self._stop_background(data.processed_dir)
        saved: SaveVersionOutput = self._store.save_version(SaveVersionInput(
            processed_dir=data.processed_dir, chunks=chunked.new_index,
            bm25=bm25, settings=settings))
        old_vectors: Vectors = (
            previous.vectors if previous is not None and same_settings
            and previous.vectors is not None else {})
        self._launch_background(data.processed_dir, saved.version,
                                data.log_dir, old_vectors)
        return IndexOutput(
            version=saved.version, chunks=len(chunks),
            processed_dir=data.processed_dir,
            reprocessed=len(chunked.new_added),
            copied=len(chunked.new_index) - len(chunked.new_added),
            up_to_date=saved.up_to_date,
            non_permission_dir=non_permission_dir, skipped=chunked.logs,
            load_failure=loaded.failure)

    @staticmethod
    def _launch_background(processed_dir: str, version: str, log_dir: str,
                           old_vectors: Vectors) -> None:
        """Start the background process in its own session, pass it the old
        vectors through its standard input and write its pid; its handle is
        kept for the life of this process, since the background process is
        meant to outlive it.

        Args:
            processed_dir: The processed folder.
            version: The version that receives the vectors.
            log_dir: The folder of the run log of the background process.
            old_vectors: The vectors of the previous version.
        """
        process: subprocess.Popen[bytes] = subprocess.Popen(
            [sys.executable, "-m", BACKGROUND_MODULE, BACKGROUND_COMMAND,
             processed_dir, version, log_dir],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True)
        with open(os.path.join(processed_dir, BACKGROUND_PID_FILE), "w",
                  encoding="utf-8") as file:
            file.write(str(process.pid))
        IndexBuilder._launched.append(process)
        pipe: Optional[IO[bytes]] = process.stdin
        if pipe is not None:
            with pipe:
                pickle.dump(old_vectors, pipe)

    @staticmethod
    def _stop_background(processed_dir: str) -> None:
        """Stop the background process of this processed folder if it is
        still running, and remove its pid file.

        Args:
            processed_dir: The processed folder.
        """
        pid_path: str = os.path.join(processed_dir, BACKGROUND_PID_FILE)
        try:
            with open(pid_path, "r", encoding="utf-8") as file:
                pid: int = int(file.read().strip())
        except (OSError, ValueError):
            return
        if IndexBuilder._is_background(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        try:
            os.remove(pid_path)
        except OSError:
            pass

    @staticmethod
    def _remove_own_pid(pid_path: str) -> None:
        """Remove the pid file if it still names this process, so the pid of
        a newer background process is never removed.

        Args:
            pid_path: The pid file of the processed folder.
        """
        try:
            with open(pid_path, "r", encoding="utf-8") as file:
                if file.read().strip() != str(os.getpid()):
                    return
            os.remove(pid_path)
        except OSError:
            pass

    @staticmethod
    def _is_background(pid: int) -> bool:
        """Tell if a pid is a running background process of the index, so a
        reused pid of another program is never stopped.

        Args:
            pid: The pid read from the pid file.

        Returns:
            True if that process runs the background command.
        """
        try:
            command: str = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True, text=True, check=False).stdout
        except OSError:
            return False
        return f"-m {BACKGROUND_MODULE} {BACKGROUND_COMMAND} " in command
