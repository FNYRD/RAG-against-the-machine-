"""Tests of StoreKeeper.active_version: the name read from ACTIVE."""
import os
from pathlib import Path

import pytest

from storekeeper_kit import active, base_corpus, build_chunks, save, settings

# Project imports: added by the work agent.
from src.shared.models import ActiveVersionInput, ActiveVersionOutput
from src.store.storekeeper import StoreKeeper


def test_missing_processed_folder_gives_none(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: version None when the folder does not exist."""
    output: "ActiveVersionOutput" = store.active_version(
        ActiveVersionInput(processed_dir=str(processed_dir)))
    assert isinstance(output, ActiveVersionOutput)
    assert output.version is None


def test_folder_without_pointer_gives_none(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 3: version None when ACTIVE does not exist."""
    processed_dir.mkdir(parents=True)
    assert active(store, processed_dir) is None


def test_gives_name_written_by_save_version(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.active_version (name written in ACTIVE)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert active(StoreKeeper(), processed_dir) == "v1_120"


def test_follows_activation_made_by_another_process(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.active_version reads ACTIVE on every call."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert active(store, processed_dir) == "v1_120"
    save(StoreKeeper(), processed_dir, build_chunks(base_corpus(), 80),
         settings(80))
    assert active(store, processed_dir) == "v1_80"


def test_gives_name_even_when_version_is_damaged(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.active_version reads only the pointer file."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    (processed_dir / "v1_120" / "chunks.json").write_text("{", "utf-8")
    assert active(StoreKeeper(), processed_dir) == "v1_120"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_unreadable_pointer_raises_os_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.active_version (OSError on unreadable ACTIVE)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    (processed_dir / "ACTIVE").chmod(0o000)
    try:
        with pytest.raises(OSError):
            active(store, processed_dir)
    finally:
        (processed_dir / "ACTIVE").chmod(0o644)
