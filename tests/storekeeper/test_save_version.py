"""Tests of StoreKeeper.save_version: outcomes, generations and failures."""
import os
from pathlib import Path
from typing import Dict, Set

import pytest

from storekeeper_kit import (
    ARG_UTILS_PATH,
    EMPTY_INIT_PATH,
    README_PATH,
    REQUIREMENTS_PATH,
    active,
    base_corpus,
    build_chunks,
    drop_one_bm25_length,
    folders,
    load,
    raise_on_dump,
    raise_on_rename_of_writing,
    raise_on_replace_to,
    save,
    settings,
    snapshot,
)

# Project imports: added by the work agent.
from src.shared.models import SaveVersionOutput
from src.store.storekeeper import StoreKeeper


def changed_corpus(step: int) -> Dict[str, str]:
    """Return the base corpus after the README was edited step times."""
    corpus: Dict[str, str] = base_corpus()
    corpus[README_PATH] = corpus[README_PATH] + f"\nRelease note {step}.\n"
    return corpus


def test_first_save_creates_missing_processed_folder(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.save_version (processed folder created)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert processed_dir.is_dir()


def test_first_save_returns_v1_not_up_to_date(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): no version gives v1_<max_chunk_size>."""
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert isinstance(output, SaveVersionOutput)
    assert (output.version, output.up_to_date) == ("v1_120", False)


def test_first_save_writes_the_three_json_files(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): chunks.json, bm25.json and settings.json."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    version_dir: Path = processed_dir / "v1_120"
    names: Set[str] = {entry.name for entry in version_dir.iterdir()}
    assert names == {"chunks.json", "bm25.json", "settings.json"}


def test_first_save_points_active_to_new_version(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): ACTIVE names the new version."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert active(store, processed_dir) == "v1_120"


def test_first_save_leaves_no_writing_folder_or_pointer_temp(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1: v_writing is renamed, ACTIVE.tmp is replaced."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert sorted(entry.name for entry in processed_dir.iterdir()) == [
        "ACTIVE", "v1_120"]


def test_same_corpus_and_settings_already_active_is_up_to_date(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (a): up_to_date True when it already was active."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        StoreKeeper(), processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert (output.version, output.up_to_date) == ("v1_120", True)


def test_same_corpus_and_settings_already_active_writes_nothing(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (a): no file is written."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    before: Dict[str, tuple] = snapshot(processed_dir)
    save(StoreKeeper(), processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert snapshot(processed_dir) == before


def test_existing_version_not_active_is_only_reactivated(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (a): only ACTIVE changes, up_to_date False."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    before: Dict[str, tuple] = snapshot(processed_dir / "v1_120")
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert (output.version, output.up_to_date) == ("v1_120", False)
    assert active(store, processed_dir) == "v1_120"
    assert folders(processed_dir) == ["v1_120", "v1_80"]
    assert snapshot(processed_dir / "v1_120") == before


def test_same_corpus_new_max_chunk_size_keeps_generation_and_others(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (b): v<generation>_<new size>, others kept."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    assert (output.version, output.up_to_date) == ("v1_80", False)
    assert folders(processed_dir) == ["v1_120", "v1_80"]
    assert active(store, processed_dir) == "v1_80"


def test_same_corpus_and_size_without_model_creates_next_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.save_version (name taken with other settings).

    Spec point 4.1 case 15: the embedding model was not available, so
    the settings carry embedding_model None for the same max_chunk_size.
    """
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120, None))
    assert output.version == "v2_120"
    assert folders(processed_dir) == ["v2_120"]


def test_settings_compared_by_content_not_by_folder_name(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (a): the saved IndexSettings, model included."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120, None))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert output.version == "v2_120"
    assert load(StoreKeeper(), processed_dir).data.settings == settings(120)


def test_changed_hash_creates_next_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): a hash changed."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(changed_corpus(1), 120),
        settings(120))
    assert (output.version, output.up_to_date) == ("v2_120", False)


def test_added_file_creates_next_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): a file added."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    corpus: Dict[str, str] = base_corpus()
    corpus["data/raw/vllm-0.10.1/docs/usage/faq.md"] = (
        "# Frequently Asked Questions\n\nQ: How can I serve multiple "
        "models on a single port using the OpenAI API?\n")
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(corpus, 120), settings(120))
    assert output.version == "v2_120"


def test_removed_file_creates_next_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): a file removed."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    corpus: Dict[str, str] = base_corpus()
    del corpus[REQUIREMENTS_PATH]
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(corpus, 120), settings(120))
    assert output.version == "v2_120"


def test_removed_empty_file_creates_next_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): removing a file with no chunks also counts."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    corpus: Dict[str, str] = base_corpus()
    del corpus[EMPTY_INIT_PATH]
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(corpus, 120), settings(120))
    assert output.version == "v2_120"


def test_corpus_change_deletes_every_version_of_older_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): every older generation version deleted."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    save(store, processed_dir, build_chunks(changed_corpus(1), 120),
         settings(120))
    assert folders(processed_dir) == ["v2_120"]


def test_corpus_change_with_new_size_names_new_size(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): corpus and size change together."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(changed_corpus(1), 2000),
        settings(2000))
    assert output.version == "v2_2000"
    assert folders(processed_dir) == ["v2_2000"]


def test_returning_to_older_corpus_creates_new_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (c): a git checkout back gives v3, not v1."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(changed_corpus(1), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert output.version == "v3_120"
    assert folders(processed_dir) == ["v3_120"]


def test_generation_above_nine_is_read_as_a_number(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.save_version (generation from folder names)."""
    step: int
    for step in range(10):
        save(StoreKeeper(), processed_dir,
             build_chunks(changed_corpus(step), 120), settings(120))
    assert active(store, processed_dir) == "v10_120"
    output: "SaveVersionOutput" = save(
        StoreKeeper(), processed_dir,
        build_chunks(changed_corpus(10), 120), settings(120))
    assert output.version == "v11_120"


def test_new_settings_in_later_generation_keep_its_number(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (b): same corpus in generation 2 gives v2_<size>."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(changed_corpus(1), 120),
         settings(120))
    output: "SaveVersionOutput" = save(
        StoreKeeper(), processed_dir, build_chunks(changed_corpus(1), 80),
        settings(80))
    assert output.version == "v2_80"
    assert folders(processed_dir) == ["v2_120", "v2_80"]


def test_version_at_max_chunk_size_limit(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """prohibitions 2: max_chunk_size 2000 with a 2000-character chunk."""
    corpus: Dict[str, str] = {ARG_UTILS_PATH: ("x = 1\n" * 400)[:2000]}
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(corpus, 2000), settings(2000))
    assert output.version == "v1_2000"
    assert load(StoreKeeper(), processed_dir).data.chunks == build_chunks(
        corpus, 2000)


def test_version_at_minimum_max_chunk_size(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: Chunk max_chunk_size from 1, one character per chunk."""
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 1), settings(1))
    assert output.version == "v1_1"
    assert load(StoreKeeper(), processed_dir).data.chunks == build_chunks(
        base_corpus(), 1)


def test_removes_leftover_writing_folder(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 5: v_writing of a dead run is removed."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    (processed_dir / "v_writing").mkdir()
    (processed_dir / "v_writing" / "chunks.json").write_text('{"data/r')
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert not (processed_dir / "v_writing").exists()


def test_removes_leftover_pointer_temp_file(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 5: ACTIVE.tmp of a dead run is removed."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    (processed_dir / "ACTIVE.tmp").write_text("v1_8")
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    assert not (processed_dir / "ACTIVE.tmp").exists()


def test_removes_leftover_vectors_temp_file_of_every_version(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 5: vectors.npy.tmp inside each version is removed."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    (processed_dir / "v1_120" / "vectors.npy.tmp").write_bytes(b"\x93NUM")
    (processed_dir / "v1_80" / "vectors.npy.tmp").write_bytes(b"\x93NUM")
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    assert not (processed_dir / "v1_120" / "vectors.npy.tmp").exists()
    assert not (processed_dir / "v1_80" / "vectors.npy.tmp").exists()


def test_cleanup_keeps_final_versions_and_pointer_untouched(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 5: only leftovers go, final folders stay intact."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    save(store, processed_dir, build_chunks(base_corpus(), 80), settings(80))
    before: Dict[str, tuple] = snapshot(processed_dir)
    (processed_dir / "v_writing").mkdir()
    (processed_dir / "ACTIVE.tmp").write_text("v1_120")
    (processed_dir / "v1_120" / "vectors.npy.tmp").write_bytes(b"\x93NUM")
    save(StoreKeeper(), processed_dir, build_chunks(base_corpus(), 80),
         settings(80))
    assert snapshot(processed_dir) == before


def test_failed_verification_raises_runtime_error(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: RuntimeError "index verification failed"."""
    drop_one_bm25_length(monkeypatch)
    with pytest.raises(RuntimeError, match="index verification failed"):
        save(store, processed_dir, build_chunks(base_corpus(), 120),
             settings(120))


def test_failed_first_verification_leaves_no_version_and_no_pointer(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: v_writing removed, ACTIVE never created."""
    drop_one_bm25_length(monkeypatch)
    with pytest.raises(RuntimeError):
        save(store, processed_dir, build_chunks(base_corpus(), 120),
             settings(120))
    monkeypatch.undo()
    assert not (processed_dir / "ACTIVE").exists()
    assert folders(processed_dir) == []


def test_failed_verification_keeps_store_unchanged(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: previous version active, nothing else left."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    before: Dict[str, tuple] = snapshot(processed_dir)
    drop_one_bm25_length(monkeypatch)
    with pytest.raises(RuntimeError):
        save(store, processed_dir, build_chunks(base_corpus(), 80),
             settings(80))
    monkeypatch.undo()
    assert snapshot(processed_dir) == before
    assert folders(processed_dir) == ["v1_120"]


def test_failed_verification_of_new_corpus_keeps_older_generation(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """spec point 4.1 case 7: the previous generation is not deleted."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    drop_one_bm25_length(monkeypatch)
    with pytest.raises(RuntimeError):
        save(store, processed_dir, build_chunks(changed_corpus(1), 120),
             settings(120))
    monkeypatch.undo()
    assert folders(processed_dir) == ["v1_120"]
    assert load(StoreKeeper(), processed_dir).data.version == "v1_120"


def test_keyboard_interrupt_while_writing_is_raised_again(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: the KeyboardInterrupt reaches the caller."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    raise_on_dump(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        save(store, processed_dir, build_chunks(changed_corpus(1), 120),
             settings(120))


def test_keyboard_interrupt_while_writing_keeps_store_unchanged(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: v_writing removed, ACTIVE unchanged."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    before: Dict[str, tuple] = snapshot(processed_dir)
    raise_on_dump(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        save(store, processed_dir, build_chunks(changed_corpus(1), 120),
             settings(120))
    monkeypatch.undo()
    assert snapshot(processed_dir) == before
    assert folders(processed_dir) == ["v1_120"]


def test_keyboard_interrupt_on_final_rename_leaves_no_new_folder(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """acceptance MUST NOT 1: Ctrl+C just before the final name."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    raise_on_rename_of_writing(monkeypatch, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        save(store, processed_dir, build_chunks(base_corpus(), 80),
             settings(80))
    monkeypatch.undo()
    assert folders(processed_dir) == ["v1_120"]
    assert active(store, processed_dir) == "v1_120"


def test_keyboard_interrupt_on_pointer_move_keeps_old_generation(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """outputs: StoreKeeper.save_version (old generation deleted only
    after ACTIVE names the new version).
    """
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    raise_on_replace_to(monkeypatch, "ACTIVE", KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        save(store, processed_dir, build_chunks(changed_corpus(1), 120),
             settings(120))
    monkeypatch.undo()
    assert active(store, processed_dir) == "v1_120"
    assert "v1_120" in folders(processed_dir)
    assert load(StoreKeeper(), processed_dir).data.version == "v1_120"


def test_write_error_raises_os_error_and_keeps_store_unchanged(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """outputs: StoreKeeper.save_version (OSError when the disk fails)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    before: Dict[str, tuple] = snapshot(processed_dir)
    raise_on_dump(monkeypatch, OSError(28, "No space left on device"))
    with pytest.raises(OSError):
        save(store, processed_dir, build_chunks(base_corpus(), 80),
             settings(80))
    monkeypatch.undo()
    assert snapshot(processed_dir) == before
    assert folders(processed_dir) == ["v1_120"]


def test_pointer_move_error_raises_os_error_and_keeps_pointer(
        store: "StoreKeeper", processed_dir: Path,
        monkeypatch: pytest.MonkeyPatch) -> None:
    """outputs: StoreKeeper.save_version (ACTIVE moved with os.replace)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    raise_on_replace_to(monkeypatch, "ACTIVE",
                        OSError(28, "No space left on device"))
    with pytest.raises(OSError):
        save(store, processed_dir, build_chunks(base_corpus(), 80),
             settings(80))
    monkeypatch.undo()
    assert active(store, processed_dir) == "v1_120"


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_read_only_processed_folder_raises_os_error(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """outputs: StoreKeeper.save_version (disk cannot be written)."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    processed_dir.chmod(0o555)
    try:
        with pytest.raises(OSError):
            save(store, processed_dir, build_chunks(base_corpus(), 80),
                 settings(80))
        assert active(store, processed_dir) == "v1_120"
    finally:
        processed_dir.chmod(0o755)


def test_version_that_failed_to_load_is_rewritten_in_new_generation(
        store: "StoreKeeper", processed_dir: Path) -> None:
    """acceptance MUST 1 (d): a version this object failed to load is not
    reused; the same corpus and settings give a new generation."""
    save(store, processed_dir, build_chunks(base_corpus(), 120),
         settings(120))
    (processed_dir / "v1_120" / "bm25.json").write_text(
        "broken", encoding="utf-8")
    assert load(store, processed_dir).failure is not None
    output: "SaveVersionOutput" = save(
        store, processed_dir, build_chunks(base_corpus(), 120),
        settings(120))
    assert (output.version, output.up_to_date) == ("v2_120", False)
    assert folders(processed_dir) == ["v2_120"]
    assert load(store, processed_dir).failure is None
