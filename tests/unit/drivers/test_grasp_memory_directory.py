from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from jetank.domain.grasp import GraspAttempt, GraspOutcome
from jetank.drivers.grasp_memory_directory import GraspMemoryDirectory
from jetank.errors import StorageError
from jetank.interfaces import GraspMemory

if TYPE_CHECKING:
    from pathlib import Path


def attempt(animal: str, second: int, outcome: GraspOutcome = GraspOutcome.HELD) -> GraspAttempt:
    moment = datetime(2026, 12, 6, 16, 0, second, tzinfo=timezone.utc)
    return GraspAttempt(
        record_id=f"20261206-1600{second:02d}-000000",
        recorded_at=moment,
        animal=animal,
        outcome=outcome,
    )


def test_is_a_grasp_memory(tmp_path: Path) -> None:
    assert isinstance(GraspMemoryDirectory(tmp_path), GraspMemory)


def test_attempts_go_to_a_folder_per_animal(tmp_path: Path) -> None:
    memory = GraspMemoryDirectory(tmp_path / "memory")
    saved = memory.save(attempt("cow", 1), b"jpeg")
    memory.save(attempt("cow", 2, GraspOutcome.MISSED), None)
    memory.save(attempt("giraffe", 3), None)
    assert saved.image_file == f"{saved.record_id}.jpg"
    assert (tmp_path / "memory" / "cow" / saved.image_file).read_bytes() == b"jpeg"
    assert memory.animals() == ["cow", "giraffe"]
    assert [a.outcome for a in memory.load("cow")] == [GraspOutcome.HELD, GraspOutcome.MISSED]
    assert memory.load("Cow ") == memory.load("cow")


def test_the_image_after_lifting_is_saved_next_to_the_first(tmp_path: Path) -> None:
    memory = GraspMemoryDirectory(tmp_path)
    saved = memory.save(attempt("cow", 1), b"before", b"after")
    assert saved.lifted_image_file == f"{saved.record_id}-lifted.jpg"
    assert (tmp_path / "cow" / saved.lifted_image_file).read_bytes() == b"after"
    assert memory.load("cow") == [saved]
    with pytest.raises(StorageError, match="already exists"):
        memory.save(attempt("cow", 1), b"before", b"after")


def test_an_image_that_cannot_be_written_raises_a_storage_error(tmp_path: Path) -> None:
    (tmp_path / "cow").write_text("a file, not a folder", encoding="utf-8")
    with pytest.raises(StorageError):
        GraspMemoryDirectory(tmp_path).save(attempt("cow", 1), None, b"after")


def test_records_from_before_the_extra_fields_still_load(tmp_path: Path) -> None:
    (tmp_path / "cow").mkdir()
    (tmp_path / "cow" / "20261206-160001-000000.json").write_text(
        '{"record_id": "20261206-160001-000000", "recorded_at": "2026-12-06T16:00:01+01:00",'
        ' "animal": "cow", "outcome": "held_thin"}',
        encoding="utf-8",
    )
    (old,) = GraspMemoryDirectory(tmp_path).load("cow")
    assert (old.try_number, old.floor, old.grasp_pose, old.lifted_image_file) == (
        1,
        None,
        None,
        None,
    )


def test_an_empty_memory_knows_no_animals(tmp_path: Path) -> None:
    memory = GraspMemoryDirectory(tmp_path / "nothing yet")
    assert memory.animals() == []
    assert memory.load("cow") == []


def test_names_that_are_not_animal_names_find_nothing(tmp_path: Path) -> None:
    memory = GraspMemoryDirectory(tmp_path)
    memory.save(attempt("cow", 1), None)
    assert memory.load("../cow") == []


def test_the_trash_folder_is_not_an_animal(tmp_path: Path) -> None:
    (tmp_path / "trash").mkdir()
    (tmp_path / "notes.txt").write_text("not a folder", encoding="utf-8")
    GraspMemoryDirectory(tmp_path).save(attempt("lion", 1), None)
    assert GraspMemoryDirectory(tmp_path).animals() == ["lion"]


def test_an_attempt_is_never_overwritten(tmp_path: Path) -> None:
    memory = GraspMemoryDirectory(tmp_path)
    memory.save(attempt("cow", 1), None)
    with pytest.raises(StorageError, match="already exists"):
        memory.save(attempt("cow", 1), None)


def test_an_unlistable_root_raises_a_storage_error(tmp_path: Path) -> None:
    root = tmp_path / "file"
    root.write_text("", encoding="utf-8")
    with pytest.raises(StorageError, match="could not list"):
        GraspMemoryDirectory(root).animals()
