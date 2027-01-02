from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from jetank.domain.run_log import RunEvent, RunEventKind
from jetank.drivers.run_directory import RunDirectory
from jetank.errors import RecordNotFoundError, StorageError
from jetank.interfaces import RunStore
from tests.unit.domain.test_run_log import RUN

if TYPE_CHECKING:
    from pathlib import Path


def test_a_run_its_events_and_photos_come_back(tmp_path: Path) -> None:
    store = RunDirectory(tmp_path / "runs", min_free_mb=0)
    assert isinstance(store, RunStore)
    assert store.runs() == []
    store.start(RUN, '{"a": 1}')
    event = RunEvent(t_s=1.5, kind=RunEventKind.STEP, text="driving")
    store.add(RUN.run_id, event)
    assert store.add_photo(RUN.run_id, "0001.50.jpg", b"jpeg")
    assert store.runs() == [RUN]
    assert store.events(RUN.run_id) == [event]
    folder = tmp_path / "runs" / RUN.run_id
    assert (folder / "photos" / "0001.50.jpg").read_bytes() == b"jpeg"
    assert (folder / "settings.json").read_text() == '{"a": 1}'


def test_updating_replaces_the_record(tmp_path: Path) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    store.start(RUN, "{}")
    noted = RUN.model_copy(update={"note": "gripped by the neck"})
    store.update(noted)
    assert store.runs() == [noted]


def test_a_nearly_full_disk_gets_no_more_photos(tmp_path: Path) -> None:
    store = RunDirectory(tmp_path, min_free_mb=1e12)
    store.start(RUN, "{}")
    assert not store.add_photo(RUN.run_id, "0001.50.jpg", b"jpeg")
    assert list((tmp_path / RUN.run_id / "photos").iterdir()) == []


def test_an_unreadable_run_is_skipped(tmp_path: Path) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    store.start(RUN, "{}")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "run.json").write_text("{")
    assert store.runs() == [RUN]


def test_a_run_id_cannot_lead_outside_the_directory(tmp_path: Path) -> None:
    with pytest.raises(RecordNotFoundError):
        RunDirectory(tmp_path, min_free_mb=0).events("../secret")


def test_an_existing_run_is_not_overwritten(tmp_path: Path) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    store.start(RUN, "{}")
    with pytest.raises(StorageError):
        store.start(RUN, "{}")
