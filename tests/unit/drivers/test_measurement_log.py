from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from jetank.domain.measurement import MeasurementResult
from jetank.drivers.measurement_log import MeasurementLog
from jetank.errors import StorageError

if TYPE_CHECKING:
    from pathlib import Path


def result(distance_cm: float) -> MeasurementResult:
    return MeasurementResult(
        recorded_at=datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc),
        distance_cm=distance_cm,
        label="toy_animal",
        duration_s=10.0,
        frames=100,
        faults=0,
        fps=15.0,
        seen_rate=1.0,
        confirmed_rate=0.98,
    )


def test_appended_results_come_back_in_order(tmp_path: Path) -> None:
    log = MeasurementLog(tmp_path / "new" / "dir")
    log.append(result(50))
    log.append(result(100))
    assert MeasurementLog(tmp_path / "new" / "dir").load_all() == [result(50), result(100)]


def test_no_file_means_no_results(tmp_path: Path) -> None:
    assert MeasurementLog(tmp_path).load_all() == []


def test_broken_lines_are_skipped(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    log = MeasurementLog(tmp_path)
    log.append(result(50))
    with log.path.open("a", encoding="utf-8") as file:
        file.write("not json\n\n")
    log.append(result(75))
    assert [r.distance_cm for r in log.load_all()] == [50, 75]
    assert "not a measurement result" in caplog.text


def test_unwritable_directory_raises_storage_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(StorageError, match="could not write"):
        MeasurementLog(blocker).append(result(50))


def test_unreadable_file_raises_storage_error(tmp_path: Path) -> None:
    log = MeasurementLog(tmp_path)
    log.path.mkdir()  # a directory where the file should be
    with pytest.raises(StorageError, match="could not read"):
        log.load_all()
