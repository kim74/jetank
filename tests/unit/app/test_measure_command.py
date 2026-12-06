from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from jetank.app import measure_command, standing_rig
from jetank.app.cli import main
from jetank.app.measure_command import (
    MeasureOptions,
    format_row,
    format_table,
    parse_distance,
    run_session,
)
from jetank.app.standing_rig import target_label
from jetank.config.settings import JetankSettings
from jetank.domain.measurement import BoxPlacement, MeasurementResult, MemoryUsage
from jetank.drivers.measurement_log import MeasurementLog
from jetank.errors import ConfigurationError

if TYPE_CHECKING:
    from pathlib import Path


def result(distance_cm: float, confirmed_rate: float = 1.0, **extra: object) -> MeasurementResult:
    fields: dict[str, object] = {
        "recorded_at": datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc),
        "distance_cm": distance_cm,
        "label": "toy_animal",
        "duration_s": 10.0,
        "frames": 150,
        "faults": 0,
        "fps": 14.9,
        "latency_ms_median": 31.0,
        "latency_ms_p95": 38.4,
        "latency_ms_max": 52.0,
        "seen_rate": 1.0,
        "confirmed_rate": confirmed_rate,
        "confidence_median": 0.87,
        "box": BoxPlacement(center_x=0.51, bottom_y=0.82, height=0.21),
    }
    fields.update(extra)
    return MeasurementResult.model_validate(fields)


# --- typed distances ---


@pytest.mark.parametrize(
    ("text", "expected"), [("75", 75.0), ("75cm", 75.0), ("75 CM", 75.0), ("12,5", 12.5)]
)
def test_parse_distance(text: str, expected: float) -> None:
    assert parse_distance(text) == expected


@pytest.mark.parametrize("text", ["far", "-5", "20000"])
def test_parse_distance_rejects_nonsense(text: str) -> None:
    with pytest.raises(ValueError, match=text):
        parse_distance(text)


# --- the session ---


def test_session_measures_each_distance_until_an_empty_line() -> None:
    answers = iter(["50", "oops", "100 cm", ""])
    measured: list[float] = []
    shown: list[str] = []

    def measure(distance_cm: float) -> MeasurementResult:
        measured.append(distance_cm)
        return result(distance_cm)

    results = run_session(lambda _: next(answers), measure, shown.append, 0.9)
    assert measured == [50.0, 100.0]
    assert [r.distance_cm for r in results] == [50.0, 100.0]
    assert any("'oops' is not a distance" in line for line in shown)
    assert shown[0].startswith("distance")


@pytest.mark.parametrize("last", ["q", "QUIT", "exit"])
def test_session_ends_on_quit_words(last: str) -> None:
    answers = iter([last, "50"])
    results = run_session(lambda _: next(answers), result, lambda _: None, 0.9)
    assert results == []


def test_session_ends_on_end_of_input() -> None:
    def ask(_: str) -> str:
        raise EOFError

    assert run_session(ask, result, lambda _: None, 0.9) == []


# --- table ---


def test_row_shows_numbers_and_verdict() -> None:
    row = format_row(result(50), 0.9)
    for part in ("50 cm", "150", "14.9", "31/38/52", "100%", "0.87", "0.51", "0.82", "reliable"):
        assert part in row


def test_row_without_detections_or_frames() -> None:
    empty = result(
        300,
        0.0,
        frames=0,
        faults=0,
        fps=0.0,
        latency_ms_median=None,
        latency_ms_p95=None,
        latency_ms_max=None,
        seen_rate=0.0,
        confidence_median=None,
        box=None,
    )
    row = format_row(empty, 0.9)
    assert "-/-/-" in row
    assert "reliable" not in row


def test_row_reports_faults() -> None:
    assert "3 faults" in format_row(result(50, faults=3), 0.9)


def test_table_is_sorted_and_names_the_farthest_reliable_distance() -> None:
    lines = format_table([result(150, 0.5), result(50), result(100, 0.95)], 0.9)
    assert [line.split()[0] for line in lines[1:4]] == ["50", "100", "150"]
    assert lines[-1].startswith("farthest reliable distance: 100 cm")


def test_table_reports_the_worst_memory_use() -> None:
    runs = [
        result(50, memory=MemoryUsage(process_peak_mb=900, system_available_mb=3000)),
        result(100, memory=MemoryUsage(process_peak_mb=1100, system_available_mb=2500)),
        result(150, memory=MemoryUsage(process_peak_mb=1000)),
        result(200),
    ]
    assert "memory: process peak 1100 MiB, system RAM available at least 2500 MiB" in format_table(
        runs, 0.9
    )


def test_table_memory_without_available_ram() -> None:
    runs = [result(50, memory=MemoryUsage(process_peak_mb=900))]
    assert "memory: process peak 900 MiB" in format_table(runs, 0.9)


def test_table_without_memory_has_no_memory_line() -> None:
    assert not any(line.startswith("memory") for line in format_table([result(50)], 0.9))


def test_table_without_a_reliable_distance() -> None:
    assert format_table([result(50, 0.1)], 0.9)[-1].startswith("no distance was reliable")


# --- options and defaults ---


def test_default_label_skips_the_floor() -> None:
    settings = JetankSettings.model_validate(
        {
            "detector": {
                "class_names": ["floor", "toy_animal"],
                "floor_label": "floor",
                "responses": {},
            }
        }
    )
    assert target_label(settings) == "toy_animal"
    assert target_label(settings, "sock") == "sock"


def test_default_label_needs_the_toy_model() -> None:  # COCO would give "person"
    with pytest.raises(ConfigurationError, match="--label"):
        target_label(JetankSettings())


def test_options_reject_bad_values(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        MeasureOptions(duration_s=0, directory=tmp_path)
    with pytest.raises(ValidationError):
        MeasureOptions(duration_s=5, directory=tmp_path, min_rate=0)


# --- the command, end to end with the fake camera, model and servos ---


def test_report_prints_the_saved_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    MeasurementLog(tmp_path).append(result(50))
    assert main(["measure", "--report", "--directory", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "1 runs in" in out
    assert "farthest reliable distance: 50 cm" in out


def test_report_without_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["measure", "--report", "--directory", str(tmp_path)]) == 0
    assert "no measurements" in capsys.readouterr().out


def test_unknown_pose_is_an_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["measure", "--label", "toy_animal", "--directory", str(tmp_path)]
    assert main(args) == 1  # the default config has no taught 'search' pose
    assert "no arm pose 'search'" in capsys.readouterr().err


def test_measure_runs_on_fakes_and_appends_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(measure_command, "WARMUP_S", 0.05)
    answers = iter(["40", ""])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    args = ["measure", "--label", "toy_animal", "--pose", "none", "--duration", "0.2"]
    assert main([*args, "--note", "test", "--directory", str(tmp_path)]) == 0
    (saved,) = MeasurementLog(tmp_path).load_all()
    assert saved.distance_cm == 40
    assert saved.note == "test"
    assert saved.frames > 0
    assert saved.memory is not None
    assert saved.memory.process_peak_mb > 0
    assert saved.seen_rate == 0.0  # the fake model never finds anything
    assert "no distance was reliable" in capsys.readouterr().out


def test_measure_holds_and_parks_the_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from jetank.config import settings as settings_module

    monkeypatch.setattr(measure_command, "WARMUP_S", 0.05)
    monkeypatch.setattr(standing_rig.time, "sleep", lambda _: None)
    parked: list[bool] = []
    monkeypatch.setattr(standing_rig.ArmController, "park", lambda self, sleep: parked.append(True))
    config = tmp_path / "jetank.yaml"
    config.write_text(
        "servos: {backend: fake}\n"
        "arm:\n"
        "  joints:\n"
        "    camera_tilt: {servo_id: 5, min_position: 244, max_position: 783,"
        " home_position: 535}\n"
        "  poses:\n"
        "    search: {positions: {camera_tilt: 572}}\n",
        encoding="utf-8",
    )
    assert settings_module.load_settings(config).arm.poses["search"]
    monkeypatch.setattr("builtins.input", lambda _: "")
    args = ["--config", str(config), "measure", "--label", "toy_animal", "--duration", "0.1"]
    assert main([*args, "--directory", str(tmp_path / "out")]) == 0
    assert parked == [True]


def test_bad_options_are_a_clean_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["measure", "--duration", "0"]) == 1
    assert "invalid measure options" in capsys.readouterr().err
