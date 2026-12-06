from __future__ import annotations

from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from jetank.app import turn_rate_command
from jetank.app.cli import main
from jetank.app.standing_rig import TurningRig
from jetank.app.turn_rate_command import (
    describe,
    format_results,
    rate_hint,
    turn_rate_log,
    wait_for_toy,
)
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.turn_rate import CalibrationOutcome, CalibrationPhase, CalibrationStatus
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.domain.turn_rate import TurnDirection, TurnRateResult
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakePerceptionFeed
from jetank.errors import JetankError
from tests.unit.control.turning_helpers import SpinningWorld

if TYPE_CHECKING:
    from pathlib import Path


def result(direction: TurnDirection, period_s: float) -> TurnRateResult:
    return TurnRateResult(
        recorded_at=datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc),
        direction=direction,
        turn_command=0.6,
        max_speed=0.5,
        period_s=period_s,
    )


def test_describe_each_phase() -> None:
    assert describe(CalibrationStatus(phase=CalibrationPhase.SEARCHING)) == "searching"
    assert describe(CalibrationStatus(phase=CalibrationPhase.TIMING)).startswith("toy passed")
    measured = CalibrationStatus(
        phase=CalibrationPhase.DONE, outcome=CalibrationOutcome.MEASURED, period_s=7.25
    )
    assert describe(measured) == "one full turn in 7.25 s"
    timed_out = CalibrationStatus(phase=CalibrationPhase.DONE, outcome=CalibrationOutcome.TIMED_OUT)
    assert describe(timed_out) == "timed_out"
    assert describe(CalibrationStatus(phase=CalibrationPhase.DONE)) == "?"


def test_format_results() -> None:
    assert format_results([]) == ["no turn measured"]
    header, left = format_results([result(TurnDirection.LEFT, 7.2)])
    assert "deg/s" in header
    assert left.split() == ["left", "0.60", "0.00", "0.30", "7.20", "50.0"]


def test_results_round_trip_through_the_log(tmp_path: Path) -> None:
    log = turn_rate_log(tmp_path)
    log.append(result(TurnDirection.RIGHT, 6.0))
    assert log.path.name == "turn_rate.jsonl"
    assert log.load_all() == [result(TurnDirection.RIGHT, 6.0)]


def test_wait_for_toy_returns_once_one_is_in_view() -> None:
    clock = FakeClock(5.0)
    motors = FakeMotorDriver()
    wait_for_toy(SpinningWorld(clock, motors), "toy_animal", clock, clock.advance, 1.0)


def test_wait_for_toy_ignores_other_labels() -> None:
    clock = FakeClock(5.0)
    world = SpinningWorld(clock, FakeMotorDriver())
    with pytest.raises(JetankError, match="no 'cat' in view"):
        wait_for_toy(world, "cat", clock, clock.advance, 0.2)


def test_wait_for_toy_gives_up() -> None:
    clock = FakeClock(5.0)
    feed = FakePerceptionFeed(
        PerceptionSnapshot(taken_s=5.0, frame_s=5.0, analysed_s=5.0, max_age_s=0.5)
    )
    with pytest.raises(JetankError, match="in front of the robot"):
        wait_for_toy(feed, "toy_animal", clock, clock.advance, 0.2)


# --- the command, end to end ---


def toy_model_config(tmp_path: Path, extra: str = "") -> Path:
    config = tmp_path / "jetank.yaml"
    config.write_text(
        "detector: {class_names: [toy_animal, floor], floor_label: floor, responses: {}}\n"
        "drive: {max_speed: 0.5}\n" + extra,
        encoding="utf-8",
    )
    return config


@pytest.fixture
def spinning_robot(monkeypatch: pytest.MonkeyPatch) -> SpinningWorld:
    """The command's rig replaced by a simulated robot turning in front of one toy."""
    clock = FakeClock(100.0)
    motors = FakeMotorDriver()
    world = SpinningWorld(clock, motors, dps_at_full=200.0, toy_bearing_deg=-20.0)

    def open_rig(settings: object, *args: object) -> TurningRig:
        drive = DriveController(motors, clock, DriveConfig(max_speed=0.5))
        return TurningRig(perception=world, drive=drive)

    monkeypatch.setattr(turn_rate_command, "open_turning_rig", open_rig)
    monkeypatch.setattr(turn_rate_command, "SystemClock", lambda: clock)
    monkeypatch.setattr(turn_rate_command.time, "sleep", clock.advance)
    return world


def test_calibrate_measures_left_then_right_and_logs_both(
    tmp_path: Path, spinning_robot: SpinningWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    config = toy_model_config(tmp_path)
    argv = ["--config", str(config), "face", "--calibrate", "--pose", "none", "--speed", "0.8"]
    argv += ["--note", "carpet", "--directory", str(tmp_path / "m")]
    assert main(argv) == 0
    left, right = turn_rate_log(tmp_path / "m").load_all()
    assert [left.direction, right.direction] == [TurnDirection.LEFT, TurnDirection.RIGHT]
    # 0.8 command x 0.5 max speed = 0.4 power; 200 deg/s at full power: 80 deg/s.
    for measured in (left, right):
        assert measured.rate_dps == pytest.approx(80.0, rel=0.01)
        assert (measured.note, measured.turn_command, measured.max_speed) == ("carpet", 0.8, 0.5)
    assert spinning_robot.motors.current.is_stopped
    # Both ways: the cable is nearly unwound again.
    assert abs(spinning_robot.heading_deg) < 360.0
    out = capsys.readouterr().out
    assert "turning left" in out
    assert "turning right" in out
    assert "deg/s" in out


def test_calibrate_ctrl_c_stops_and_exits_2(
    tmp_path: Path, spinning_robot: SpinningWorld, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(turn_rate_command.time, "sleep", interrupted)
    argv = ["--config", str(toy_model_config(tmp_path)), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--directory", str(tmp_path)]) == 2
    assert spinning_robot.motors.current.is_stopped
    assert turn_rate_log(tmp_path).load_all() == []


class FailsAfterFirstLook:
    """Shows a toy once (so the robot starts), then the camera stalls."""

    def __init__(self, clock: FakeClock, motors: FakeMotorDriver) -> None:
        self.clock = clock
        self.first = SpinningWorld(clock, motors).snapshot()
        self.looks = 0

    def snapshot(self) -> PerceptionSnapshot:
        self.looks += 1
        if self.looks == 1:
            return self.first
        return PerceptionSnapshot(
            taken_s=self.clock.monotonic(),
            max_age_s=0.5,
            fault=PerceptionFault.CAMERA_STALLED,
            fault_detail="no frame",
        )


def test_calibrate_stops_after_a_perception_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clock = FakeClock(100.0)
    motors = FakeMotorDriver()

    def open_rig(settings: object, *args: object) -> TurningRig:
        drive = DriveController(motors, clock, DriveConfig(max_speed=0.5))
        return TurningRig(perception=FailsAfterFirstLook(clock, motors), drive=drive)

    monkeypatch.setattr(turn_rate_command, "open_turning_rig", open_rig)
    monkeypatch.setattr(turn_rate_command, "SystemClock", lambda: clock)
    monkeypatch.setattr(turn_rate_command.time, "sleep", clock.advance)
    argv = ["--config", str(toy_model_config(tmp_path)), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--directory", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "perception_failed" in out
    assert "turning right" not in out  # does not try the other way
    assert motors.current.is_stopped


def test_calibrate_on_fakes_without_a_toy_refuses_to_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(turn_rate_command, "TOY_TIMEOUT_S", 0.2)
    argv = ["--config", str(toy_model_config(tmp_path)), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--directory", str(tmp_path)]) == 1
    assert "no 'toy_animal' in view" in capsys.readouterr().err
    assert turn_rate_log(tmp_path).load_all() == []


def test_calibrate_rejects_an_impossible_speed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["face", "--calibrate", "--speed", "1.5", "--label", "toy_animal"]) == 1
    assert "invalid --speed/--forward" in capsys.readouterr().err


def test_calibrate_on_an_arc_records_the_forward_command(
    tmp_path: Path, spinning_robot: SpinningWorld
) -> None:
    argv = ["--config", str(toy_model_config(tmp_path)), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--forward", "0.6", "--directory", str(tmp_path)]) == 0
    assert [r.forward for r in turn_rate_log(tmp_path).load_all()] == [0.6, 0.6]
    assert spinning_robot.motors.current.is_stopped


def test_an_impossible_forward_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["face", "--forward", "-0.2", "--label", "toy_animal"]) == 1
    assert "invalid --speed/--forward" in capsys.readouterr().err


def test_results_record_the_limit_the_turn_ran_under(
    tmp_path: Path, spinning_robot: SpinningWorld
) -> None:
    config = toy_model_config(tmp_path).parent / "turn.yaml"
    config.write_text(
        toy_model_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace("drive: {max_speed: 0.5}", "drive: {max_speed: 0.5, max_turn_speed: 0.7}"),
        encoding="utf-8",
    )
    argv = ["--config", str(config), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--directory", str(tmp_path / "spot")]) == 0
    assert {r.max_speed for r in turn_rate_log(tmp_path / "spot").load_all()} == {0.7}
    assert main([*argv, "--forward", "0.3", "--directory", str(tmp_path / "arc")]) == 0
    assert {r.max_speed for r in turn_rate_log(tmp_path / "arc").load_all()} == {0.5}


def test_rate_hint_gives_the_mean_of_both_directions() -> None:
    results = [result(TurnDirection.LEFT, 14.4), result(TurnDirection.RIGHT, 14.4)]
    assert rate_hint(results, 25.0) == (
        "facing.turn_rate_dps for this floor and command: 25.0 (configured: 25)"
    )


def test_calibrate_ends_with_the_rate_to_configure(
    tmp_path: Path, spinning_robot: SpinningWorld, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["--config", str(toy_model_config(tmp_path)), "face", "--calibrate", "--pose", "none"]
    assert main([*argv, "--speed", "0.8", "--directory", str(tmp_path)]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    # 0.8 x 0.5 limit at 200 deg/s at full power: 80 deg/s.
    assert last.startswith("facing.turn_rate_dps for this floor and command: ")
    assert float(last.split(": ")[1].split()[0]) == pytest.approx(80.0, rel=0.01)
