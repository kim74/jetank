from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from jetank.app import face_command, standing_rig
from jetank.app.cli import main
from jetank.app.face_command import describe, run_facing
from jetank.app.standing_rig import wait_until_ready
from jetank.config.facing import FacingConfig
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.facing import FaceTarget, FacingPhase, FacingStatus
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.facing import FacingOutcome
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakePerceptionFeed
from jetank.errors import JetankError

if TYPE_CHECKING:
    from pathlib import Path


def toy(center_x: float) -> Track:
    return Track(
        track_id=1,
        label="toy_animal",
        box=BoundingBox(x1=center_x - 0.02, y1=0.5, x2=center_x + 0.02, y2=0.6),
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
    )


class World:
    """Perception that sees the toy move toward the centre while the robot turns."""

    def __init__(self, clock: FakeClock, motors: FakeMotorDriver, x: float) -> None:
        self.clock = clock
        self.motors = motors
        self.x = x

    def snapshot(self) -> PerceptionSnapshot:
        now = self.clock.monotonic()
        self.x += 0.02 * self.motors.current.right  # turning left moves the toy right
        return PerceptionSnapshot(
            taken_s=now, frame_s=now, analysed_s=now, tracks=(toy(self.x),), max_age_s=0.5
        )


def test_run_facing_turns_until_centred_and_shows_each_phase() -> None:
    clock = FakeClock(10.0)
    motors = FakeMotorDriver()
    drive = DriveController(motors, clock, DriveConfig(max_speed=1.0))
    facing = FaceTarget(drive, World(clock, motors, 0.2), clock, FacingConfig(), "toy_animal")
    shown: list[str] = []
    outcome = run_facing(facing, drive, clock.advance, 0.05, shown.append)
    assert outcome is FacingOutcome.CENTRED
    assert shown[0].startswith("turn left (toy at +0.30), pulse 1")
    assert shown[-1].startswith("centred")
    assert motors.current.is_stopped


def test_run_facing_stops_the_robot_on_ctrl_c() -> None:
    clock = FakeClock(10.0)
    motors = FakeMotorDriver()
    drive = DriveController(motors, clock, DriveConfig(max_speed=1.0))
    facing = FaceTarget(drive, World(clock, motors, 0.2), clock, FacingConfig(), "toy_animal")
    calls = 0

    def sleep(seconds: float) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        clock.advance(seconds)

    with pytest.raises(KeyboardInterrupt):
        run_facing(facing, drive, sleep, 0.05, lambda _: None)
    assert motors.current.is_stopped
    assert facing.status.outcome is FacingOutcome.CANCELLED


def test_describe_each_phase() -> None:
    assert describe(FacingStatus(phase=FacingPhase.LOOKING)) == "look"
    turning = FacingStatus(phase=FacingPhase.TURNING, offset=-0.2, pulses=2)
    assert describe(turning) == "turn right (toy at -0.20), pulse 2"
    done = FacingStatus(phase=FacingPhase.DONE, outcome=FacingOutcome.LOST, pulses=3)
    assert describe(done) == "lost after 3 pulses"
    assert describe(FacingStatus(phase=FacingPhase.DONE)) == "? after 0 pulses"


def test_wait_until_ready_returns_once_usable() -> None:
    clock = FakeClock(5.0)
    feed = FakePerceptionFeed(
        PerceptionSnapshot(taken_s=5.0, frame_s=5.0, analysed_s=5.0, max_age_s=0.5)
    )
    wait_until_ready(feed, clock, clock.advance, 1.0)
    assert feed.reads == 1


def test_wait_until_ready_names_the_fault() -> None:
    clock = FakeClock(5.0)
    feed = FakePerceptionFeed(
        PerceptionSnapshot(
            taken_s=5.0,
            max_age_s=0.5,
            fault=PerceptionFault.ANALYZER_FAILED,
            fault_detail="boom",
        )
    )
    with pytest.raises(JetankError, match="analyzer_failed"):
        wait_until_ready(feed, clock, clock.advance, 0.2)


def test_wait_until_ready_without_any_result() -> None:
    clock = FakeClock(5.0)
    with pytest.raises(JetankError, match="no fresh result"):
        wait_until_ready(FakePerceptionFeed(), clock, clock.advance, 0.2)


# --- the command, end to end with the fake camera, model, motors and servos ---


def fast_config(tmp_path: Path, extra: str = "") -> Path:
    config = tmp_path / "jetank.yaml"
    config.write_text(
        "detector: {class_names: [toy_animal, floor], floor_label: floor, responses: {}}\n"
        "facing: {lost_timeout_s: 0.2, time_limit_s: 2}\n" + extra,
        encoding="utf-8",
    )
    return config


def test_face_on_fakes_finds_no_toy_and_exits_2(tmp_path: Path) -> None:
    config = fast_config(tmp_path)
    assert main(["--config", str(config), "face", "--pose", "none"]) == 2


def test_face_repeats_until_quit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    attempts: list[FacingOutcome] = []
    original = face_command.run_facing

    def counting(*args: object, **kwargs: object) -> FacingOutcome:
        outcome = original(*args, **kwargs)  # type: ignore[arg-type]
        attempts.append(outcome)
        return outcome

    monkeypatch.setattr(face_command, "run_facing", counting)
    config = fast_config(tmp_path)
    assert main(["--config", str(config), "face", "--pose", "none", "--repeat"]) == 2
    assert attempts == [FacingOutcome.LOST, FacingOutcome.LOST]


def test_face_holds_and_parks_the_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(standing_rig.time, "sleep", lambda _: None)
    parked: list[bool] = []
    monkeypatch.setattr(standing_rig.ArmController, "park", lambda self, sleep: parked.append(True))
    config = fast_config(
        tmp_path,
        "servos: {backend: fake}\n"
        "arm:\n"
        "  joints:\n"
        "    camera_tilt: {servo_id: 5, min_position: 244, max_position: 783,"
        " home_position: 535}\n"
        "  poses:\n"
        "    search: {positions: {camera_tilt: 572}}\n",
    )
    assert main(["--config", str(config), "face"]) == 2
    assert parked == [True]


def test_face_ctrl_c_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: object, **kwargs: object) -> FacingOutcome:
        raise KeyboardInterrupt

    monkeypatch.setattr(face_command, "run_facing", interrupted)
    assert main(["--config", str(fast_config(tmp_path)), "face", "--pose", "none"]) == 2


def test_face_without_the_toy_model_needs_a_label(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["face", "--pose", "none"]) == 1
    assert "--label" in capsys.readouterr().err
