from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from jetank.app import approach_command
from jetank.app.approach_command import describe, face_and_approach
from jetank.app.cli import main
from jetank.app.standing_rig import TurningRig
from jetank.config.settings import DriveConfig, JetankSettings
from jetank.control.approach import ApproachPhase, ApproachStatus
from jetank.control.drive import DriveController
from jetank.domain.approach import ApproachOutcome
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.approach_helpers import STRAIGHT_X, DrivingWorld

if TYPE_CHECKING:
    from pathlib import Path


def test_describe_each_phase() -> None:
    assert describe(ApproachStatus(phase=ApproachPhase.WAITING)) == "waiting"
    driving = ApproachStatus(phase=ApproachPhase.DRIVING, top=0.52, offset=0.031)
    assert describe(driving) == "driving (toy top 0.52, at +0.03)"
    done = ApproachStatus(
        phase=ApproachPhase.DONE, outcome=ApproachOutcome.REACHED, top=0.67, offset=-0.01
    )
    assert describe(done) == "reached (toy top 0.67, at -0.01)"
    assert describe(ApproachStatus(phase=ApproachPhase.DONE)) == "?"


def settings_for_the_simulation() -> JetankSettings:
    return JetankSettings.model_validate(
        {
            "drive": {"max_speed": 0.5},
            "facing": {"target_x": STRAIGHT_X, "turn_rate_dps": 25.0},
            "approach": {"target_x": STRAIGHT_X},
        }
    )


def simulated_rig(world: DrivingWorld, clock: FakeClock) -> TurningRig:
    drive = DriveController(world.motors, clock, DriveConfig(max_speed=0.5))
    return TurningRig(perception=world, drive=drive)


def test_face_and_approach_turns_then_drives_to_the_grasp_position() -> None:
    clock = FakeClock(100.0)
    world = DrivingWorld(clock, FakeMotorDriver(), distance_cm=80.0, bearing_deg=25.0)
    lines: list[str] = []
    outcome = face_and_approach(
        simulated_rig(world, clock),
        settings_for_the_simulation(),
        "toy_animal",
        clock,
        clock.advance,
        lines.append,
    )
    assert outcome is ApproachOutcome.REACHED
    assert world.distance_cm() == pytest.approx(4.8 / (0.705 - 0.35), abs=2.0)  # ~13.5 cm
    assert world.motors.current.is_stopped
    assert any(line.startswith("turn left") for line in lines)
    assert any(line.startswith("driving") for line in lines)
    assert lines[-1].startswith("reached")


def test_face_and_approach_does_not_drive_without_a_centred_toy() -> None:
    clock = FakeClock(100.0)
    world = DrivingWorld(clock, FakeMotorDriver(), distance_cm=80.0, bearing_deg=170.0)
    lines: list[str] = []
    outcome = face_and_approach(
        simulated_rig(world, clock),
        settings_for_the_simulation(),
        "toy_animal",
        clock,
        clock.advance,
        lines.append,
    )
    assert outcome is None
    assert lines[-1] == "not approaching: facing ended lost"
    assert world.driven_cm == 0.0


# --- the command, end to end with the fake camera, model, motors and servos ---


def fast_config(tmp_path: Path) -> Path:
    config = tmp_path / "jetank.yaml"
    config.write_text(
        "detector: {class_names: [toy_animal, floor], floor_label: floor, responses: {}}\n"
        "facing: {lost_timeout_s: 0.2, time_limit_s: 2}\n",
        encoding="utf-8",
    )
    return config


def test_approach_on_fakes_finds_no_toy_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--config", str(fast_config(tmp_path)), "approach", "--pose", "none"]) == 2
    assert "not approaching" in capsys.readouterr().out


def test_approach_repeats_until_quit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    attempts: list[ApproachOutcome | None] = []

    def counting(*args: object, **kwargs: object) -> ApproachOutcome | None:
        attempts.append(None)
        return None

    monkeypatch.setattr(approach_command, "face_and_approach", counting)
    argv = ["--config", str(fast_config(tmp_path)), "approach", "--pose", "none", "--repeat"]
    assert main(argv) == 2
    assert len(attempts) == 2


def test_approach_exits_0_when_the_toy_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        approach_command, "face_and_approach", lambda *args, **kwargs: ApproachOutcome.REACHED
    )
    assert main(["--config", str(fast_config(tmp_path)), "approach", "--pose", "none"]) == 0


def test_approach_ctrl_c_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: object, **kwargs: object) -> ApproachOutcome:
        raise KeyboardInterrupt

    monkeypatch.setattr(approach_command, "face_and_approach", interrupted)
    assert main(["--config", str(fast_config(tmp_path)), "approach", "--pose", "none"]) == 2


def test_approach_quits_on_end_of_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    monkeypatch.setattr(approach_command, "face_and_approach", lambda *args, **kwargs: None)
    argv = ["--config", str(fast_config(tmp_path)), "approach", "--pose", "none", "--repeat"]
    assert main(argv) == 2
