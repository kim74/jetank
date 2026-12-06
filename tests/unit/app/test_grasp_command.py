from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import pytest

from jetank.app import grasp_command
from jetank.app.cli import main
from jetank.app.grasp_command import animal_name, describe, grasp_once, grasp_poses
from jetank.app.grasp_rig import GraspingRig
from jetank.config.settings import DriveConfig, JetankSettings
from jetank.control.arm import ArmController
from jetank.control.drive import DriveController
from jetank.control.grasp import GraspPhase, GraspStatus
from jetank.control.gripper import GripperController
from jetank.domain.grasp import GraspOutcome, JawReading
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakeServo
from jetank.drivers.grasp_memory_directory import GraspMemoryDirectory
from jetank.errors import JetankError
from tests.unit.control.approach_helpers import STRAIGHT_X, DrivingWorld
from tests.unit.control.test_grasp import GRIPPER, JOINTS, POSES, JawsBus

if TYPE_CHECKING:
    from pathlib import Path

    from jetank.domain.perception import PerceptionSnapshot

CARRY_SHOULDER = 749


def test_animal_names_are_normalised_or_refused() -> None:
    assert animal_name(" Cow ") == "cow"
    with pytest.raises(JetankError, match="invalid --animal"):
        animal_name("../cow")


def test_describe_each_phase() -> None:
    assert describe(GraspStatus(phase=GraspPhase.PUTTING_DOWN)) == "putting down"
    held = GraspStatus(
        phase=GraspPhase.DONE,
        outcome=GraspOutcome.HELD,
        lifted_jaws=JawReading(position=798, holding=True),
        toy_left_on_floor=False,
    )
    assert describe(held) == "held (jaws 798, holding; toy off the floor)"
    missed = GraspStatus(
        phase=GraspPhase.DONE,
        outcome=GraspOutcome.MISSED,
        lifted_jaws=JawReading(position=650, holding=False),
        toy_left_on_floor=True,
    )
    assert describe(missed) == "missed (jaws 650, closed; toy still on the floor)"
    failed = GraspStatus(phase=GraspPhase.DONE, outcome=GraspOutcome.FAILED, detail="fault")
    assert describe(failed) == "failed (fault)"
    assert describe(GraspStatus(phase=GraspPhase.DONE)) == "?"


@dataclass
class LiftableWorld:
    """The driving world, without the toy while the arm holds it up (if it is lifted)."""

    world: DrivingWorld
    bus: JawsBus
    lifts: bool

    def snapshot(self) -> PerceptionSnapshot:
        snapshot = self.world.snapshot()
        if self.lifts and self.bus.servos[2].position == CARRY_SHOULDER:
            return snapshot.model_copy(update={"tracks": ()})
        return snapshot


def settings_for_the_simulation(tmp_path: Path) -> JetankSettings:
    return JetankSettings.model_validate(
        {
            "drive": {"max_speed": 0.5},
            "facing": {"target_x": STRAIGHT_X, "turn_rate_dps": 25.0},
            "approach": {"target_x": STRAIGHT_X},
            "grasp": {"memory_directory": str(tmp_path / "memory")},
        }
    )


def simulated_rig(lifts: bool, jaws_stop_at: int, bearing_deg: float = 0.0) -> GraspingRig:
    clock = FakeClock(100.0)
    motors = FakeMotorDriver()
    bus = JawsBus(
        servos={2: FakeServo(position=870), 3: FakeServo(position=479), 4: FakeServo(position=955)},
        jaws_stop_at=jaws_stop_at,
    )
    world = DrivingWorld(clock, motors, distance_cm=60.0, bearing_deg=bearing_deg)
    return GraspingRig(
        perception=LiftableWorld(world, bus, lifts),
        drive=DriveController(motors, clock, DriveConfig(max_speed=0.5)),
        arm=ArmController(bus, JOINTS, 150.0),
        gripper=GripperController(bus, GRIPPER, 0.8, 0.5),
        jpeg=lambda: b"jpeg",
    )


def run_once(rig: GraspingRig, tmp_path: Path, animal: str = "cow") -> tuple[object, list[str]]:
    settings = settings_for_the_simulation(tmp_path)
    clock = rig.drive._clock  # the simulation's clock
    assert isinstance(clock, FakeClock)
    lines: list[str] = []
    attempt = grasp_once(
        rig,
        settings,
        POSES,
        "toy_animal",
        animal,
        clock,
        clock.advance,
        GraspMemoryDirectory(tmp_path / "memory"),
        lambda: datetime(2026, 12, 6, 17, 0, tzinfo=timezone.utc),
        lines.append,
    )
    return attempt, lines


def test_grasp_once_approaches_grasps_and_saves_a_held_attempt(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=True, jaws_stop_at=798, bearing_deg=15.0)
    attempt, lines = run_once(rig, tmp_path)
    assert attempt is not None
    saved = GraspMemoryDirectory(tmp_path / "memory").load("cow")
    assert saved == [attempt]
    assert saved[0].outcome is GraspOutcome.HELD
    assert saved[0].approach == "reached"
    assert saved[0].toy_box is not None
    assert (tmp_path / "memory" / "cow" / f"{saved[0].record_id}.jpg").read_bytes() == b"jpeg"
    assert any(line.startswith("driving") for line in lines)
    assert "held (jaws 798, holding; toy off the floor)" in lines
    assert lines[-1] == f"saved attempt {saved[0].record_id} for 'cow'"


def test_grasp_once_saves_a_miss_too(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=False, jaws_stop_at=655)
    attempt, _ = run_once(rig, tmp_path, animal="giraffe")
    assert attempt is not None
    assert [a.outcome for a in GraspMemoryDirectory(tmp_path / "memory").load("giraffe")] == [
        GraspOutcome.MISSED
    ]


def test_grasp_once_does_not_grasp_without_reaching_the_toy(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=True, jaws_stop_at=798, bearing_deg=170.0)  # behind the robot
    attempt, lines = run_once(rig, tmp_path)
    assert attempt is None
    assert lines[-1] == "not grasping: approach ended -"
    assert GraspMemoryDirectory(tmp_path / "memory").animals() == []


# --- the command, end to end with the fake camera, model, motors and servos ---

POSES_YAML = (
    "servos: {backend: fake}\n"
    "facing: {lost_timeout_s: 0.2, time_limit_s: 2}\n"
    "arm:\n"
    "  joints:\n"
    "    camera_tilt: {servo_id: 5, min_position: 244, max_position: 783, home_position: 535}\n"
    "  poses:\n"
    "    search: {positions: {camera_tilt: 572}}\n"
    "    pre_grasp: {positions: {camera_tilt: 616}}\n"
    "    grasp: {positions: {camera_tilt: 616}}\n"
    "    carry: {positions: {camera_tilt: 560}}\n"
)


def fake_config(tmp_path: Path, extra: str = POSES_YAML) -> Path:
    config = tmp_path / "jetank.yaml"
    config.write_text(
        "detector: {class_names: [toy_animal, floor], floor_label: floor, responses: {}}\n"
        f"grasp: {{memory_directory: {tmp_path / 'memory'}}}\n" + extra,
        encoding="utf-8",
    )
    return config


@pytest.fixture
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("jetank.app.grasp_rig.time.sleep", lambda _: None)
    monkeypatch.setattr("jetank.control.arm.ArmController.park", lambda self, sleep: None)


@pytest.mark.usefixtures("no_waiting")
def test_grasp_on_fakes_finds_no_toy_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--config", str(fake_config(tmp_path)), "grasp", "--animal", "cow"]) == 2
    assert "not grasping" in capsys.readouterr().out


def test_grasp_refuses_an_odd_animal_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--config", str(fake_config(tmp_path)), "grasp", "--animal", "a/b"]) == 1
    assert "invalid --animal" in capsys.readouterr().err


def test_grasp_needs_every_pose(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = fake_config(
        tmp_path, POSES_YAML.replace("    carry: {positions: {camera_tilt: 560}}\n", "")
    )
    assert main(["--config", str(config), "grasp"]) == 1
    assert "no arm pose 'carry'" in capsys.readouterr().err


@pytest.mark.usefixtures("no_waiting")
def test_grasp_repeats_until_quit_and_exits_0_after_a_lift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    outcomes = iter([GraspOutcome.MISSED, GraspOutcome.HELD_THIN])
    calls: list[str] = []

    def fake_once(*args: object, **kwargs: object) -> object:
        calls.append("attempt")
        return type("Attempt", (), {"outcome": next(outcomes)})()

    monkeypatch.setattr(grasp_command, "grasp_once", fake_once)
    argv = ["--config", str(fake_config(tmp_path)), "grasp", "--repeat"]
    assert main(argv) == 0
    assert calls == ["attempt", "attempt"]


@pytest.mark.usefixtures("no_waiting")
def test_grasp_ctrl_c_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(grasp_command, "grasp_once", interrupted)
    assert main(["--config", str(fake_config(tmp_path)), "grasp"]) == 2


@pytest.mark.usefixtures("no_waiting")
def test_grasp_quits_on_end_of_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    monkeypatch.setattr(grasp_command, "grasp_once", lambda *args, **kwargs: None)
    assert main(["--config", str(fake_config(tmp_path)), "grasp", "--repeat"]) == 2


def test_grasp_poses_come_from_the_config(tmp_path: Path) -> None:
    settings = JetankSettings.model_validate(
        {
            "arm": {
                "joints": {
                    "camera_tilt": {
                        "servo_id": 5,
                        "min_position": 244,
                        "max_position": 783,
                        "home_position": 535,
                    }
                },
                "poses": {
                    name: {"positions": {"camera_tilt": 500 + i}}
                    for i, name in enumerate(["search", "pre_grasp", "grasp", "carry"])
                },
            }
        }
    )
    poses = grasp_poses(settings)
    assert [next(iter(p.positions.values())) for p in (poses.search, poses.carry)] == [500, 503]
