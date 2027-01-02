from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

import pytest

from jetank.app import grasp_attempt, grasp_command
from jetank.app.cli import main
from jetank.app.grasp_attempt import describe, grasp_once, grasp_with_retries
from jetank.app.grasp_command import grasp_poses, label_name, with_tries
from jetank.app.grasp_rig import GraspingRig
from jetank.app.line_up import LineUpOutcome
from jetank.config.settings import DriveConfig, JetankSettings
from jetank.control.arm import ArmController
from jetank.control.drive import DriveController
from jetank.control.grasp import GraspPhase, GraspStatus
from jetank.control.gripper import GripperController
from jetank.domain.approach import ApproachOutcome
from jetank.domain.drop_off import DeliveryOutcome
from jetank.domain.grasp import GraspAttempt, GraspOutcome, GraspSubject, JawReading
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.domain.run_log import RunResult, summary_line
from jetank.drivers.fake import FakeClock, FakeFrameAnalyzer, FakeMotorDriver, FakeServo
from jetank.drivers.grasp_memory_directory import GraspMemoryDirectory
from jetank.drivers.run_directory import RunDirectory
from jetank.errors import JetankError
from tests.unit.control.approach_helpers import STRAIGHT_X, DrivingWorld
from tests.unit.control.test_grasp import GRIPPER, JOINTS, POSES, JawsBus

if TYPE_CHECKING:
    from pathlib import Path


CARRY_SHOULDER = 749


def test_animal_names_are_normalised_or_refused() -> None:
    assert label_name(" Cow ", "--animal") == "cow"
    with pytest.raises(JetankError, match="invalid --animal"):
        label_name("../cow", "--animal")


def test_tries_replace_the_configured_number_within_its_limits() -> None:
    settings = JetankSettings()
    assert with_tries(settings, None) is settings
    assert with_tries(settings, 1).grasp.max_tries == 1
    with pytest.raises(JetankError, match="invalid --tries 0"):
        with_tries(settings, 0)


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
    """The driving world, without the toy while the arm holds it up (if it is lifted).

    With ``lifts``, the first ``misses`` grasps leave the toy on the floor.
    """

    world: DrivingWorld
    bus: JawsBus
    lifts: bool
    misses: int = 0
    grasps: int = 0
    fail_after_grasps: int | None = None
    _carrying: bool = False

    def snapshot(self) -> PerceptionSnapshot:
        snapshot = self.world.snapshot()
        carrying = self.bus.servos[2].position == CARRY_SHOULDER
        self.grasps += carrying and not self._carrying
        self._carrying = carrying
        if self.grasps == self.fail_after_grasps and self.world.motors.current.left < 0:
            return PerceptionSnapshot(
                taken_s=snapshot.taken_s,
                max_age_s=0.5,
                fault=PerceptionFault.STOPPED,
                fault_detail="broken",
            )
        if self.lifts and carrying and self.grasps > self.misses:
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


def simulated_rig(
    lifts: bool,
    jaws_stop_at: int,
    bearing_deg: float = 0.0,
    misses: int = 0,
    fail_after_grasps: int | None = None,
) -> GraspingRig:
    clock = FakeClock(100.0)
    motors = FakeMotorDriver()
    bus = JawsBus(
        servos={2: FakeServo(position=870), 3: FakeServo(position=479), 4: FakeServo(position=955)},
        jaws_stop_at=jaws_stop_at,
    )
    world = DrivingWorld(clock, motors, distance_cm=60.0, bearing_deg=bearing_deg)
    return GraspingRig(
        perception=LiftableWorld(world, bus, lifts, misses, fail_after_grasps=fail_after_grasps),
        drive=DriveController(motors, clock, DriveConfig(max_speed=0.5)),
        arm=ArmController(bus, JOINTS, 150.0),
        gripper=GripperController(bus, GRIPPER, 0.8, 0.5),
        jpeg=lambda: b"carry" if bus.servos[2].position == CARRY_SHOULDER else b"jpeg",
    )


def run_once(
    rig: GraspingRig, tmp_path: Path, animal: str = "cow", reposition: bool = False
) -> tuple[object, list[str]]:
    settings = settings_for_the_simulation(tmp_path)
    if reposition:
        enabled = settings.reposition.model_copy(update={"enabled": True})
        settings = settings.model_copy(update={"reposition": enabled})
    clock = rig.drive._clock  # the simulation's clock
    assert isinstance(clock, FakeClock)
    lines: list[str] = []
    attempt = grasp_once(
        rig,
        settings,
        POSES,
        "toy_animal",
        GraspSubject(animal=animal, floor="tile"),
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
    assert saved[0].lifted_image_file == f"{saved[0].record_id}-lifted.jpg"
    lifted = tmp_path / "memory" / "cow" / saved[0].lifted_image_file
    assert lifted.read_bytes() == b"carry"
    assert saved[0].grasp_pose == POSES.grasp
    assert saved[0].floor == "tile"
    assert saved[0].try_number == 1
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
    assert lines[-1] == "not grasping: no toy found"
    assert GraspMemoryDirectory(tmp_path / "memory").animals() == []


def test_grasp_once_does_not_grasp_if_the_toy_is_lost_on_the_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lost = ApproachOutcome.LOST
    monkeypatch.setattr(grasp_attempt, "face_and_approach", lambda *args, **kwargs: lost)
    attempt, lines = run_once(simulated_rig(lifts=True, jaws_stop_at=798), tmp_path)
    assert attempt is None
    assert lines[-1] == "not grasping: approach ended lost"


@pytest.mark.parametrize(
    ("lined_up", "grasped"),
    [
        (LineUpOutcome.READY, True),
        (LineUpOutcome.STILL_ACROSS, False),
        (LineUpOutcome.FAILED, False),
    ],
)
def test_with_repositioning_only_a_lined_up_toy_is_grasped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lined_up: LineUpOutcome, grasped: bool
) -> None:
    monkeypatch.setattr(grasp_attempt, "line_up", lambda *_: lined_up)
    rig = simulated_rig(lifts=True, jaws_stop_at=798)
    attempt, lines = run_once(rig, tmp_path, reposition=True)
    assert (attempt is not None) is grasped
    assert any("lining up ended" in line for line in lines) is not grasped


def run_with_retries(
    rig: GraspingRig, tmp_path: Path, max_tries: int = 3
) -> tuple[GraspAttempt | None, list[GraspAttempt], list[str]]:
    settings = with_tries(settings_for_the_simulation(tmp_path), max_tries)
    clock = rig.drive._clock  # the simulation's clock
    assert isinstance(clock, FakeClock)
    lines: list[str] = []
    memory = GraspMemoryDirectory(tmp_path / "memory")
    start = datetime(2026, 12, 26, 17, 0, tzinfo=timezone.utc)
    last = grasp_with_retries(
        rig,
        settings,
        POSES,
        "toy_animal",
        GraspSubject(animal="cow"),
        clock,
        clock.advance,
        memory,
        lambda: start + timedelta(seconds=clock.monotonic()),
        lines.append,
    )
    assert not rig.drive.is_moving
    return last, memory.load("cow"), lines


def test_a_confirmed_miss_backs_off_and_is_tried_again(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=True, jaws_stop_at=655, misses=1)
    last, saved, lines = run_with_retries(rig, tmp_path)
    assert [a.outcome for a in saved] == [GraspOutcome.MISSED, GraspOutcome.HELD_THIN]
    assert [a.try_number for a in saved] == [1, 2]
    assert last == saved[-1]
    assert "backing off for try 2 of 3" in lines
    assert isinstance(rig.perception, LiftableWorld)
    assert rig.perception.world.reversed_cm > 5.0  # 1 s at 0.5 x 0.5 of 40 cm/s


def test_a_thin_lift_is_not_tried_again(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=True, jaws_stop_at=655)
    _, saved, _ = run_with_retries(rig, tmp_path)
    assert [a.outcome for a in saved] == [GraspOutcome.HELD_THIN]


def test_retries_end_after_max_tries(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=False, jaws_stop_at=655)
    last, saved, lines = run_with_retries(rig, tmp_path, max_tries=2)
    assert [a.try_number for a in saved] == [1, 2]
    assert last is not None
    assert last.outcome is GraspOutcome.MISSED
    assert lines[-1] == "giving up on 'cow' after 2 missed"


def test_one_try_never_reverses(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=False, jaws_stop_at=655)
    _, saved, lines = run_with_retries(rig, tmp_path, max_tries=1)
    assert len(saved) == 1
    assert not any(line.startswith("backing off") for line in lines)


def test_a_camera_failure_while_backing_off_ends_the_run(tmp_path: Path) -> None:
    rig = simulated_rig(lifts=False, jaws_stop_at=655, fail_after_grasps=1)
    last, saved, lines = run_with_retries(rig, tmp_path)
    assert saved == [last]
    assert lines[-1] == "not trying again: the camera or the model failed"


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
        f"runs: {{directory: {tmp_path / 'runs'}}}\n"
        "look_around: {max_deg: 0, look_s: 0.05}\n"  # these tests run in real time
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
    (run,) = RunDirectory(tmp_path / "runs", min_free_mb=0).runs()
    assert run.result is RunResult.NOT_REACHED
    assert run.subject.animal == "cow"
    assert "not grasping" in run.detail


@pytest.mark.usefixtures("no_waiting")
def test_grasp_records_nothing_if_switched_off(
    tmp_path: Path,
) -> None:
    config = fake_config(tmp_path)
    config.write_text(
        config.read_text().replace("runs: {directory", "runs: {enabled: false, directory")
    )
    assert main(["--config", str(config), "grasp", "--animal", "cow"]) == 2
    assert not (tmp_path / "runs").exists()


def test_grasp_refuses_an_odd_animal_name(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--config", str(fake_config(tmp_path)), "grasp", "--animal", "a/b"]) == 1
    assert "invalid --animal" in capsys.readouterr().err


def test_grasp_refuses_an_odd_floor_name_and_number_of_tries(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = str(fake_config(tmp_path))
    assert main(["--config", config, "grasp", "--floor", "a/b"]) == 1
    assert "invalid --floor" in capsys.readouterr().err
    assert main(["--config", config, "grasp", "--tries", "0"]) == 1
    assert "invalid --tries" in capsys.readouterr().err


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

    def fake_once(*args: object, **kwargs: object) -> GraspAttempt:
        calls.append("attempt")
        return GraspAttempt(
            record_id="20270102-131556-225343",
            recorded_at=datetime(2027, 1, 2, tzinfo=timezone.utc),
            outcome=next(outcomes),
        )

    monkeypatch.setattr(grasp_command, "grasp_with_retries", fake_once)
    argv = ["--config", str(fake_config(tmp_path)), "grasp", "--repeat"]
    assert main(argv) == 0
    assert calls == ["attempt", "attempt"]
    runs = RunDirectory(tmp_path / "runs", min_free_mb=0).runs()
    assert [run.grasp for run in runs] == [GraspOutcome.MISSED, GraspOutcome.HELD_THIN]
    assert runs[-1].attempt_id == "20270102-131556-225343"


@pytest.mark.usefixtures("no_waiting")
def test_grasp_ctrl_c_exits_2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(grasp_command, "grasp_with_retries", interrupted)
    assert main(["--config", str(fake_config(tmp_path)), "grasp"]) == 2


@pytest.mark.usefixtures("no_waiting")
def test_grasp_quits_on_end_of_input(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    monkeypatch.setattr(grasp_command, "grasp_with_retries", lambda *args, **kwargs: None)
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
    assert poses.closed is None  # the arm rises while closing only if a pose is named

    rising = settings.grasp.model_copy(update={"closed_pose": "carry"})
    assert grasp_poses(settings.model_copy(update={"grasp": rising})).closed == poses.carry


@pytest.fixture
def no_marker_finder(monkeypatch: pytest.MonkeyPatch) -> None:
    """The laptop has no OpenCV, which finds the marker."""
    monkeypatch.setattr("jetank.app.grasp_rig.open_analyzer", lambda *_: FakeFrameAnalyzer())


@pytest.mark.usefixtures("no_waiting", "no_marker_finder")
@pytest.mark.parametrize(
    ("lifted", "delivered", "code", "summary"),
    [
        (GraspOutcome.HELD, DeliveryOutcome.DELIVERED, 0, "held, delivered"),
        (GraspOutcome.HELD, DeliveryOutcome.NOT_REACHED, 2, "held, not reached"),
        (GraspOutcome.MISSED, None, 2, "missed"),
    ],
)
def test_grasp_delivers_only_a_lifted_toy_and_records_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lifted: GraspOutcome,
    delivered: DeliveryOutcome | None,
    code: int,
    summary: str,
) -> None:
    attempt = GraspAttempt(
        record_id="20270102-131556-225343",
        recorded_at=datetime(2027, 1, 2, tzinfo=timezone.utc),
        outcome=lifted,
    )
    monkeypatch.setattr(grasp_command, "grasp_with_retries", lambda *args: attempt)
    monkeypatch.setattr(grasp_command, "deliver", lambda *args: delivered)
    assert main(["--config", str(fake_config(tmp_path)), "grasp", "--deliver"]) == code
    (run,) = RunDirectory(tmp_path / "runs", min_free_mb=0).runs()
    assert run.delivery is delivered
    assert summary in summary_line(run)


@pytest.mark.usefixtures("no_waiting", "no_marker_finder")
def test_deliver_alone_is_recorded_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grasp_command, "deliver", lambda *args, **kwargs: DeliveryOutcome.DELIVERED)
    assert main(["--config", str(fake_config(tmp_path)), "deliver"]) == 0
    (run,) = RunDirectory(tmp_path / "runs", min_free_mb=0).runs()
    assert run.command == "deliver"
    assert run.result is RunResult.FINISHED
    assert "delivered" in summary_line(run)

    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(grasp_command, "deliver", interrupted)
    assert main(["--config", str(fake_config(tmp_path)), "deliver"]) == 2
