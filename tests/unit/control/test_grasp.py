from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from jetank.config.grasp import GraspConfig
from jetank.control.arm import ArmController
from jetank.control.grasp import GraspPhase, GraspPoses, GraspSequence
from jetank.control.gripper import GripperController
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.grasp import GraspOutcome
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.domain.servo import ArmPose, GripperCalibration, JointCalibration, JointName
from jetank.drivers.fake import FakeClock, FakeServo, FakeServoBus
from jetank.errors import ServoError, ServoVoltageError

GRIPPER = GripperCalibration(servo_id=4, open_position=955, closed_position=740, grip_overshoot=130)
HOLDING_MARGIN = 80  # holding from 690 (grip position 610 + 80)
JOINTS = {
    JointName.SHOULDER: JointCalibration(
        servo_id=2, min_position=223, max_position=948, home_position=870
    ),
    JointName.ELBOW: JointCalibration(
        servo_id=3, min_position=90, max_position=985, home_position=479
    ),
}
POSES = GraspPoses(
    pre_grasp=ArmPose(positions={JointName.SHOULDER: 850, JointName.ELBOW: 143}),
    grasp=ArmPose(positions={JointName.SHOULDER: 858, JointName.ELBOW: 147}),
    carry=ArmPose(positions={JointName.SHOULDER: 749, JointName.ELBOW: 161}),
    search=ArmPose(positions={JointName.SHOULDER: 724, JointName.ELBOW: 210}),
)
CONFIG = GraspConfig(check_frames=3, check_timeout_s=1.0, time_limit_s=30.0)
TICK_S = 0.05


@dataclass
class JawsBus(FakeServoBus):
    """A bus whose closing jaws stop where an object between them holds them."""

    jaws_stop_at: int | None = None

    def move(self, servo_id: int, position: int, duration_s: float) -> None:
        super().move(servo_id, position, duration_s)
        closing = servo_id == GRIPPER.servo_id and position == GRIPPER.grip_position
        if closing and self.jaws_stop_at is not None:
            self.servos[servo_id].position = self.jaws_stop_at


@dataclass
class Camera:
    """A new frame on every look, showing ``tracks``; ``remembered`` ones are not in it."""

    clock: FakeClock
    tracks: tuple[Track, ...] = ()
    looks: int = 0
    fault: PerceptionFault | None = None
    remembered: tuple[Track, ...] = ()
    frames: list[float] = field(default_factory=list)

    def snapshot(self) -> PerceptionSnapshot:
        self.looks += 1
        now = self.clock.monotonic()
        if self.fault is not None:
            return PerceptionSnapshot(
                taken_s=now, max_age_s=0.5, fault=self.fault, fault_detail="broken"
            )
        self.frames.append(now)
        seen = tuple(t.model_copy(update={"last_seen_s": now}) for t in self.tracks)
        return PerceptionSnapshot(
            taken_s=now,
            frame_s=now,
            analysed_s=now,
            tracks=(*self.remembered, *seen),
            max_age_s=0.5,
        )


def toy_at_the_spot(last_seen_s: float = 0.0) -> Track:
    return Track(
        track_id=1,
        label="toy_animal",
        box=BoundingBox(x1=0.38, y1=0.67, x2=0.48, y2=0.95),
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=last_seen_s,
        confirmed=True,
    )


class Rig:
    def __init__(
        self,
        config: GraspConfig = CONFIG,
        jaws_stop_at: int | None = 798,
        poses: GraspPoses = POSES,
    ) -> None:
        self.clock = FakeClock(100.0)
        self.bus = JawsBus(
            servos={
                2: FakeServo(position=724),
                3: FakeServo(position=210),
                4: FakeServo(position=955),
            },
            jaws_stop_at=jaws_stop_at,
        )
        self.arm = ArmController(self.bus, JOINTS, 150.0)
        self.gripper = GripperController(self.bus, GRIPPER, 0.8, 0.5, 0.35)
        self.camera = Camera(self.clock)
        self.sequence = GraspSequence(
            self.arm,
            self.gripper,
            self.camera,
            self.clock,
            config,
            poses,
            "toy_animal",
            HOLDING_MARGIN,
        )
        self.phases: list[GraspPhase] = []

    def run(self, max_steps: int = 2000) -> GraspOutcome:
        for _ in range(max_steps):
            status = self.sequence.step()
            if not self.phases or self.phases[-1] is not status.phase:
                self.phases.append(status.phase)
            if status.outcome is not None:
                return status.outcome
            self.clock.advance(TICK_S)
        raise AssertionError("grasp did not end")

    def shoulder(self) -> int:
        return self.bus.servos[2].position

    def jaws(self) -> int:
        return self.bus.servos[4].position


def test_a_firm_grasp_lifts_checks_and_puts_the_toy_back() -> None:
    rig = Rig()
    assert rig.run() is GraspOutcome.HELD
    status = rig.sequence.status
    assert status.closed_jaws is not None
    assert status.closed_jaws.position == 798
    assert status.closed_jaws.holding
    assert status.lifted_jaws is not None
    assert status.lifted_jaws.holding
    assert status.toy_left_on_floor is False
    assert rig.phases == [
        GraspPhase.OPENING,
        GraspPhase.LOWERING,
        GraspPhase.REACHING,
        GraspPhase.CLOSING,
        GraspPhase.LIFTING,
        GraspPhase.CHECKING,
        GraspPhase.PUTTING_DOWN,
        GraspPhase.RELEASING,
        GraspPhase.RETURNING,
        GraspPhase.DONE,
    ]
    assert rig.shoulder() == 724  # back in the search pose
    assert rig.jaws() == GRIPPER.open_position


def test_the_arm_moves_only_after_each_move_had_its_time() -> None:
    rig = Rig()
    rig.sequence.step()  # opening
    rig.sequence.step()
    assert rig.sequence.status.phase is GraspPhase.OPENING  # still waiting for the jaws
    rig.clock.advance(CONFIG.open_s)
    rig.sequence.step()
    assert rig.sequence.status.phase is GraspPhase.LOWERING
    assert rig.shoulder() == 850


def test_a_toy_still_on_the_floor_is_missed_and_the_jaws_open() -> None:
    rig = Rig(jaws_stop_at=655)
    rig.camera.tracks = (toy_at_the_spot(),)
    assert rig.run() is GraspOutcome.MISSED
    assert rig.sequence.status.toy_left_on_floor is True
    assert GraspPhase.PUTTING_DOWN not in rig.phases
    assert rig.jaws() == GRIPPER.open_position
    assert rig.shoulder() == 724


def test_firm_looking_jaws_with_the_toy_still_there_are_a_miss() -> None:
    rig = Rig(jaws_stop_at=798)  # e.g. pinched the floor mat
    rig.camera.tracks = (toy_at_the_spot(),)
    assert rig.run() is GraspOutcome.MISSED


def test_a_thin_grip_that_lifted_the_toy_counts() -> None:
    rig = Rig(jaws_stop_at=655)  # thin legs: the jaws close as far as empty ones
    assert rig.run() is GraspOutcome.HELD_THIN


def test_without_fresh_frames_the_jaws_decide() -> None:
    rig = Rig()
    rig.camera.fault = PerceptionFault.CAMERA_STALLED
    assert rig.run() is GraspOutcome.HELD
    assert rig.sequence.status.toy_left_on_floor is None


def test_the_check_only_uses_frames_from_after_the_lift() -> None:
    rig = Rig()
    rig.run()
    lifted_at = rig.camera.frames[0]
    assert len(rig.camera.frames) == CONFIG.check_frames
    assert all(frame >= lifted_at for frame in rig.camera.frames)


def test_without_put_back_the_toy_stays_in_the_carry_pose() -> None:
    rig = Rig(CONFIG.model_copy(update={"put_back": False}))
    assert rig.run() is GraspOutcome.HELD
    assert rig.shoulder() == 749
    assert rig.jaws() == 798
    assert rig.sequence.status.detail == "holding in the carry pose"


def test_a_servo_fault_ends_the_attempt_without_further_commands() -> None:
    rig = Rig()
    for _ in range(30):  # into the lowering
        rig.sequence.step()
        rig.clock.advance(TICK_S)
    moves = len(rig.bus.moves)
    rig.bus.fail_with = ServoError("servo 2 reported fault 0x01")
    assert rig.run() is GraspOutcome.FAILED
    assert "0x01" in rig.sequence.status.detail
    assert len(rig.bus.moves) == moves


def test_the_time_limit_ends_the_attempt() -> None:
    rig = Rig(CONFIG.model_copy(update={"time_limit_s": 1.0}))
    assert rig.run() is GraspOutcome.TIMED_OUT


def test_cancel_ends_the_attempt_and_is_idempotent() -> None:
    rig = Rig()
    rig.sequence.step()
    moves = len(rig.bus.moves)
    assert rig.sequence.cancel().outcome is GraspOutcome.CANCELLED
    assert rig.sequence.cancel().outcome is GraspOutcome.CANCELLED
    assert rig.sequence.step().outcome is GraspOutcome.CANCELLED
    assert len(rig.bus.moves) == moves


@pytest.mark.parametrize("on_floor_frames", [0, 1, 2, 3])
def test_the_majority_of_frames_decides(on_floor_frames: int) -> None:
    rig = Rig()
    seen = iter([True] * on_floor_frames + [False] * (3 - on_floor_frames))
    original = rig.camera.snapshot

    def look() -> PerceptionSnapshot:
        snapshot = original()
        if rig.sequence.status.phase is GraspPhase.CHECKING:
            tracks = (toy_at_the_spot(rig.clock.monotonic()),) if next(seen, False) else ()
            snapshot = snapshot.model_copy(update={"tracks": tracks})
        return snapshot

    rig.camera.snapshot = look  # type: ignore[method-assign]
    outcome = rig.run()
    assert outcome is (GraspOutcome.MISSED if on_floor_frames >= 2 else GraspOutcome.HELD)


def test_a_toy_the_tracker_only_remembers_on_the_floor_was_lifted() -> None:
    """2026-12-26: a lifted giraffe counted as missed, from a track up to 1 s old."""
    rig = Rig(jaws_stop_at=646)
    rig.camera.remembered = (toy_at_the_spot(),)
    assert rig.run() is GraspOutcome.HELD_THIN
    assert rig.sequence.status.toy_left_on_floor is False


@pytest.mark.parametrize(
    ("jaws_stop_at", "expected"), [(646, GraspOutcome.MISSED), (798, GraspOutcome.HELD)]
)
def test_a_toy_reaching_into_the_spot_is_a_miss_only_if_the_jaws_are_empty(
    jaws_stop_at: int, expected: GraspOutcome
) -> None:
    """2027-01-02: a missed cow, its box reaching the spot from the right, counted as lifted."""
    rig = Rig(jaws_stop_at=jaws_stop_at)
    box = BoundingBox(x1=0.50, y1=0.75, x2=0.90, y2=1.0)
    rig.camera.tracks = (toy_at_the_spot().model_copy(update={"box": box}),)
    assert rig.run() is expected


def test_a_shadow_at_the_spot_taken_for_a_toy_does_not_make_a_lift_a_miss() -> None:
    """2026-12-26: the held giraffe's shadow lay at the check spot, a weak "toy"."""
    rig = Rig(jaws_stop_at=646)
    rig.camera.tracks = (toy_at_the_spot().model_copy(update={"confidence": 0.45}),)
    assert rig.run() is GraspOutcome.HELD_THIN


RISING = GraspPoses(
    pre_grasp=POSES.pre_grasp,
    grasp=ArmPose(positions={JointName.SHOULDER: 900, JointName.ELBOW: 147}),
    carry=POSES.carry,
    search=POSES.search,
    closed=ArmPose(positions={JointName.SHOULDER: 874}),
)


def shoulder_targets(rig: Rig, phase: GraspPhase) -> list[int]:
    """Run the attempt; the shoulder positions commanded while in ``phase``."""
    targets: list[int] = []
    while rig.sequence.status.outcome is None:
        before = len(rig.bus.moves)
        was = rig.sequence.status.phase
        now = rig.sequence.step().phase
        if was is phase and now is phase:
            targets += [m.position for m in rig.bus.moves[before:] if m.servo_id == 2]
        rig.clock.advance(TICK_S)
    return targets


def test_the_arm_rises_all_the_way_when_the_jaws_close_empty() -> None:
    """2026-12-28: at the height that holds a round body, closed empty jaws hit the floor."""
    rig = Rig(jaws_stop_at=GRIPPER.grip_position, poses=RISING)
    assert shoulder_targets(rig, GraspPhase.CLOSING) == [874 - CONFIG.closing_lead]


def test_the_arm_stays_lower_around_a_thick_body() -> None:
    rig = Rig(jaws_stop_at=900, poses=RISING)
    (target,) = shoulder_targets(rig, GraspPhase.CLOSING)
    assert 874 < target + CONFIG.closing_lead < 900


def test_the_arm_rises_step_by_step_with_the_jaws() -> None:
    rig = Rig(jaws_stop_at=None, poses=RISING)
    while rig.sequence.step().phase is not GraspPhase.CLOSING:
        rig.clock.advance(TICK_S)
    heights = []
    for jaws in (955, 900, 800, 700, 610):
        rig.bus.servos[4].position = jaws
        rig.clock.advance(0.01)
        rig.sequence.step()
        heights.append(rig.shoulder())
    assert heights[0] == 900
    assert heights == sorted(heights, reverse=True)
    assert len(set(heights)) == len(heights)


def test_a_held_toy_is_put_down_at_the_height_it_was_gripped() -> None:
    rig = Rig(jaws_stop_at=655, poses=RISING)
    while rig.sequence.step().phase is not GraspPhase.PUTTING_DOWN:
        rig.clock.advance(TICK_S)
    assert rig.shoulder() == pytest.approx(874, abs=1)  # not 900: the closed tips would hit
    assert rig.bus.servos[3].position == 147


def test_without_a_closed_pose_the_arm_stands_still_while_closing() -> None:
    assert shoulder_targets(Rig(), GraspPhase.CLOSING) == []


def test_a_servo_fault_while_rising_ends_the_attempt() -> None:
    rig = Rig(poses=RISING)
    while rig.sequence.step().phase is not GraspPhase.CLOSING:
        rig.clock.advance(TICK_S)
    rig.bus.fail_with = ServoError("servo 2 reported fault 0x20")
    assert rig.sequence.step().outcome is GraspOutcome.FAILED


def run_to(rig: Rig, phase: GraspPhase) -> None:
    for _ in range(2000):
        if rig.sequence.step().phase is phase:
            return
        rig.clock.advance(TICK_S)
    raise AssertionError(f"never {phase}")


def test_the_jaws_press_less_while_they_hold_and_fully_when_closing_again() -> None:
    rig = Rig()
    run_to(rig, GraspPhase.LIFTING)
    assert rig.bus.servos[4].torque_limit == 0.35
    rig.run()
    rig.gripper.shut()
    assert rig.bus.servos[4].torque_limit == 0.5


def test_empty_jaws_are_not_eased() -> None:
    rig = Rig(jaws_stop_at=655)
    run_to(rig, GraspPhase.LIFTING)
    assert rig.bus.servos[4].torque_limit == 0.5


def test_too_little_voltage_while_holding_puts_the_toy_down_gently() -> None:
    """2027-01-02: the arm went limp and dropped the cow."""
    rig = Rig()
    run_to(rig, GraspPhase.CHECKING)
    rig.bus.fail_with = ServoVoltageError("servo 1: supply voltage 3.9 V")
    eased = rig.bus.set_torque_limit

    def relieve(servo_id: int, fraction: float) -> None:
        rig.bus.fail_with = None  # less force, less load on the supply
        eased(servo_id, fraction)

    rig.bus.set_torque_limit = relieve  # type: ignore[method-assign]
    assert rig.run() is GraspOutcome.FAILED
    assert rig.phases == [
        GraspPhase.CHECKING,
        GraspPhase.EASING,
        GraspPhase.PUTTING_DOWN,
        GraspPhase.RELEASING,
        GraspPhase.RETURNING,
        GraspPhase.DONE,
    ]
    assert rig.shoulder() == 724  # back in the search pose
    assert rig.jaws() == GRIPPER.open_position
    assert "3.9 V" in rig.sequence.status.detail


def test_voltage_that_stays_too_low_ends_the_attempt() -> None:
    rig = Rig()
    run_to(rig, GraspPhase.LIFTING)
    rig.bus.fail_with = ServoVoltageError("servo 1: supply voltage 3.9 V")
    assert rig.run() is GraspOutcome.FAILED
    assert "3.9 V" in rig.sequence.status.detail
