from __future__ import annotations

import pytest

from jetank.config.facing import FacingConfig
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.facing import FaceTarget, FacingPhase
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.facing import FacingOutcome, pulse_for
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakePerceptionFeed

CONFIG = FacingConfig(
    target_x=0.5,
    dead_band=0.04,
    turn_speed=0.6,
    pulse_s_per_offset=1.0,
    min_pulse_s=0.05,
    max_pulse_s=0.3,
    settle_s=0.15,
    centred_frames=2,
    lost_timeout_s=1.0,
    time_limit_s=20.0,
    max_pulses=5,
)
TICK_S = 0.05


def toy(center_x: float, track_id: int = 1) -> Track:
    box = BoundingBox(x1=center_x - 0.02, y1=0.55, x2=center_x + 0.02, y2=0.6)
    return Track(
        track_id=track_id,
        label="toy_animal",
        box=box,
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
    )


class Rig:
    def __init__(self, config: FacingConfig = CONFIG) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=1.0))
        self.feed = FakePerceptionFeed()
        self.facing = FaceTarget(self.drive, self.feed, self.clock, config, "toy_animal")

    def see(self, *tracks: Track, age_s: float = 0.03) -> None:
        """A fresh snapshot of a frame captured ``age_s`` ago."""
        now = self.clock.monotonic()
        self.feed.current = PerceptionSnapshot(
            taken_s=now,
            frame_s=now - age_s,
            analysed_s=now,
            tracks=tracks,
            max_age_s=0.5,
        )

    def tick(self) -> None:
        self.clock.advance(TICK_S)

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.tick()
            self.facing.step()


def test_a_centred_toy_ends_without_moving() -> None:
    rig = Rig()
    rig.see(toy(0.52))
    rig.facing.step()
    rig.tick()
    rig.see(toy(0.51))
    status = rig.facing.step()
    assert status.outcome is FacingOutcome.CENTRED
    assert status.pulses == 0
    assert all(s.is_stopped for s in rig.motors.history)


def test_the_same_frame_is_not_counted_twice() -> None:
    rig = Rig()
    rig.see(toy(0.5))
    rig.facing.step()
    rig.tick()  # same snapshot, same frame
    assert rig.facing.step().outcome is None


def test_a_toy_on_the_left_turns_the_robot_left() -> None:
    rig = Rig()
    rig.see(toy(0.3))
    status = rig.facing.step()
    assert status.phase is FacingPhase.TURNING
    assert status.offset == pytest.approx(0.2)
    assert rig.motors.current.left < 0 < rig.motors.current.right  # counter-clockwise


def test_a_toy_on_the_right_turns_the_robot_right() -> None:
    rig = Rig()
    rig.see(toy(0.7))
    rig.facing.step()
    assert rig.motors.current.right < 0 < rig.motors.current.left  # clockwise


def test_the_turn_is_repeated_during_the_pulse_and_stopped_after_it() -> None:
    rig = Rig()
    rig.see(toy(0.3))  # offset 0.2 -> pulse 0.2 s
    rig.facing.step()
    sent = len(rig.motors.history)
    rig.run(3)  # 0.15 s: still turning, the watchdog keeps being fed
    assert len(rig.motors.history) == sent + 3
    assert not rig.motors.current.is_stopped
    assert not rig.drive.tick()
    rig.run(2)  # 0.25 s: pulse over
    assert rig.motors.current.is_stopped
    assert rig.facing.status.phase is FacingPhase.LOOKING


def test_after_a_pulse_frames_from_before_the_robot_settled_are_ignored() -> None:
    rig = Rig()
    rig.see(toy(0.3))  # pulse 0.2 s from 100.0
    rig.facing.step()
    rig.run(5)  # stopped at ~100.25; frames are trusted from ~100.40 on
    assert rig.facing.status.phase is FacingPhase.LOOKING
    rig.see(toy(0.3), age_s=0.2)  # captured at ~100.05, while still turning
    rig.run(1)
    assert rig.facing.status.phase is FacingPhase.LOOKING
    assert rig.facing.status.pulses == 1
    rig.run(3)  # now ~100.45
    rig.see(toy(0.5), age_s=0.01)  # captured after settling, now centred
    rig.facing.step()
    rig.tick()
    rig.see(toy(0.49), age_s=0.01)
    assert rig.facing.step().outcome is FacingOutcome.CENTRED
    assert rig.facing.status.pulses == 1


def test_pulses_bring_a_toy_to_the_centre() -> None:
    """A crude world: turning left moves the toy right in the image, 0.8 per pulse second."""
    rig = Rig()
    x = 0.2
    for _ in range(400):
        rig.see(toy(x), age_s=0.01)
        before = rig.facing.status.pulses
        status = rig.facing.step()
        if status.outcome is not None:
            break
        if status.pulses > before:
            pulse = pulse_for(0.5 - x, CONFIG)
            assert pulse is not None
            x += 0.8 * pulse.duration_s * (1 if pulse.angular > 0 else -1)
        rig.tick()
    assert rig.facing.status.outcome is FacingOutcome.CENTRED
    assert 2 <= rig.facing.status.pulses <= 4
    assert rig.motors.current.is_stopped


def test_no_toy_is_lost_after_the_timeout() -> None:
    rig = Rig()
    rig.see()
    rig.run(18)  # 0.9 s
    assert rig.facing.status.outcome is None
    rig.run(3)
    assert rig.facing.status.outcome is FacingOutcome.LOST
    assert rig.motors.current.is_stopped


def test_a_frozen_result_with_a_toy_still_times_out() -> None:
    rig = Rig()
    rig.see(toy(0.52))  # centred once, then the same frame forever
    rig.run(25)
    assert rig.facing.status.outcome is FacingOutcome.LOST


def test_stale_results_offer_no_target() -> None:
    rig = Rig()
    rig.see(toy(0.3), age_s=0.6)  # older than max_age_s
    rig.run(25)
    assert rig.facing.status.outcome is FacingOutcome.LOST
    assert rig.facing.status.pulses == 0


def test_a_perception_fault_stops_the_robot_mid_turn() -> None:
    rig = Rig()
    rig.see(toy(0.3))
    rig.facing.step()
    assert not rig.motors.current.is_stopped
    rig.feed.current = PerceptionSnapshot(
        taken_s=rig.clock.monotonic(),
        max_age_s=0.5,
        fault=PerceptionFault.CAMERA_STALLED,
        fault_detail="no frame",
    )
    rig.run(1)
    assert rig.facing.status.outcome is FacingOutcome.PERCEPTION_FAILED
    assert rig.motors.current.is_stopped


def test_the_time_limit_stops_the_robot() -> None:
    rig = Rig(CONFIG.model_copy(update={"time_limit_s": 0.1}))
    rig.see(toy(0.3))
    rig.facing.step()
    rig.run(3)
    assert rig.facing.status.outcome is FacingOutcome.TIMED_OUT
    assert rig.motors.current.is_stopped


def test_a_toy_that_never_centres_uses_up_the_pulses() -> None:
    rig = Rig()
    for _ in range(400):
        rig.see(toy(0.3), age_s=0.01)  # the toy never moves in the image
        if rig.facing.step().outcome is not None:
            break
        rig.tick()
    assert rig.facing.status.outcome is FacingOutcome.TIMED_OUT
    assert rig.facing.status.pulses == CONFIG.max_pulses
    assert rig.motors.current.is_stopped


def test_cancel_stops_the_robot_and_ends_the_attempt() -> None:
    rig = Rig()
    rig.see(toy(0.3))
    rig.facing.step()
    status = rig.facing.cancel()
    assert status.outcome is FacingOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    rig.see(toy(0.2))
    rig.run(3)
    assert rig.facing.status.outcome is FacingOutcome.CANCELLED
    assert rig.facing.cancel().outcome is FacingOutcome.CANCELLED  # idempotent
    assert rig.motors.current.is_stopped
