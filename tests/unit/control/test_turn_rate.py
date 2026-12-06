from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from jetank.config.facing import TurnCalibrationConfig
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.turn_rate import (
    CalibrationOutcome,
    CalibrationPhase,
    CalibrationStatus,
    TurnRateCalibration,
)
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.domain.turn_rate import TurnDirection
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakePerceptionFeed
from tests.unit.control.turning_helpers import SpinningWorld

if TYPE_CHECKING:
    from jetank.interfaces.perception_feed import PerceptionFeed

CONFIG = TurnCalibrationConfig(time_limit_s=30.0)
TURN_SPEED = 0.5
TICK_S = 0.05
TARGET_X = 0.45


class Rig:
    def __init__(self, max_speed: float = 1.0) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=max_speed))

    def calibrate(
        self,
        feed: PerceptionFeed,
        direction: TurnDirection = TurnDirection.LEFT,
        config: TurnCalibrationConfig = CONFIG,
        turn_speed: float = TURN_SPEED,
    ) -> TurnRateCalibration:
        return TurnRateCalibration(
            self.drive,
            feed,
            self.clock,
            config,
            TARGET_X,
            "toy_animal",
            direction,
            turn_speed=turn_speed,
        )

    def run(self, calibration: TurnRateCalibration, max_steps: int = 2000) -> CalibrationStatus:
        for _ in range(max_steps):
            self.clock.advance(TICK_S)
            self.drive.tick()
            status = calibration.step()
            assert self.motors.current.is_stopped == (status.phase is CalibrationPhase.DONE)
            if status.outcome is not None:
                return status
        raise AssertionError("calibration did not end")


@pytest.mark.parametrize("direction", list(TurnDirection))
@pytest.mark.parametrize("bearing_deg", [-30.0, 2.0, 10.0, 40.0])
def test_measures_one_full_turn(direction: TurnDirection, bearing_deg: float) -> None:
    rig = Rig()
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=200.0, toy_bearing_deg=bearing_deg)
    status = rig.run(rig.calibrate(world, direction))
    assert status.outcome is CalibrationOutcome.MEASURED
    # 0.5 track power at 200 deg/s at full power: 100 deg/s, so 3.6 s per turn.
    assert status.period_s == pytest.approx(3.6, abs=0.01)
    assert world.heading_deg * direction.sign > 360.0


def test_the_drive_speed_limit_slows_the_turn() -> None:
    rig = Rig(max_speed=0.5)
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=200.0)
    status = rig.run(rig.calibrate(world))
    assert status.period_s == pytest.approx(7.2, abs=0.02)


def test_a_crossing_during_spin_up_does_not_start_the_timing() -> None:
    rig = Rig()
    # The toy is just left of the target: a left turn moves it across almost at once.
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=200.0, toy_bearing_deg=6.0)
    calibration = rig.calibrate(world)
    for _ in range(int(CONFIG.spin_up_s / TICK_S)):
        rig.clock.advance(TICK_S)
        assert calibration.step().phase is CalibrationPhase.SEARCHING
    status = rig.run(calibration)
    assert status.period_s == pytest.approx(3.6, abs=0.01)
    assert world.heading_deg > 2 * 360.0  # needed a second round to start timing


class StalledFeed:
    """A robot that does not turn: the toy hops back and forth across the target (detection
    jitter), and every ``dropout_every`` frames it is missed once."""

    def __init__(self, clock: FakeClock, dropout_every: int = 0) -> None:
        self.clock = clock
        self.dropout_every = dropout_every
        self.frames = 0

    def snapshot(self) -> PerceptionSnapshot:
        self.frames += 1
        now = self.clock.monotonic()
        missed = self.dropout_every and self.frames % self.dropout_every == 0
        x = 0.40 if self.frames % 2 else 0.50
        tracks = () if missed else (toy_at(x),)
        return PerceptionSnapshot(
            taken_s=now, frame_s=now, analysed_s=now, tracks=tracks, max_age_s=0.5
        )


def toy_at(x: float) -> Track:
    return Track(
        track_id=1,
        label="toy_animal",
        box=BoundingBox(x1=x - 0.02, y1=0.5, x2=x + 0.02, y2=0.6),
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
    )


@pytest.mark.parametrize("dropout_every", [0, 5])
def test_jitter_while_stalled_is_never_taken_for_a_full_turn(dropout_every: int) -> None:
    rig = Rig()
    status = rig.run(rig.calibrate(StalledFeed(rig.clock, dropout_every)))
    assert status.outcome is CalibrationOutcome.TIMED_OUT
    assert status.period_s is None


def test_without_a_toy_it_gives_up_at_the_time_limit() -> None:
    rig = Rig()
    feed = FakePerceptionFeed()
    status = rig.run(rig.calibrate(feed))
    assert status.outcome is CalibrationOutcome.TIMED_OUT
    assert rig.clock.monotonic() - 100.0 == pytest.approx(CONFIG.time_limit_s, abs=TICK_S + 1e-9)


def test_a_perception_fault_stops_the_robot() -> None:
    rig = Rig()
    feed = FakePerceptionFeed()
    calibration = rig.calibrate(feed)
    assert not rig.motors.current.is_stopped
    feed.current = PerceptionSnapshot(
        taken_s=100.0, max_age_s=0.5, fault=PerceptionFault.CAMERA_FAILED, fault_detail="x"
    )
    status = rig.run(calibration)
    assert status.outcome is CalibrationOutcome.PERCEPTION_FAILED


def test_cancel_stops_the_robot_and_is_idempotent() -> None:
    rig = Rig()
    calibration = rig.calibrate(FakePerceptionFeed())
    assert not rig.motors.current.is_stopped
    assert calibration.cancel().outcome is CalibrationOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert calibration.cancel().outcome is CalibrationOutcome.CANCELLED
    assert calibration.step().outcome is CalibrationOutcome.CANCELLED


def test_each_step_feeds_the_watchdog() -> None:
    rig = Rig()
    calibration = rig.calibrate(FakePerceptionFeed())
    for _ in range(40):  # 2 s, four times the watchdog timeout
        rig.clock.advance(TICK_S)
        assert not rig.drive.tick()
        calibration.step()
    assert not rig.motors.current.is_stopped


def test_turns_the_requested_way() -> None:
    for direction in TurnDirection:
        rig = Rig()
        rig.calibrate(FakePerceptionFeed(), direction)
        speeds = rig.motors.current
        assert (speeds.right - speeds.left) * direction.sign > 0


def test_defaults_measure_both_ways_at_the_slowest_rate_seen() -> None:
    """Regression, 2026-12-06 on hard floor with the cable: 31 s per turn at track power 0.3.

    The right turn starts with the toy just past the centre, so its first pass falls in the
    spin-up and is ignored: it needs about two turns, which the time limit must allow.
    """
    rig = Rig(max_speed=0.5)
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=11.6 / 0.3, toy_bearing_deg=-20.0)
    config = TurnCalibrationConfig()
    for direction in TurnDirection:
        status = rig.run(rig.calibrate(world, direction, config, 0.6), max_steps=10_000)
        assert status.outcome is CalibrationOutcome.MEASURED, direction
        assert status.period_s == pytest.approx(31.0, rel=0.01)


def test_a_robot_stuck_in_the_carpet_stops_as_stalled() -> None:
    rig = Rig(max_speed=0.5)
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=0.0, toy_bearing_deg=10.0)
    status = rig.run(rig.calibrate(world))
    assert status.outcome is CalibrationOutcome.STALLED
    elapsed_s = rig.clock.monotonic() - 100.0
    assert elapsed_s == pytest.approx(CONFIG.spin_up_s + CONFIG.stall_s, abs=0.2)


class NearlyStillFeed:
    """A stuck robot whose toy detection jitters by +-0.01."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.frames = 0

    def snapshot(self) -> PerceptionSnapshot:
        self.frames += 1
        now = self.clock.monotonic()
        x = 0.30 + (0.01 if self.frames % 2 else -0.01)
        return PerceptionSnapshot(
            taken_s=now, frame_s=now, analysed_s=now, tracks=(toy_at(x),), max_age_s=0.5
        )


def test_small_jitter_does_not_hide_a_stall() -> None:
    rig = Rig()
    status = rig.run(rig.calibrate(NearlyStillFeed(rig.clock)))
    assert status.outcome is CalibrationOutcome.STALLED


def test_a_slow_but_turning_robot_is_not_stalled() -> None:
    rig = Rig(max_speed=0.5)
    # 2 deg/s: the toy moves 0.04 of the image in 2 s, more than stall_move.
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=2.0 / 0.25, toy_bearing_deg=40.0)
    status = rig.run(rig.calibrate(world), max_steps=10_000)
    assert status.outcome is CalibrationOutcome.TIMED_OUT  # too slow for a turn, but moving


def test_a_toy_out_of_view_cannot_show_a_stall() -> None:
    """Known gap: stuck facing away from the toy, only the time limit stops the robot."""
    rig = Rig()
    status = rig.run(rig.calibrate(FakePerceptionFeed()))
    assert status.outcome is CalibrationOutcome.TIMED_OUT


@pytest.mark.parametrize("direction", list(TurnDirection))
def test_an_arc_measures_the_turn_and_never_reverses_a_track(direction: TurnDirection) -> None:
    rig = Rig()
    world = SpinningWorld(rig.clock, rig.motors, dps_at_full=200.0)
    calibration = TurnRateCalibration(
        rig.drive,
        world,
        rig.clock,
        CONFIG,
        TARGET_X,
        "toy_animal",
        direction,
        turn_speed=TURN_SPEED,
        forward=0.5,
    )
    speeds = rig.motors.current
    assert min(speeds.left, speeds.right) == pytest.approx(0.0)  # pivot on the inner track
    assert (speeds.right - speeds.left) * direction.sign > 0
    status = rig.run(calibration)
    assert status.outcome is CalibrationOutcome.MEASURED
    # Turn part: (right - left) / 2 = 0.5 of full power at 200 deg/s: 100 deg/s.
    assert status.period_s == pytest.approx(3.6, abs=0.01)
