from __future__ import annotations

import pytest

from jetank.config.approach import ApproachConfig
from jetank.config.settings import DriveConfig
from jetank.control.approach import ApproachPhase, ApproachToy
from jetank.control.drive import DriveController
from jetank.domain.approach import ApproachOutcome
from jetank.domain.detection import BoundingBox, ImagePoint, Track
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver, FakePerceptionFeed
from tests.unit.control.approach_helpers import STRAIGHT_X, DrivingWorld

CONFIG = ApproachConfig(
    target_x=0.45,
    x_tolerance=0.05,
    stop_top=0.67,
    top_tolerance=0.02,
    cruise_speed=0.8,
    slow_speed=0.4,
    slow_from=0.2,
    blind_s=0.3,
    lost_timeout_s=1.0,
    settle_s=0.2,
    time_limit_s=20.0,
    stall_s=2.0,
    stall_move=0.01,
)
TICK_S = 0.05
#: Where the default stop_top puts the toy on the simulated camera (top edge 0.35 + 4.8 / cm).
GRASP_CM = 4.8 / (ApproachConfig().stop_top - 0.35)


def toy(center_x: float = 0.45, top: float = 0.5, track_id: int = 1, height: float = 0.4) -> Track:
    box = BoundingBox(x1=center_x - 0.04, y1=top, x2=center_x + 0.04, y2=min(1.0, top + height))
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
    def __init__(self, config: ApproachConfig = CONFIG) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=1.0))
        self.feed = FakePerceptionFeed()
        self.approach = ApproachToy(self.drive, self.feed, self.clock, config, "toy_animal")

    def see(self, *tracks: Track, age_s: float = 0.03) -> None:
        now = self.clock.monotonic()
        frame_s = now - age_s
        seen = tuple(t.model_copy(update={"last_seen_s": frame_s}) for t in tracks)
        self.feed.current = PerceptionSnapshot(
            taken_s=now, frame_s=frame_s, analysed_s=now, tracks=seen, max_age_s=0.5
        )

    def run(self, steps: int) -> None:
        for _ in range(steps):
            self.clock.advance(TICK_S)
            self.approach.step()


def test_a_toy_ahead_drives_the_robot_forward() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    status = rig.approach.step()
    assert status.phase is ApproachPhase.DRIVING
    assert rig.motors.current.left == pytest.approx(0.8)
    assert rig.motors.current.right == pytest.approx(0.8)


def test_a_toy_on_the_left_steers_left_while_driving() -> None:
    rig = Rig()
    rig.see(toy(center_x=0.35, top=0.45))
    rig.approach.step()
    assert rig.motors.current.right > rig.motors.current.left > 0.0


def test_reaching_the_zone_stops_then_judges_a_settled_frame() -> None:
    rig = Rig()
    rig.see(toy(top=0.66))
    assert rig.approach.step().phase is ApproachPhase.SETTLING
    assert rig.motors.current.is_stopped
    rig.run(2)  # the same frame, then frames from before settling: not judged
    rig.see(toy(top=0.67), age_s=0.0)
    rig.run(2)
    assert rig.approach.status.phase is ApproachPhase.SETTLING
    rig.run(3)
    rig.see(toy(top=0.67))
    rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.REACHED
    assert rig.motors.current.is_stopped


def settled(rig: Rig, track: Track) -> None:
    rig.see(toy(top=0.66))
    rig.approach.step()
    rig.run(5)
    rig.see(track)
    rig.run(1)


def test_stopping_short_drives_on() -> None:
    rig = Rig()
    settled(rig, toy(top=0.60))
    assert rig.approach.status.phase is ApproachPhase.DRIVING
    assert rig.motors.current.left > 0.0


def test_stopping_past_the_zone_without_back_offs_is_an_overshoot() -> None:
    rig = Rig(CONFIG.model_copy(update={"max_back_offs": 0}))
    settled(rig, toy(top=0.72))
    assert rig.approach.status.outcome is ApproachOutcome.OVERSHOT
    assert rig.motors.current.is_stopped


def test_stopping_past_the_zone_reverses_straight_back() -> None:
    rig = Rig()
    settled(rig, toy(top=0.72))
    status = rig.approach.status
    assert status.phase is ApproachPhase.BACKING
    assert status.back_offs == 1
    assert rig.motors.current.left == pytest.approx(-0.5)
    assert rig.motors.current.right == pytest.approx(-0.5)
    rig.run(3)  # still too close on the same frame: keeps reversing
    assert rig.motors.current.left < 0.0


def test_backing_stops_at_the_grasp_position_and_looks_again() -> None:
    rig = Rig()
    settled(rig, toy(top=0.72))
    rig.see(toy(top=0.69))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.BACKING
    rig.see(toy(top=0.67))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.SETTLING
    assert rig.motors.current.is_stopped
    rig.run(5)
    rig.see(toy(top=0.665))
    rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.REACHED


def test_backing_is_bounded_in_time() -> None:
    rig = Rig(CONFIG.model_copy(update={"back_off_s": 0.5}))
    settled(rig, toy(top=0.72))
    for _ in range(11):  # the toy keeps looking too close
        rig.see(toy(top=0.72), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.SETTLING
    assert rig.motors.current.is_stopped


def test_after_the_last_back_off_too_close_is_an_overshoot() -> None:
    rig = Rig(CONFIG.model_copy(update={"max_back_offs": 1}))
    settled(rig, toy(top=0.72))
    rig.see(toy(top=0.66))
    rig.run(1)  # backed off enough
    rig.run(5)
    rig.see(toy(top=0.71))  # coasted back in, too close again
    rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.OVERSHOT
    assert rig.approach.status.back_offs == 1
    assert rig.motors.current.is_stopped


def test_backing_blind_for_too_long_stops() -> None:
    rig = Rig()
    settled(rig, toy(top=0.72))
    rig.see()
    rig.run(7)
    assert rig.approach.status.phase is ApproachPhase.WAITING
    assert rig.motors.current.is_stopped


def test_stopping_beside_the_toy_without_back_offs_is_off_centre() -> None:
    rig = Rig(CONFIG.model_copy(update={"max_back_offs": 0}))
    settled(rig, toy(center_x=0.30, top=0.67))
    assert rig.approach.status.outcome is ApproachOutcome.OFF_CENTRE


def test_a_missed_frame_or_two_keeps_the_robot_driving() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    rig.run(4)  # 0.2 s on the same frame
    assert rig.approach.status.phase is ApproachPhase.DRIVING
    assert not rig.motors.current.is_stopped


def test_no_fresh_sighting_for_blind_s_stops_then_loses_the_toy() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    rig.see()  # the toy is gone
    rig.run(7)
    assert rig.approach.status.phase is ApproachPhase.WAITING
    assert rig.motors.current.is_stopped
    rig.run(14)
    assert rig.approach.status.outcome is ApproachOutcome.LOST


def test_the_toy_seen_again_drives_on() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    rig.see()
    rig.run(8)
    rig.see(toy(top=0.46))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.DRIVING


def test_stale_results_stop_the_robot() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    rig.see(toy(top=0.46), age_s=0.6)
    rig.run(7)
    assert rig.motors.current.is_stopped


def test_a_perception_fault_stops_the_robot_at_once() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    rig.feed.current = PerceptionSnapshot(
        taken_s=rig.clock.monotonic(),
        max_age_s=0.5,
        fault=PerceptionFault.CAMERA_STALLED,
        fault_detail="no frame",
    )
    rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.PERCEPTION_FAILED
    assert rig.motors.current.is_stopped


def test_the_time_limit_stops_the_robot() -> None:
    rig = Rig(CONFIG.model_copy(update={"time_limit_s": 1.0, "stall_move": 0.0}))
    for _ in range(30):
        rig.see(toy(top=0.45), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.TIMED_OUT
    assert rig.motors.current.is_stopped


def test_a_toy_that_does_not_come_closer_is_a_stall() -> None:
    rig = Rig()
    for _ in range(70):  # 3.5 s: under two windows of 2 s
        rig.see(toy(top=0.45), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is None
    for _ in range(20):
        rig.see(toy(top=0.45), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.STALLED
    assert rig.motors.current.is_stopped


def test_a_slowly_closing_toy_is_not_a_stall() -> None:
    rig = Rig()
    for step in range(60):
        rig.see(toy(top=0.45 + 0.0003 * step), age_s=0.0)  # 0.012 per 2 s
        rig.run(1)
    assert rig.approach.status.outcome is None


def test_the_stall_check_can_be_switched_off() -> None:
    rig = Rig(CONFIG.model_copy(update={"stall_move": 0.0}))
    for _ in range(50):
        rig.see(toy(top=0.45), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is None


def test_cancel_stops_the_robot_and_is_idempotent() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    assert rig.approach.cancel().outcome is ApproachOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert rig.approach.cancel().outcome is ApproachOutcome.CANCELLED
    assert rig.approach.step().outcome is ApproachOutcome.CANCELLED


# --- on a simulated floor ---


def approach_in(world: DrivingWorld, clock: FakeClock, config: ApproachConfig) -> ApproachOutcome:
    drive = DriveController(world.motors, clock, DriveConfig(max_speed=0.5))
    approach = ApproachToy(drive, world, clock, config, "toy_animal")
    while approach.status.outcome is None:
        clock.advance(TICK_S)
        drive.tick()
        approach.step()
    assert world.motors.current.is_stopped
    assert world.reversed_cm < 5.0  # only back over ground just driven
    outcome = approach.status.outcome
    assert outcome is not None
    return outcome


@pytest.mark.parametrize("cm_s_at_full", [20.0, 40.0])
@pytest.mark.parametrize(("distance_cm", "bearing_deg"), [(60.0, 0.0), (100.0, 8.0), (40.0, -8.0)])
def test_defaults_reach_the_grasp_position_on_the_measured_camera(
    cm_s_at_full: float, distance_cm: float, bearing_deg: float
) -> None:
    clock = FakeClock(100.0)
    world = DrivingWorld(
        clock, FakeMotorDriver(), distance_cm, bearing_deg, cm_s_at_full=cm_s_at_full
    )
    config = ApproachConfig(target_x=STRAIGHT_X)
    assert approach_in(world, clock, config) is ApproachOutcome.REACHED
    assert world.distance_cm() == pytest.approx(GRASP_CM, abs=2.0)
    assert abs(world.bearing_deg()) < 0.05 * 117.0  # within the zone's x tolerance


@pytest.mark.parametrize("bearing_deg", [0.0, 8.0, -8.0])
def test_the_toy_is_brought_to_the_jaws_beside_the_middle_of_the_view(bearing_deg: float) -> None:
    clock = FakeClock(100.0)
    # Still ~7 cm/s on average; the robot drives ~4 cm/s (tiles, 2026-12-27). Far faster, the
    # steering lags and it has to back off to aim again.
    world = DrivingWorld(clock, FakeMotorDriver(), 50.0, bearing_deg, cm_s_at_full=20.0)
    config = ApproachConfig()
    assert config.target_x != STRAIGHT_X  # the camera does not look at where the jaws close
    assert approach_in(world, clock, config) is ApproachOutcome.REACHED
    assert world.reversed_cm == 0.0
    (seen,) = world.snapshot().tracks
    assert seen.aim_x == pytest.approx(config.target_x, abs=config.x_tolerance)


def test_tracks_that_cannot_move_stop_as_stalled() -> None:
    clock = FakeClock(100.0)
    world = DrivingWorld(clock, FakeMotorDriver(), 60.0, dead_power=0.6)
    outcome = approach_in(world, clock, ApproachConfig(target_x=STRAIGHT_X))
    assert outcome is ApproachOutcome.STALLED
    assert world.driven_cm == 0.0


def test_a_robot_that_coasts_past_the_zone_backs_off_into_it() -> None:
    # Fast enough to stop ~2 cm too close, as on carpet on 2026-12-06.
    clock = FakeClock(100.0)
    world = DrivingWorld(clock, FakeMotorDriver(), 60.0, 0.0, cm_s_at_full=120.0)
    config = ApproachConfig(target_x=STRAIGHT_X, slow_speed=0.8)
    assert approach_in(world, clock, config) is ApproachOutcome.REACHED
    assert world.distance_cm() == pytest.approx(GRASP_CM, abs=1.5)
    assert world.reversed_cm > 0.0


def test_jitter_does_not_stall_a_slowly_closing_toy() -> None:
    # Run 2 on carpet, 2026-12-06: ~1.8 cm/s at ~60 cm moves the top edge ~0.0024 per second,
    # under the detection's jitter of about +-0.01 from frame to frame.
    rig = Rig(CONFIG.model_copy(update={"stall_move": 0.005, "stall_s": 3.0}))
    jitter = (0.0, 0.009, -0.008, 0.004, -0.009, 0.007, -0.003)
    for step in range(200):  # 10 s, a frame every step
        top = 0.43 + 0.0024 * step * TICK_S + jitter[step % len(jitter)]
        rig.see(toy(top=top), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is None


def test_one_slow_window_alone_is_not_a_stall() -> None:
    rig = Rig()
    for step in range(120):  # 2 s standing still, then 4 s closing
        top = 0.45 if step < 40 else 0.45 + 0.01 * (step - 40) * TICK_S
        rig.see(toy(top=top), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is None


def test_a_toy_the_tracker_only_remembers_does_not_keep_the_robot_driving() -> None:
    rig = Rig()
    rig.see(toy(top=0.45))
    rig.approach.step()
    remembered = rig.feed.current.tracks
    for _ in range(7):  # new frames without the toy, which the tracker still holds
        rig.see()
        rig.feed.current = rig.feed.current.model_copy(update={"tracks": remembered})
        rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.WAITING
    assert rig.motors.current.is_stopped


def test_a_toy_lying_across_is_approached_closer() -> None:
    rig = Rig()
    settled(rig, toy(top=0.66).model_copy(update={"aim": ImagePoint(x=0.45, y=0.76)}))
    assert rig.approach.status.phase is ApproachPhase.DRIVING
    rig.see(toy(top=0.73).model_copy(update={"aim": ImagePoint(x=0.45, y=0.87)}))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.SETTLING


def test_stopping_beside_the_toy_backs_off_and_steers_in_again() -> None:
    rig = Rig()
    settled(rig, toy(center_x=0.36, top=0.67))
    assert rig.approach.status.phase is ApproachPhase.BACKING
    assert rig.motors.current.left == rig.motors.current.right < 0.0
    rig.see(toy(center_x=0.37, top=0.65))  # not yet enough room to steer
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.BACKING
    rig.see(toy(center_x=0.38, top=0.60))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.SETTLING
    rig.run(5)
    rig.see(toy(center_x=0.38, top=0.60))
    rig.run(1)
    assert rig.approach.status.phase is ApproachPhase.DRIVING
    assert rig.motors.current.right > rig.motors.current.left  # toward the toy on the left


def test_re_aiming_is_bounded() -> None:
    rig = Rig(CONFIG.model_copy(update={"back_off_s": 0.3}))
    for _ in range(200):  # the toy stays beside the grasp position whatever the robot does
        rig.see(toy(center_x=0.36, top=0.67), age_s=0.0)
        rig.run(1)
    assert rig.approach.status.outcome is ApproachOutcome.OFF_CENTRE
    assert rig.approach.status.back_offs == CONFIG.max_back_offs
    assert rig.motors.current.is_stopped
