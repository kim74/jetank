from __future__ import annotations

import pytest

from jetank.config.deliver import DeliverConfig
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.drive_to_drop_off import DriveToDropOff, DropOffOutcome, DropOffPhase
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.drop_off_helpers import DropOffWorld
from tests.unit.control.lying_toy_helpers import VIEW


class Rig:
    def __init__(self, config: DeliverConfig | None = None, **world: float) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.world = DropOffWorld(self.clock, self.motors, distance_cm=120.0, **world)
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=1.0))
        self.way = DriveToDropOff(
            self.drive, self.world, self.clock, config or DeliverConfig(), VIEW
        )

    def run(self, seconds: float = 100.0) -> DropOffOutcome | None:
        for _ in range(int(seconds / 0.05)):
            self.drive.tick()
            if self.way.step().outcome is not None:
                break
            self.clock.advance(0.05)
        return self.way.status.outcome

    @property
    def standing(self) -> bool:
        return self.motors.current.left == self.motors.current.right == 0.0


@pytest.mark.parametrize("heading_deg", [0.0, 12.0, -12.0])
@pytest.mark.parametrize("delay_s", [0.0, 0.3])
def test_it_stops_in_front_of_the_marker(heading_deg: float, delay_s: float) -> None:
    rig = Rig(delay_s=delay_s)
    rig.world.heading_deg = heading_deg
    assert rig.run() is DropOffOutcome.REACHED
    assert rig.standing
    right, ahead = rig.world.toy_seen_from_robot()
    assert ahead == pytest.approx(42.0, abs=4.0)
    assert abs(right) < 6.0


def test_it_stops_when_the_marker_is_gone_and_gives_up() -> None:
    rig = Rig()
    rig.run(3.0)
    rig.world.visible = False
    rig.run(0.6)
    assert rig.way.status.phase is DropOffPhase.WAITING
    assert rig.standing
    assert rig.run() is DropOffOutcome.LOST


def test_a_short_gap_does_not_end_the_drive() -> None:
    rig = Rig()
    rig.run(3.0)
    rig.world.visible = False
    rig.run(0.7)
    rig.world.visible = True
    assert rig.run() is DropOffOutcome.REACHED


def test_a_robot_that_does_not_move_is_stalled() -> None:
    rig = Rig(cm_s_at_full=0.0, dps_at_full=0.0)
    assert rig.run(10.0) is DropOffOutcome.STALLED
    assert rig.standing


def test_the_drive_is_limited_in_time() -> None:
    assert Rig(DeliverConfig(time_limit_s=2.0)).run() is DropOffOutcome.TIMED_OUT


def test_failed_perception_and_cancel_stop_the_robot() -> None:
    rig = Rig()
    rig.run(1.0)
    assert not rig.standing
    fault = PerceptionSnapshot(taken_s=101.0, max_age_s=0.5, fault=PerceptionFault.CAMERA_FAILED)
    rig.world.snapshot = lambda: fault  # type: ignore[method-assign]
    assert rig.run() is DropOffOutcome.PERCEPTION_FAILED
    assert rig.standing
    other = Rig()
    other.run(1.0)
    assert other.way.cancel().outcome is DropOffOutcome.CANCELLED
    assert other.way.cancel().outcome is DropOffOutcome.CANCELLED
    assert other.standing
