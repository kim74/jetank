from __future__ import annotations

from jetank.config.settings import DriveConfig
from jetank.control.back_off import BackOff, BackOffOutcome
from jetank.control.drive import DriveController
from jetank.domain.perception import PerceptionFault
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.test_grasp import Camera


class Rig:
    def __init__(self) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.camera = Camera(self.clock)
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=0.5))
        self.back_off = BackOff(self.drive, self.camera, self.clock, speed=0.5, duration_s=1.0)


def test_reverses_straight_back_for_the_duration_then_stops() -> None:
    rig = Rig()
    started = rig.clock.monotonic()
    while rig.back_off.step().outcome is None:
        assert rig.motors.current.left == rig.motors.current.right == -0.25
        rig.clock.advance(0.05)
        assert not rig.drive.tick()  # the watchdog stays fed
        assert rig.clock.monotonic() - started < 1.2
    assert rig.back_off.status.outcome is BackOffOutcome.BACKED_OFF
    assert rig.clock.monotonic() - started >= 1.0
    assert rig.motors.current.is_stopped


def test_a_perception_failure_stops_the_robot() -> None:
    rig = Rig()
    rig.back_off.step()
    rig.camera.fault = PerceptionFault.STOPPED
    assert rig.back_off.step().outcome is BackOffOutcome.PERCEPTION_FAILED
    assert rig.motors.current.is_stopped


def test_cancel_stops_the_robot_and_stays_cancelled() -> None:
    rig = Rig()
    rig.back_off.step()
    assert rig.back_off.cancel().outcome is BackOffOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert rig.back_off.step().outcome is BackOffOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert rig.back_off.cancel().outcome is BackOffOutcome.CANCELLED
