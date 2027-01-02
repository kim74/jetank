from __future__ import annotations

import math

import pytest

from jetank.config.facing import FacingConfig
from jetank.config.reposition import RepositionConfig
from jetank.config.settings import DriveConfig
from jetank.control.detour import DetourOutcome, DetourPhase, DriveDetour
from jetank.control.drive import DriveController
from jetank.control.look_at_lie import LookAtLie, LookOutcome
from jetank.domain.detour import Detour
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.lying_toy_helpers import LyingToyWorld

TICK_S = 0.05
DETOUR = Detour(turn_out_deg=-47.0, drive_cm=41.0, turn_back_deg=137.0)


class Rig:
    def __init__(self, config: RepositionConfig | None = None, dps: float = 25.0) -> None:
        self.clock = FakeClock(100.0)
        self.motors = FakeMotorDriver()
        self.drive = DriveController(self.motors, self.clock, DriveConfig(max_speed=1.0))
        self.world = LyingToyWorld(self.clock, self.motors, distance_cm=18.0, dps_at_full=dps)
        self.config = config or RepositionConfig()
        self.detour = DriveDetour(
            self.drive, self.world, self.clock, self.config, FacingConfig(), DETOUR, "toy_animal"
        )

    def run(self, max_s: float = 120.0) -> DetourOutcome | None:
        for _ in range(int(max_s / TICK_S)):
            self.clock.advance(TICK_S)
            self.drive.tick()
            if (outcome := self.detour.step().outcome) is not None:
                return outcome
        return None


def broken(rig: Rig) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        taken_s=rig.clock.monotonic(), max_age_s=0.5, fault=PerceptionFault.STOPPED
    )


@pytest.mark.parametrize("dps", [18.0, 25.0, 33.0])
def test_the_toy_is_found_again_from_its_end_whatever_the_floor(dps: float) -> None:
    rig = Rig(dps=dps)
    assert rig.run() is DetourOutcome.TOY_IN_VIEW
    assert rig.motors.current.is_stopped
    assert rig.world.off_end_on_deg() < 40
    assert rig.world.closest_cm > 15


@pytest.mark.parametrize("dps", [18.0, 25.0, 33.0])
def test_the_direction_to_the_toy_after_a_detour_is_known_whatever_the_floor(dps: float) -> None:
    rig = Rig(dps=dps)
    assert rig.run() is DetourOutcome.TOY_IN_VIEW
    dx, dy = rig.world.toy[0] - rig.world.x, rig.world.toy[1] - rig.world.y
    found_deg = rig.detour.status.toy_bearing_deg
    assert found_deg == pytest.approx(-math.degrees(math.atan2(dx, dy)), abs=8)


def test_a_robot_that_cannot_turn_does_not_drive_at_the_toy() -> None:
    rig = Rig(dps=5.0)
    assert rig.run() is DetourOutcome.NOT_TURNED
    assert rig.motors.current.is_stopped
    assert rig.world.driven_cm == 0.0


def test_without_a_toy_in_view_the_detour_does_not_start() -> None:
    rig = Rig()
    rig.world.visible = False
    rig.clock.advance(1.0)
    rig.world.snapshot()
    assert rig.run() is DetourOutcome.TOY_LOST
    assert rig.world.heading_deg == 0.0


def test_a_toy_that_is_gone_ends_the_search_and_stops_the_robot() -> None:
    rig = Rig()
    rig.run(max_s=5.0)
    assert rig.detour.status.phase is DetourPhase.DRIVING
    rig.world.visible = False
    assert rig.run() is DetourOutcome.TOY_LOST
    assert rig.motors.current.is_stopped
    planned = DETOUR.turn_out_deg + DETOUR.turn_back_deg
    assert rig.world.heading_deg < planned + rig.config.search_extra_deg + 10


def test_the_time_limit_stops_the_robot() -> None:
    rig = Rig(RepositionConfig(time_limit_s=3.0))
    assert rig.run() is DetourOutcome.TIMED_OUT
    assert rig.motors.current.is_stopped


def test_a_camera_failure_stops_the_robot() -> None:
    rig = Rig()
    rig.run(max_s=5.0)
    assert rig.detour.status.phase is DetourPhase.DRIVING
    rig.world.snapshot = lambda: broken(rig)  # type: ignore[method-assign]
    assert rig.run() is DetourOutcome.PERCEPTION_FAILED
    assert rig.motors.current.is_stopped


def test_cancel_stops_the_robot_and_is_idempotent() -> None:
    rig = Rig()
    rig.run(max_s=0.5)
    assert not rig.motors.current.is_stopped
    assert rig.detour.cancel().outcome is DetourOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert rig.detour.cancel().outcome is DetourOutcome.CANCELLED
    assert rig.detour.step().outcome is DetourOutcome.CANCELLED


def look(rig: Rig, max_s: float = 10.0) -> LookAtLie:
    behaviour = LookAtLie(rig.drive, rig.world, rig.clock, rig.config, "toy_animal")
    for _ in range(int(max_s / TICK_S)):
        rig.clock.advance(TICK_S)
        if behaviour.step().outcome is not None:
            break
    return behaviour


def test_looking_tells_how_the_toy_lies_without_moving() -> None:
    rig = Rig()
    status = look(rig).status
    assert status.outcome is LookOutcome.SEEN
    assert status.lie is not None
    assert status.lie.off_deg > 80
    assert rig.world.driven_cm == 0.0


def test_looking_at_nothing_or_with_a_broken_camera_ends() -> None:
    rig = Rig()
    rig.world.visible = False
    rig.clock.advance(1.0)
    rig.world.snapshot()
    assert look(rig).status.outcome is LookOutcome.NOT_SEEN
    rig.world.snapshot = lambda: broken(rig)  # type: ignore[method-assign]
    assert look(rig).status.outcome is LookOutcome.PERCEPTION_FAILED


def test_a_cancelled_look_stays_cancelled() -> None:
    rig = Rig()
    behaviour = LookAtLie(rig.drive, rig.world, rig.clock, rig.config, "toy_animal")
    assert behaviour.cancel().outcome is LookOutcome.CANCELLED
    assert behaviour.cancel().outcome is LookOutcome.CANCELLED
    assert behaviour.step().outcome is LookOutcome.CANCELLED
