from __future__ import annotations

import pytest

from jetank.config.facing import FacingConfig
from jetank.config.look_around import LookAroundConfig
from jetank.config.settings import DriveConfig
from jetank.control.drive import DriveController
from jetank.control.look_around import LookAround, LookAroundOutcome
from jetank.domain.look_around import look_headings
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.lying_toy_helpers import LyingToyWorld

TICK_S = 0.05


class Rig:
    """The toy is ``toy_deg`` to the left of where the robot looks at the start."""

    def __init__(self, toy_deg: float, config: LookAroundConfig | None = None) -> None:
        self.clock, self.motors = FakeClock(100.0), FakeMotorDriver()
        self.drive = DriveController(
            self.motors, self.clock, DriveConfig(max_speed=1.0, max_turn_speed=1.0)
        )
        self.world = LyingToyWorld(self.clock, self.motors, sees_within_deg=12.0)
        self.start_deg = self.world.heading_deg = -toy_deg
        self.world._tracks = self.world._capture()
        self.farthest_deg = [0.0, 0.0]
        self.look = LookAround(
            self.drive,
            self.world,
            self.clock,
            config or LookAroundConfig(),
            FacingConfig(),
            "toy_animal",
        )

    @property
    def turned_deg(self) -> float:
        return self.world.heading_deg - self.start_deg

    def run(self, max_s: float = 120.0) -> LookAroundOutcome | None:
        for _ in range(int(max_s / TICK_S)):
            self.clock.advance(TICK_S)
            self.drive.tick()
            outcome = self.look.step().outcome
            low, high = self.farthest_deg
            self.farthest_deg = [min(low, self.turned_deg), max(high, self.turned_deg)]
            if outcome is not None:
                return outcome
        return None


def test_the_robot_looks_ahead_then_right_then_left() -> None:
    assert look_headings(LookAroundConfig()) == (0, -20, -40, 20, 40)
    assert look_headings(LookAroundConfig(max_deg=0)) == (0,)
    assert look_headings(LookAroundConfig(max_deg=30)) == (0, -20, 20)


def test_all_the_way_round_it_turns_one_way() -> None:
    assert look_headings(LookAroundConfig(max_deg=180, step_deg=90)) == (0, -90, -180, -270)


def test_a_toy_in_view_is_found_without_turning() -> None:
    rig = Rig(toy_deg=5.0)
    assert rig.run() is LookAroundOutcome.FOUND
    assert rig.farthest_deg == [0.0, 0.0]


@pytest.mark.parametrize("toy_deg", [-45.0, -20.0, 25.0, 40.0])
def test_a_toy_beside_the_view_is_found_by_turning(toy_deg: float) -> None:
    rig = Rig(toy_deg)
    assert rig.run() is LookAroundOutcome.FOUND
    assert rig.turned_deg == pytest.approx(toy_deg, abs=13)
    assert rig.motors.current.is_stopped


def test_without_a_toy_it_ends_where_it_started_and_within_the_limit() -> None:
    rig = Rig(toy_deg=150.0)
    assert rig.run() is LookAroundOutcome.NOT_FOUND
    assert rig.turned_deg == pytest.approx(0.0, abs=5)
    assert -45 < rig.farthest_deg[0] < -35
    assert 35 < rig.farthest_deg[1] < 45
    assert rig.motors.current.is_stopped
    assert rig.world.driven_cm == 0.0


def test_all_the_way_round_it_finds_a_toy_behind_it() -> None:
    rig = Rig(toy_deg=170.0, config=LookAroundConfig(max_deg=180))
    assert rig.run() is LookAroundOutcome.FOUND


def test_all_the_way_round_it_ends_after_one_turn() -> None:
    rig = Rig(toy_deg=0.0, config=LookAroundConfig(max_deg=180))
    rig.world.visible = False
    rig.world._tracks = ()
    assert rig.run() is LookAroundOutcome.NOT_FOUND
    assert rig.turned_deg == pytest.approx(-360.0, abs=20)


def test_limited_to_looking_ahead_it_never_turns() -> None:
    rig = Rig(toy_deg=30.0, config=LookAroundConfig(max_deg=0))
    assert rig.run() is LookAroundOutcome.NOT_FOUND
    assert rig.farthest_deg == [0.0, 0.0]


def test_a_camera_failure_stops_the_robot_while_turning(monkeypatch: pytest.MonkeyPatch) -> None:
    rig = Rig(toy_deg=150.0)
    rig.run(max_s=1.5)
    assert not rig.motors.current.is_stopped
    broken = PerceptionSnapshot(
        taken_s=rig.clock.monotonic(), max_age_s=0.5, fault=PerceptionFault.STOPPED
    )
    monkeypatch.setattr(rig.world, "snapshot", lambda: broken)
    assert rig.run() is LookAroundOutcome.PERCEPTION_FAILED
    assert rig.motors.current.is_stopped


def test_cancel_stops_the_robot_and_is_idempotent() -> None:
    rig = Rig(toy_deg=150.0)
    rig.run(max_s=1.5)
    assert rig.look.cancel().outcome is LookAroundOutcome.CANCELLED
    assert rig.motors.current.is_stopped
    assert rig.look.cancel().outcome is LookAroundOutcome.CANCELLED
    assert rig.look.step().outcome is LookAroundOutcome.CANCELLED
