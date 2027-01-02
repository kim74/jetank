from __future__ import annotations

import pytest

from jetank.app.find_toy import describe, find_toy
from jetank.app.line_up import LineUpOutcome, line_up
from jetank.app.standing_rig import TurningRig
from jetank.config.settings import JetankSettings
from jetank.control.drive import DriveController
from jetank.control.look_around import LookAroundOutcome, LookAroundPhase, LookAroundStatus
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.lying_toy_helpers import LyingToyWorld

SETTINGS = JetankSettings.model_validate(
    {
        "drive": {"max_speed": 1.0, "max_turn_speed": 1.0},
        "approach": {"target_x": 0.5, "top_tolerance": 0.05, "coast": 0.12},
        "reposition": {"enabled": True},
    }
)


@pytest.mark.parametrize("toy_deg", [0.0, -23.0, 35.0])
@pytest.mark.parametrize("axis_deg", [90.0, -60.0])
@pytest.mark.parametrize("dps", [25.0, 35.0])
def test_a_toy_missed_at_first_is_found_and_lined_up_with(
    toy_deg: float, axis_deg: float, dps: float
) -> None:
    """2027-01-02: a cow 20 degrees to the right was not recognised, and the robot gave up."""
    clock, motors = FakeClock(100.0), FakeMotorDriver()
    world = LyingToyWorld(
        clock, motors, axis_deg=axis_deg, dps_at_full=dps, legs_cm=10.0, delay_s=0.2
    )
    world.sees_within_deg = 15.0
    world.heading_deg = -toy_deg
    world._tracks = world._capture()
    rig = TurningRig(perception=world, drive=DriveController(motors, clock, SETTINGS.drive))
    lines: list[str] = []
    assert find_toy(rig, SETTINGS, "toy_animal", clock, clock.advance, lines.append)
    assert any("turning to" in line for line in lines) is (toy_deg != 0.0)
    world.sees_within_deg = 180.0  # closer up it is recognised everywhere
    outcome = line_up(rig, SETTINGS, "toy_animal", clock, clock.advance, lines.append)
    assert outcome is LineUpOutcome.READY, lines
    assert world.off_end_on_deg() < 50
    assert world.closest_cm > 15


def test_each_phase_is_described() -> None:
    turning = LookAroundStatus(phase=LookAroundPhase.TURNING, heading_deg=-20)
    assert describe(turning) == "no toy in view: turning to 20 deg right"
    looking = LookAroundStatus(phase=LookAroundPhase.LOOKING, heading_deg=40)
    assert describe(looking) == "looking 40 deg left"
    done = LookAroundStatus(phase=LookAroundPhase.DONE, outcome=LookAroundOutcome.NOT_FOUND)
    assert describe(done) == "toy not found (straight ahead)"
    assert describe(LookAroundStatus(phase=LookAroundPhase.DONE)) == "toy ? (straight ahead)"
