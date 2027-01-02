"""A long toy lying end-on runs out of the picture before the jaws are at its body."""

from __future__ import annotations

import pytest

from jetank.config.settings import ApproachConfig, DriveConfig
from jetank.control.approach import ApproachToy
from jetank.control.drive import DriveController
from jetank.domain.approach import ApproachOutcome
from jetank.domain.hidden_end import HiddenEnd
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control.lying_toy_helpers import VIEW, LyingToyWorld

#: The robot's values for the lower search view (2027-01-02).
CONFIG = ApproachConfig(
    target_x=0.5, stop_top=0.3, reach_aim=0.66, reach_extra=0.2, top_tolerance=0.05, coast=0.12
)


def stop_at(
    length_cm: float,
    head_cm: float,
    axis_deg: float = 0.0,
    partly_outlined: bool = False,
    delay_s: float = 0.0,
) -> tuple[float, LyingToyWorld]:
    """Drive up to a toy 35 cm ahead; where its middle would be in the image at the stop."""
    clock, motors = FakeClock(100.0), FakeMotorDriver()
    world = LyingToyWorld(
        clock,
        motors,
        distance_cm=35.0,
        axis_deg=axis_deg,
        size_cm=(length_cm, 5.0),
        head_cm=head_cm,
        cut_off=True,
        partly_outlined=partly_outlined,
        delay_s=delay_s,
    )
    drive = DriveController(motors, clock, DriveConfig(max_speed=1.0, max_turn_speed=1.0))
    approach = ApproachToy(drive, world, clock, CONFIG, "toy_animal", HiddenEnd(VIEW))
    for _ in range(1200):
        clock.advance(0.05)
        drive.tick()
        if approach.step().outcome is not None:
            break
    assert approach.status.outcome is ApproachOutcome.REACHED
    return world.whole_middle_y(), world


@pytest.mark.parametrize("length_cm", [10.0, 13.0, 16.0])
@pytest.mark.parametrize("head_cm", [0.0, 3.0, 4.0, 5.0])
@pytest.mark.parametrize("axis_deg", [0.0, 20.0, -35.0])
def test_the_robot_stops_with_the_body_at_the_jaws(
    length_cm: float, head_cm: float, axis_deg: float
) -> None:
    """2027-01-02: a cow end-on was gripped by the neck, 5 cm too far.

    Its rump had left the picture, and the middle of the rest stayed short of the jaws.
    """
    middle_y, _ = stop_at(length_cm, head_cm, axis_deg)
    assert middle_y == pytest.approx(CONFIG.reach_aim, abs=0.06)  # 0.1 is about 2 cm


@pytest.mark.parametrize("length_cm", [13.0, 16.0])
@pytest.mark.parametrize("head_cm", [3.0, 4.0, 5.0])
@pytest.mark.parametrize("axis_deg", [0.0, 20.0, -35.0])
def test_a_toy_only_partly_outlined_close_up_does_not_mislead_the_robot(
    length_cm: float, head_cm: float, axis_deg: float
) -> None:
    """2027-01-02: the rump was missing from the outline, and the robot stopped 4-5 cm too close."""
    middle_y, _ = stop_at(length_cm, head_cm, axis_deg, partly_outlined=True)
    assert middle_y == pytest.approx(CONFIG.reach_aim, abs=0.06)


@pytest.mark.parametrize("delay_s", [0.1, 0.25, 0.35])
@pytest.mark.parametrize(("length_cm", "head_cm"), [(10.0, 0.0), (13.0, 3.0), (16.0, 5.0)])
@pytest.mark.parametrize("axis_deg", [0.0, -35.0, 60.0])
def test_the_robot_rolls_on_to_the_body_and_not_past_it(
    delay_s: float, length_cm: float, head_cm: float, axis_deg: float
) -> None:
    """2027-01-02: it rolled on 2-3 cm each time and backed off until it gave up."""
    middle_y, _ = stop_at(length_cm, head_cm, axis_deg, partly_outlined=True, delay_s=delay_s)
    assert middle_y == pytest.approx(CONFIG.reach_aim, abs=0.06)
