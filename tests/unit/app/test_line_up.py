from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from jetank.app.line_up import LineUpOutcome, line_up
from jetank.app.standing_rig import TurningRig
from jetank.config.settings import JetankSettings
from jetank.control.drive import DriveController
from jetank.domain.lie import Look, merge_looks
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from tests.unit.control import lying_toy_helpers
from tests.unit.control.lying_toy_helpers import LyingToyWorld, shape_of

if TYPE_CHECKING:
    from jetank.domain.detection import BodyShape
    from jetank.domain.lie import ToyLie


def run(
    axis_deg: float,
    dps: float = 25.0,
    cps: float = 8.4,
    legs_cm: float = 0.0,
    arc_share: float = 1.0,
    delay_s: float = 0.0,
    **reposition: float,
) -> tuple[LineUpOutcome, LyingToyWorld, list[str]]:
    settings = JetankSettings.model_validate(
        {
            "drive": {"max_speed": 1.0, "max_turn_speed": 1.0},
            "approach": {"target_x": 0.5, "top_tolerance": 0.05, "coast": 0.12},
            "reposition": {"enabled": True, **reposition},
        }
    )
    clock, motors = FakeClock(100.0), FakeMotorDriver()
    world = LyingToyWorld(
        clock,
        motors,
        axis_deg=axis_deg,
        dps_at_full=dps,
        cm_s_at_full=cps,
        legs_cm=legs_cm,
        arc_share=arc_share,
        delay_s=delay_s,
    )
    rig = TurningRig(perception=world, drive=DriveController(motors, clock, settings.drive))
    lines: list[str] = []
    outcome = line_up(rig, settings, "toy_animal", clock, clock.advance, lines.append)
    assert motors.current.is_stopped
    return outcome, world, lines


def test_a_toy_lying_end_on_needs_no_detour() -> None:
    outcome, world, lines = run(axis_deg=10.0)
    assert outcome is LineUpOutcome.READY
    assert world.driven_cm < 45
    assert not any("driving round" in line for line in lines)


@pytest.mark.parametrize("axis_deg", [90.0, 65.0, -70.0])
@pytest.mark.parametrize(("dps", "cps"), [(25.0, 8.4), (35.0, 6.0), (19.0, 10.5)])
def test_a_toy_lying_across_is_driven_round_to_its_end(
    axis_deg: float, dps: float, cps: float
) -> None:
    """Also where the robot turns and drives a quarter or more off the configured rates."""
    outcome, world, lines = run(axis_deg, dps, cps)
    assert outcome is LineUpOutcome.READY, lines
    assert world.off_end_on_deg() < 55
    assert world.closest_cm > 15


@pytest.mark.parametrize("axis_deg", [90.0, 60.0, -70.0])
@pytest.mark.parametrize("dps", [19.0, 25.0, 35.0])
def test_spread_legs_do_not_hide_that_the_robot_is_at_the_end(axis_deg: float, dps: float) -> None:
    """2027-01-02: a cow was 15-30 degrees from end-on, but its legs made it look 52."""
    outcome, world, lines = run(axis_deg, dps, legs_cm=10.0)
    assert outcome is LineUpOutcome.READY, lines
    assert world.off_end_on_deg() < 50
    assert world.closest_cm > 15
    assert any("this look alone" in line for line in lines)


@pytest.mark.parametrize("axis_deg", [90.0, -70.0])
@pytest.mark.parametrize("dps", [19.0, 25.0, 35.0])
def test_the_heading_at_the_second_look_is_right_even_if_steering_hardly_turns(
    monkeypatch: pytest.MonkeyPatch, axis_deg: float, dps: float
) -> None:
    """2027-01-02: counted from the track power the robot had turned 122 degrees, really 84."""
    seen: list[Look] = []

    def spy(looks: list[Look]) -> ToyLie:
        seen[:] = looks
        return merge_looks(looks)

    monkeypatch.setattr("jetank.app.line_up.merge_looks", spy)
    _, world, lines = run(axis_deg, dps, arc_share=0.3)
    assert len(seen) == 2, lines
    turned = seen[1].heading_deg - seen[0].heading_deg
    assert turned == pytest.approx(world.heading_deg, abs=10)


@pytest.mark.parametrize("axis_deg", [90.0, -70.0, 20.0])
@pytest.mark.parametrize("delay_s", [0.15, 0.3])
def test_old_frames_and_rolling_on_do_not_keep_it_from_lining_up(
    axis_deg: float, delay_s: float
) -> None:
    outcome, world, lines = run(axis_deg, legs_cm=10.0, delay_s=delay_s)
    assert outcome is LineUpOutcome.READY, lines
    assert world.off_end_on_deg() < 50
    assert world.closest_cm > 15


def test_a_robot_that_loses_the_toy_from_the_start_fails() -> None:
    settings = JetankSettings()
    clock, motors = FakeClock(100.0), FakeMotorDriver()
    world = LyingToyWorld(clock, motors)
    world.visible = False
    world._tracks = ()
    rig = TurningRig(perception=world, drive=DriveController(motors, clock, settings.drive))
    outcome = line_up(rig, settings, "toy_animal", clock, clock.advance, lambda _: None)
    assert outcome is LineUpOutcome.FAILED
    assert world.driven_cm == 0.0


def test_without_detours_a_toy_across_is_left_alone() -> None:
    outcome, world, _ = run(axis_deg=90.0, max_detours=0)
    assert outcome is LineUpOutcome.STILL_ACROSS
    assert world.driven_cm < 45


def test_a_toy_seen_only_as_a_rectangle_is_grasped_without_a_detour(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boxed(*args: float | tuple[float, float]) -> BodyShape:
        return shape_of(*args).model_copy(update={"rectangle": True})  # type: ignore[arg-type]

    monkeypatch.setattr(lying_toy_helpers, "shape_of", boxed)
    outcome, _, lines = run(axis_deg=90.0)
    assert outcome is LineUpOutcome.READY
    assert not any("driving round" in line for line in lines)
    assert any("unclear" in line for line in lines)


def test_without_room_the_toy_is_left_alone() -> None:
    outcome, _, lines = run(axis_deg=90.0, clearance_cm=29.5)
    assert outcome is LineUpOutcome.STILL_ACROSS
    assert any("no way round" in line for line in lines)


def test_a_toy_not_found_again_fails() -> None:
    outcome, _, lines = run(axis_deg=90.0, time_limit_s=2.0)
    assert outcome is LineUpOutcome.FAILED
    assert "detour ended timed_out" in lines
