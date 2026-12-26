from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.approach import ApproachConfig
from jetank.domain.approach import (
    ApproachOutcome,
    close_enough,
    drive_toward,
    grasp_top,
    judge_stop,
    line_slope,
    remaining,
    top_of,
    x_offset,
)
from jetank.domain.detection import BoundingBox, ImagePoint, Track

CONFIG = ApproachConfig(
    target_x=0.45,
    x_tolerance=0.05,
    stop_top=0.67,
    top_tolerance=0.02,
    cruise_speed=0.8,
    slow_speed=0.4,
    slow_from=0.2,
    steer_gain=2.0,
    max_steer=0.3,
)


def toy(center_x: float = 0.45, top: float = 0.5, height: float = 0.4) -> Track:
    box = BoundingBox(x1=center_x - 0.04, y1=top, x2=center_x + 0.04, y2=min(1.0, top + height))
    return Track(
        track_id=1,
        label="toy_animal",
        box=box,
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
    )


def test_the_distance_cue_is_the_top_edge() -> None:
    assert top_of(toy(top=0.6)) == pytest.approx(0.6)
    assert remaining(toy(top=0.6), CONFIG) == pytest.approx(0.07)


def test_a_toy_left_of_the_target_has_a_positive_offset() -> None:
    assert x_offset(toy(center_x=0.35), CONFIG) == pytest.approx(0.1)
    assert x_offset(toy(center_x=0.55), CONFIG) == pytest.approx(-0.1)


def test_far_away_drives_at_cruise_speed_straight_on() -> None:
    command = drive_toward(toy(top=0.45), CONFIG)
    assert command.linear == pytest.approx(0.8)
    assert command.angular == pytest.approx(0.0)


def test_the_speed_falls_to_slow_near_the_grasp_zone() -> None:
    assert drive_toward(toy(top=0.57), CONFIG).linear == pytest.approx(0.6)  # halfway
    assert drive_toward(toy(top=0.66), CONFIG).linear == pytest.approx(0.42)
    assert drive_toward(toy(top=0.70), CONFIG).linear == pytest.approx(0.4)  # never below slow


def test_without_a_slow_down_stretch_it_drives_at_cruise_speed() -> None:
    config = CONFIG.model_copy(update={"slow_from": 0.0})
    assert drive_toward(toy(top=0.66), config).linear == pytest.approx(0.8)


def test_steering_turns_toward_the_toy_and_is_capped() -> None:
    assert drive_toward(toy(center_x=0.40), CONFIG).angular == pytest.approx(0.1)  # left
    assert drive_toward(toy(center_x=0.50), CONFIG).angular == pytest.approx(-0.1)  # right
    assert drive_toward(toy(center_x=0.10), CONFIG).angular == pytest.approx(0.3)
    assert drive_toward(toy(center_x=0.90), CONFIG).angular == pytest.approx(-0.3)


@given(
    center_x=st.floats(min_value=0.05, max_value=0.95),
    top=st.floats(min_value=0.0, max_value=0.8),
)
def test_commands_stay_within_the_configured_speeds(center_x: float, top: float) -> None:
    command = drive_toward(toy(center_x=center_x, top=top), CONFIG)
    assert CONFIG.slow_speed - 1e-9 <= command.linear <= CONFIG.cruise_speed + 1e-9
    assert abs(command.angular) <= CONFIG.max_steer + 1e-9


def test_close_enough_from_the_near_side_of_the_zone() -> None:
    assert not close_enough(toy(top=0.64), CONFIG)
    assert close_enough(toy(top=0.651), CONFIG)
    assert close_enough(toy(top=0.75), CONFIG)


@pytest.mark.parametrize(
    ("center_x", "top", "expected"),
    [
        (0.45, 0.60, None),
        (0.45, 0.66, ApproachOutcome.REACHED),
        (0.48, 0.68, ApproachOutcome.REACHED),
        (0.45, 0.70, ApproachOutcome.OVERSHOT),
        (0.30, 0.67, ApproachOutcome.OFF_CENTRE),
        (0.30, 0.75, ApproachOutcome.OVERSHOT),
    ],
)
def test_judging_where_the_robot_stopped(
    center_x: float, top: float, expected: ApproachOutcome | None
) -> None:
    assert judge_stop(toy(center_x=center_x, top=top), CONFIG) is expected


def test_slow_speed_must_not_exceed_cruise_speed() -> None:
    with pytest.raises(ValidationError, match="slow_speed"):
        ApproachConfig(cruise_speed=0.5, slow_speed=0.6)


def test_blind_s_must_not_exceed_the_lost_timeout() -> None:
    with pytest.raises(ValidationError, match="blind_s"):
        ApproachConfig(blind_s=2.0, lost_timeout_s=1.0)


def test_line_slope_fits_all_points() -> None:
    assert line_slope([0.0, 1.0, 2.0], [0.4, 0.5, 0.6]) == pytest.approx(0.1)
    # Jitter around a slope of 0.01 per second averages out.
    times = [i * 0.1 for i in range(30)]
    noisy = [0.5 + 0.01 * t + (0.008 if i % 2 else -0.008) for i, t in enumerate(times)]
    assert line_slope(times, noisy) == pytest.approx(0.01, abs=0.003)


@pytest.mark.parametrize(
    ("times", "values"), [([1.0], [0.5]), ([1.0, 2.0], [0.5]), ([1.0, 1.0], [0.4, 0.5])]
)
def test_line_slope_needs_two_points_at_different_times(
    times: list[float], values: list[float]
) -> None:
    with pytest.raises(ValueError, match="point"):
        line_slope(times, values)


def with_body(track: Track, y: float) -> Track:
    return track.model_copy(update={"aim": ImagePoint(x=track.box.center[0], y=y)})


def test_a_toy_lying_across_has_to_come_closer_although_its_legs_reach_the_robot() -> None:
    """2026-12-26: body at 0.76, legs down to 0.97; the jaws closed in front of the giraffe."""
    across = with_body(toy(top=0.66, height=0.31), 0.76)
    assert grasp_top(across, CONFIG) == pytest.approx(0.77)  # at most reach_extra farther
    assert not close_enough(across, CONFIG)
    there = with_body(toy(top=0.73, height=0.27), 0.87)
    assert judge_stop(there, CONFIG) is ApproachOutcome.REACHED


def test_a_toy_whose_body_is_near_the_robot_stops_at_stop_top() -> None:
    assert grasp_top(with_body(toy(top=0.66), 0.90), CONFIG) == CONFIG.stop_top


def test_without_an_outline_every_toy_stops_at_stop_top() -> None:
    assert grasp_top(toy(top=0.66, height=0.1), CONFIG) == CONFIG.stop_top


def test_the_extra_distance_can_be_switched_off() -> None:
    off = CONFIG.model_copy(update={"reach_extra": 0.0})
    assert grasp_top(with_body(toy(top=0.66), 0.70), off) == CONFIG.stop_top


def test_steering_follows_the_aim_point_not_the_box() -> None:
    giraffe = toy(center_x=0.45).model_copy(update={"aim": ImagePoint(x=0.35, y=0.9)})
    assert x_offset(giraffe, CONFIG) == pytest.approx(0.1)
