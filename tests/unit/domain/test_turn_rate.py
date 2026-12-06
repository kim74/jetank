from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.facing import FacingConfig, TurnCalibrationConfig
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.turn_rate import Sighting, TurnDirection, TurnRateResult, crossing_s

LEFT = TurnDirection.LEFT
RIGHT = TurnDirection.RIGHT


def seen(x: float, frame_s: float, track_id: int = 1) -> Sighting:
    return Sighting(track_id=track_id, x=x, frame_s=frame_s)


def test_direction_signs_follow_drive_command() -> None:
    assert LEFT.sign == 1.0
    assert RIGHT.sign == -1.0


def test_sighting_of_a_track_uses_the_box_centre() -> None:
    track = Track(
        track_id=7,
        label="toy_animal",
        box=BoundingBox(x1=0.3, y1=0.5, x2=0.5, y2=0.6),
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
    )
    sighting = Sighting.of(track, 4.0)
    assert (sighting.track_id, sighting.frame_s) == (7, 4.0)
    assert sighting.x == pytest.approx(0.4)


def test_left_turn_crossing_is_interpolated() -> None:
    # Turning left moves the toy right; it passes 0.45 a quarter of the way along.
    assert crossing_s(seen(0.4, 1.0), seen(0.6, 1.1), 0.45, LEFT, 0.3) == pytest.approx(1.025)


def test_right_turn_crossing_is_interpolated() -> None:
    assert crossing_s(seen(0.6, 1.0), seen(0.4, 1.1), 0.5, RIGHT, 0.3) == pytest.approx(1.05)


def test_landing_exactly_on_the_target_counts() -> None:
    assert crossing_s(seen(0.4, 1.0), seen(0.45, 1.1), 0.45, LEFT, 0.3) == pytest.approx(1.1)


@pytest.mark.parametrize(
    ("before", "after", "direction"),
    [
        (seen(0.6, 1.0), seen(0.4, 1.1), LEFT),  # moving against a left turn: jitter
        (seen(0.4, 1.0), seen(0.6, 1.1), RIGHT),
        (seen(0.3, 1.0), seen(0.4, 1.1), LEFT),  # not reached yet
        (seen(0.4, 1.0), seen(0.6, 1.1, track_id=2), LEFT),  # a different toy
        (seen(0.4, 1.0), seen(0.6, 1.5), LEFT),  # too far apart to interpolate
        (seen(0.4, 1.1), seen(0.6, 1.1), LEFT),  # same frame
    ],
)
def test_no_crossing(before: Sighting, after: Sighting, direction: TurnDirection) -> None:
    assert crossing_s(before, after, 0.45, direction, 0.3) is None


@given(
    x0=st.floats(0.0, 0.449),
    x1=st.floats(0.45, 1.0),
    t0=st.floats(0.0, 100.0),
    gap=st.floats(0.001, 0.29),  # strictly inside max_gap_s: 1.3 - 1.0 > 0.3 in floats
)
def test_a_crossing_lies_between_the_two_frames(
    x0: float, x1: float, t0: float, gap: float
) -> None:
    crossed = crossing_s(seen(x0, t0), seen(x1, t0 + gap), 0.45, LEFT, 0.3)
    assert crossed is not None
    assert t0 <= crossed <= t0 + gap + 1e-9
    # Mirrored, a right turn crosses at the same moment.
    mirrored = crossing_s(seen(1 - x0, t0), seen(1 - x1, t0 + gap), 0.55, RIGHT, 0.3)
    assert mirrored == pytest.approx(crossed)


def test_result_rate_and_track_power() -> None:
    result = TurnRateResult(
        recorded_at=datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc),
        note="carpet",
        direction=LEFT,
        turn_command=0.6,
        max_speed=0.5,
        period_s=7.2,
    )
    assert result.rate_dps == pytest.approx(50.0)
    assert result.track_power == pytest.approx(0.3)
    assert TurnRateResult.model_validate_json(result.model_dump_json()) == result


def test_result_rejects_a_zero_period() -> None:
    with pytest.raises(ValidationError):
        TurnRateResult(
            recorded_at=datetime(2026, 12, 6, tzinfo=timezone.utc),
            direction=LEFT,
            turn_command=0.6,
            max_speed=0.5,
            period_s=0.0,
        )


def test_calibration_config_needs_room_for_a_turn() -> None:
    with pytest.raises(ValidationError, match="time_limit_s"):
        TurnCalibrationConfig(spin_up_s=1.0, min_away_s=5.0, time_limit_s=6.0)


def test_calibration_config_is_part_of_facing() -> None:
    config = FacingConfig.model_validate({"calibration": {"turn_speed": 0.8}})
    assert config.calibration.turn_speed == 0.8
    assert FacingConfig().calibration == TurnCalibrationConfig()


def test_results_written_before_arcs_still_load() -> None:
    line = (
        '{"recorded_at":"2026-12-06T13:00:54+01:00","note":"","direction":"left",'
        '"turn_command":0.6,"max_speed":0.5,"period_s":30.95}'
    )
    assert TurnRateResult.model_validate_json(line).forward == 0.0
