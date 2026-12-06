from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.facing import FacingConfig
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.facing import choose_target, offset_of, pulse_for, pulse_progress
from jetank.domain.kinematics import mix

CONFIG = FacingConfig(
    target_x=0.5,
    dead_band=0.04,
    turn_speed=0.6,
    fov_deg=100.0,
    turn_rate_dps=70.0,  # with correction 0.7: 1 s of pulse per unit of offset
    max_pulse_s=0.3,
    min_pulse_s=0.05,
)


def toy(
    center_x: float,
    bottom: float = 0.6,
    track_id: int = 1,
    confirmed: bool = True,
    label: str = "toy_animal",
) -> Track:
    box = BoundingBox(x1=center_x - 0.02, y1=bottom - 0.05, x2=center_x + 0.02, y2=bottom)
    return Track(
        track_id=track_id,
        label=label,
        box=box,
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=confirmed,
    )


def test_a_toy_left_of_the_target_has_a_positive_offset() -> None:
    assert offset_of(toy(0.3), 0.5) == pytest.approx(0.2)
    assert offset_of(toy(0.7), 0.5) == pytest.approx(-0.2)
    assert offset_of(toy(0.45), 0.45) == pytest.approx(0.0)


def test_a_toy_on_the_left_turns_the_robot_left() -> None:
    pulse = pulse_for(0.2, CONFIG)
    assert pulse is not None
    assert pulse.angular == pytest.approx(0.6)  # positive angular = turn left


def test_a_toy_on_the_right_turns_the_robot_right() -> None:
    pulse = pulse_for(-0.2, CONFIG)
    assert pulse is not None
    assert pulse.angular == pytest.approx(-0.6)


def test_inside_the_dead_band_there_is_no_pulse() -> None:
    assert pulse_for(0.04, CONFIG) is None
    assert pulse_for(-0.03, CONFIG) is None
    assert pulse_for(0.0, CONFIG) is None


def test_pulse_length_grows_with_the_offset_within_limits() -> None:
    assert pulse_for(0.05, CONFIG).duration_s == pytest.approx(0.05)  # type: ignore[union-attr]
    assert pulse_for(0.2, CONFIG).duration_s == pytest.approx(0.2)  # type: ignore[union-attr]
    assert pulse_for(0.5, CONFIG).duration_s == pytest.approx(0.3)  # type: ignore[union-attr]


@given(st.floats(-1.0, 1.0))
def test_pulses_always_turn_toward_the_toy_within_limits(offset: float) -> None:
    pulse = pulse_for(offset, CONFIG)
    if abs(offset) <= CONFIG.dead_band:
        assert pulse is None
        return
    assert pulse is not None
    assert (pulse.angular > 0) == (offset > 0)
    assert abs(pulse.angular) == CONFIG.turn_speed
    assert CONFIG.min_pulse_s <= pulse.duration_s <= CONFIG.max_pulse_s


def test_choose_the_nearest_confirmed_toy() -> None:
    far = toy(0.3, bottom=0.45, track_id=1)
    near = toy(0.7, bottom=0.7, track_id=2)
    assert choose_target([far, near], "toy_animal", None) == near


def test_stay_with_the_toy_followed_so_far() -> None:
    far = toy(0.3, bottom=0.45, track_id=1)
    near = toy(0.7, bottom=0.7, track_id=2)
    assert choose_target([far, near], "toy_animal", previous_id=1) == far


def test_unconfirmed_and_other_labels_are_never_chosen() -> None:
    tracks = [toy(0.5, confirmed=False, track_id=1), toy(0.5, label="sock", track_id=2)]
    assert choose_target(tracks, "toy_animal", None) is None
    assert choose_target(tracks, "toy_animal", previous_id=1) is None


def test_config_rejects_min_pulse_above_max() -> None:
    with pytest.raises(ValidationError, match="min_pulse_s"):
        FacingConfig(min_pulse_s=0.5, max_pulse_s=0.2)


def test_config_rejects_a_turn_speed_beyond_full_scale() -> None:
    with pytest.raises(ValidationError):
        FacingConfig(turn_speed=1.5)


def test_pulse_progress_toward_the_target_is_positive() -> None:
    assert pulse_progress(0.2, 0.1, 0.5) == pytest.approx(0.2)
    assert pulse_progress(-0.2, -0.1, 0.5) == pytest.approx(0.2)
    assert pulse_progress(0.2, -0.05, 0.5) == pytest.approx(0.5)  # overshoot is progress
    assert pulse_progress(0.2, 0.2, 0.5) == 0.0  # stuck
    assert pulse_progress(0.2, 0.3, 0.5) == pytest.approx(-0.2)  # turned the wrong way


@given(
    before=st.floats(0.01, 0.5) | st.floats(-0.5, -0.01),
    moved=st.floats(0.0, 0.5),
    duration_s=st.floats(0.05, 3.0),
)
def test_pulse_progress_is_mirror_symmetric(before: float, moved: float, duration_s: float) -> None:
    after = before - moved if before > 0 else before + moved
    progress = pulse_progress(before, after, duration_s)
    assert progress == pytest.approx(moved / duration_s)
    assert pulse_progress(-before, -after, duration_s) == pytest.approx(progress)


def test_pulses_turn_in_place_by_default() -> None:
    pulse = pulse_for(0.2, FacingConfig())
    assert pulse is not None
    assert pulse.linear == 0.0
    assert pulse.command.linear == 0.0


@pytest.mark.parametrize("offset", [0.2, -0.2])
def test_a_pivot_holds_the_inner_track_and_never_reverses(offset: float) -> None:
    config = FacingConfig(turn_speed=0.6, turn_forward=0.6)
    pulse = pulse_for(offset, config)
    assert pulse is not None
    speeds = mix(pulse.command)
    inner, outer = (speeds.left, speeds.right) if offset > 0 else (speeds.right, speeds.left)
    assert inner == pytest.approx(0.0)
    assert outer > 0.0


@given(
    offset=st.floats(0.06, 0.5) | st.floats(-0.5, -0.06),  # outside the dead band
    turn=st.floats(0.1, 1.0),
    forward=st.floats(0.0, 1.0),
)
def test_with_enough_forward_no_track_runs_backwards(
    offset: float, turn: float, forward: float
) -> None:
    pulse = pulse_for(offset, FacingConfig(turn_speed=turn, turn_forward=forward))
    assert pulse is not None
    speeds = mix(pulse.command)
    assert (speeds.right - speeds.left) * offset > 0  # still turns toward the toy
    if forward >= turn:
        assert min(speeds.left, speeds.right) >= -1e-9


def test_turn_forward_is_forward_only() -> None:
    with pytest.raises(ValidationError):
        FacingConfig(turn_forward=-0.1)


def test_pulse_length_and_stall_rate_follow_the_measured_turn_rate() -> None:
    config = FacingConfig(fov_deg=117.0, turn_rate_dps=25.0, correction=0.7, stall_fraction=0.2)
    assert config.image_rate == pytest.approx(25.0 / 117.0)
    assert config.pulse_s_per_offset == pytest.approx(0.7 * 117.0 / 25.0)
    assert config.stall_rate == pytest.approx(0.2 * 25.0 / 117.0)
    # A toy 0.2 off on carpet: a 0.2 x 117 deg x 0.7 / 25 deg/s = 0.66 s pulse.
    pulse = pulse_for(0.2, config)
    assert pulse is not None
    assert pulse.duration_s == pytest.approx(0.655, abs=0.001)


def test_a_faster_turn_rate_gives_shorter_pulses() -> None:
    slow = pulse_for(0.2, FacingConfig(turn_rate_dps=12.0))
    fast = pulse_for(0.2, FacingConfig(turn_rate_dps=32.0))
    assert slow is not None
    assert fast is not None
    assert slow.duration_s > fast.duration_s
