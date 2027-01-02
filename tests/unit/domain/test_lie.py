from __future__ import annotations

import itertools
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.reposition import FloorViewConfig
from jetank.domain.detection import BodyShape, ImagePoint
from jetank.domain.lie import Look, ToyLie, combine, half_turn, lie_of, merge_looks
from tests.unit.control.lying_toy_helpers import body_at

VIEW = FloorViewConfig()


def apart(a_deg: float, b_deg: float) -> float:
    return abs((a_deg - b_deg + 90.0) % 180.0 - 90.0)


@given(
    right=st.floats(-6.0, 6.0),
    ahead=st.floats(14.0, 28.0),
    axis=st.floats(-89.0, 90.0),
    width=st.floats(3.0, 5.0),
)
def test_the_axis_of_a_solid_body_is_found_from_its_image(
    right: float, ahead: float, axis: float, width: float
) -> None:
    lie = lie_of(body_at(right, ahead, axis, (2.2 * width, width)), VIEW)
    assert lie is not None
    assert apart(lie.axis_deg, axis) < 12.0
    assert lie.elongation == pytest.approx(2.2, abs=0.5)


def test_a_body_across_and_one_end_on_are_told_apart() -> None:
    across, end_on = lie_of(body_at(0, 17, 90), VIEW), lie_of(body_at(0, 17, 0), VIEW)
    assert across is not None
    assert end_on is not None
    assert across.off_deg > 80
    assert end_on.off_deg < 10


def test_a_thick_toy_across_is_not_taken_for_end_on() -> None:
    """2027-01-02: flattened onto the floor, the thick cow lying across looked end-on."""
    lie = lie_of(body_at(0, 15, 80, (11.0, 8.0)), VIEW)
    assert lie is not None
    assert lie.off_deg > 65


def test_off_is_measured_from_the_line_of_sight() -> None:
    lie = lie_of(body_at(10, 18, 0), VIEW)  # parallel to the robot, but well to its right
    assert lie is not None
    assert lie.off_deg == pytest.approx(35, abs=10)


def test_the_place_on_the_floor_is_found() -> None:
    lie = lie_of(body_at(5, 20, 0, (4.0, 3.0)), VIEW)  # its middle is 1.5 cm up
    assert lie is not None
    assert lie.right_cm == pytest.approx(5, abs=0.5)
    assert lie.ahead_cm == pytest.approx(20, abs=1.0)


@pytest.mark.parametrize(
    ("x_px", "y_px", "distance_cm"),
    [(306, 365, 10), (305, 276, 15), (316, 217, 20), (321, 167, 30)],
)
def test_the_distance_photos_of_2026_12_28_come_out_right(
    x_px: int, y_px: int, distance_cm: int
) -> None:
    """Body middle of a capricorn photographed in the search pose at measured distances."""
    center = ImagePoint(x=x_px / 640, y=y_px / 480)
    lie = lie_of(BodyShape(center=center, var_x=1e-3, var_y=1e-3, cov_xy=0.0), VIEW)
    assert lie is not None
    assert lie.ahead_cm == pytest.approx(distance_cm, abs=1.2)


@pytest.mark.parametrize(
    "marks_px",
    [
        [(382, 264), (374, 188.3), (368.3, 154.3)],  # 10, 20, 30 cm
        [(477, 327), (441.7, 219.7), (421.7, 172.3)],  # 30, 40, 50 cm
        [(357.7, 265), (363.3, 192.3), (365, 158.7)],  # 0, 10, 20 cm
    ],
)
def test_marks_10_cm_apart_on_a_tape_on_the_floor_come_out_right(
    marks_px: list[tuple[float, float]],
) -> None:
    """Photos in the search pose, 2027-01-02."""
    flat = VIEW.model_copy(update={"body_height_cm": 0.0})
    places = []
    for x_px, y_px in marks_px:
        center = ImagePoint(x=x_px / 640, y=y_px / 480)
        lie = lie_of(BodyShape(center=center, var_x=1e-3, var_y=1e-3, cov_xy=0.0), flat)
        assert lie is not None
        places.append((lie.right_cm, lie.ahead_cm))
    for near, far in itertools.pairwise(places):
        assert math.dist(near, far) == pytest.approx(10.0, abs=0.7)


def test_something_at_or_above_the_horizon_does_not_lie_on_the_floor() -> None:
    body = BodyShape(center=ImagePoint(x=0.5, y=0.05), var_x=1e-3, var_y=1e-4, cov_xy=0.0)
    assert lie_of(body, VIEW) is None


def reading(axis_deg: float, off_deg: float = 20.0) -> ToyLie:
    return ToyLie(right_cm=0, ahead_cm=15, axis_deg=axis_deg, off_deg=off_deg, elongation=2)


def test_axes_just_left_and_right_of_across_are_averaged_across() -> None:
    lie = combine([reading(88.0), reading(-88.0)])
    assert apart(lie.axis_deg, 90.0) < 0.01
    assert lie.agreement > 0.99


def test_readings_that_contradict_each_other_do_not_agree() -> None:
    assert combine([reading(0.0), reading(90.0)]).agreement < 0.01


def test_a_rectangle_tells_no_axis() -> None:
    """2027-01-02: a cow lying diagonally came as a wide box and was judged to lie across."""
    rectangle = lie_of(body_at(0, 20, 90).model_copy(update={"rectangle": True}), VIEW)
    assert rectangle is not None
    assert rectangle.agreement == 0.0
    assert rectangle.ahead_cm == pytest.approx(20, abs=3)  # still tells the place
    assert combine([rectangle] * 5).agreement == 0.0


def test_a_few_rectangles_among_outlines_do_not_change_the_axis() -> None:
    lie = combine(
        [reading(30.0)] * 9 + [reading(90.0, off_deg=90.0).model_copy(update={"agreement": 0.0})]
    )
    assert lie.axis_deg == pytest.approx(30.0)
    assert lie.off_deg == 20.0
    assert lie.agreement == pytest.approx(0.9)


def test_nothing_cannot_be_combined() -> None:
    with pytest.raises(ValueError, match="no readings"):
        combine([])


def look(axis_deg: float, heading_deg: float, agreement: float = 1.0) -> Look:
    """A toy straight ahead, seen with its axis at ``axis_deg`` by a robot with this heading."""
    off = abs(half_turn(axis_deg))
    lie = reading(axis_deg, off).model_copy(update={"agreement": agreement})
    return Look(lie=lie, heading_deg=heading_deg)


def test_looks_from_two_sides_cancel_the_error_of_the_legs() -> None:
    """The cow of 2027-01-02: 84 and -55 degrees, the robot turned 91 in between.

    Judged by eye from its head and rump it lay at about 47 in the room, 35 from end-on.
    """
    lie = merge_looks([look(84, -9), look(-55, 82)])
    assert lie.axis_deg == pytest.approx(-31, abs=1)
    assert lie.off_deg == pytest.approx(31, abs=1)


def test_a_third_look_counts_as_much_as_the_others() -> None:
    lie = merge_looks([look(84, -9), look(-55, 82), look(60, 32)])
    assert lie.off_deg == pytest.approx(36, abs=2)  # alone: 60


def test_the_angle_is_measured_from_the_line_of_sight_of_the_last_look() -> None:
    beside = look(20, 0).lie.model_copy(update={"sight_deg": 15.0, "off_deg": 5.0})
    lie = merge_looks([look(-50, 90), Look(lie=beside, heading_deg=0.0)])
    assert lie.axis_deg == pytest.approx(30)
    assert lie.off_deg == pytest.approx(15)


def test_one_look_is_kept_as_it_is() -> None:
    only = look(70, 33)
    assert merge_looks([only]) == only.lie


def test_looks_that_contradict_each_other_leave_the_last_one() -> None:
    last = look(0, 0)
    assert merge_looks([look(80, 0), last]) == last.lie


def test_looks_without_a_direction_are_left_out() -> None:
    last = look(30, 0)
    assert merge_looks([look(-50, 0, agreement=0.0), last]) == last.lie
    unclear = look(30, 0, agreement=0.0)
    assert merge_looks([look(-50, 90), unclear]) == unclear.lie


def test_no_looks_cannot_be_merged() -> None:
    with pytest.raises(ValueError, match="no looks"):
        merge_looks([])


@given(st.floats(-1000, 1000))
def test_half_turn_keeps_the_axis_in_range(angle: float) -> None:
    assert -90.0 < half_turn(angle) <= 90.0
    assert apart(half_turn(angle), angle) < 1e-6


def test_the_camera_must_be_above_the_toys() -> None:
    with pytest.raises(ValidationError, match="body_height_cm"):
        FloorViewConfig(height_cm=3.0, body_height_cm=4.0)
