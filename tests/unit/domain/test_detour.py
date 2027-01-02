from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.reposition import RepositionConfig
from jetank.domain.detour import Detour, LieVerdict, judge_lie, plan_detour
from jetank.domain.lie import ToyLie

CONFIG = RepositionConfig()


def lying(axis_deg: float = 90.0, **changes: float) -> ToyLie:
    values = {"right_cm": 0.0, "ahead_cm": 18.0, "off_deg": abs(axis_deg), "elongation": 2.0}
    return ToyLie(axis_deg=axis_deg, **{**values, **changes})


@pytest.mark.parametrize(
    ("lie", "expected"),
    [
        (lying(10.0), LieVerdict.END_ON),
        (lying(75.0), LieVerdict.ACROSS),
        (lying(75.0, elongation=1.1), LieVerdict.ROUND),
        (lying(75.0, agreement=0.5), LieVerdict.UNCLEAR),
    ],
)
def test_judging_the_lie(lie: ToyLie, expected: LieVerdict) -> None:
    assert judge_lie(lie, CONFIG) is expected


def after(detour: Detour) -> tuple[float, float, float]:
    """Where the robot's middle ends up and its heading."""
    heading = math.radians(detour.turn_out_deg)
    x, y = -detour.drive_cm * math.sin(heading), detour.drive_cm * math.cos(heading)
    return x, y, detour.turn_out_deg + detour.turn_back_deg


@given(
    axis=st.floats(50.0, 90.0) | st.floats(-89.9, -50.0),
    right=st.floats(-3.0, 3.0),
    ahead=st.floats(20.0, 28.0),
)
def test_a_detour_ends_in_line_with_the_body_and_facing_it(
    axis: float, right: float, ahead: float
) -> None:
    detour = plan_detour(lying(axis, right_cm=right, ahead_cm=ahead), CONFIG)
    assert detour is not None
    x, y, heading = after(detour)
    dx, dy = right - x, ahead + CONFIG.turn_centre_cm - y
    assert math.hypot(dx, dy) == pytest.approx(CONFIG.standoff_cm)
    sight = -math.degrees(math.atan2(dx, dy))
    assert abs((sight - axis + 90) % 180 - 90) < 0.01
    assert abs((heading - sight + 180) % 360 - 180) < 0.01


def test_the_shorter_way_round_is_taken() -> None:
    left = plan_detour(lying(70.0), CONFIG)  # the near end of this axis is on the right
    assert left is not None
    assert left.turn_out_deg < 0 < left.turn_back_deg
    right = plan_detour(lying(-70.0), CONFIG)
    assert right is not None
    assert right.turn_out_deg == pytest.approx(-left.turn_out_deg)


def test_a_long_way_is_cut_short_but_still_faces_the_toy() -> None:
    config = CONFIG.model_copy(update={"max_drive_cm": 20.0, "clearance_cm": 5.0})
    detour = plan_detour(lying(90.0), config)
    assert detour is not None
    assert detour.drive_cm == pytest.approx(20.0)
    x, y, heading = after(detour)
    assert (
        abs(
            (heading + math.degrees(math.atan2(-x, 18 + CONFIG.turn_centre_cm - y)) + 180) % 360
            - 180
        )
        < 0.01
    )


def test_without_room_there_is_no_detour() -> None:
    config = CONFIG.model_copy(update={"clearance_cm": 29.0})
    assert plan_detour(lying(90.0), config) is None


def test_the_standoff_must_keep_the_clearance() -> None:
    with pytest.raises(ValidationError, match="standoff_cm"):
        RepositionConfig(standoff_cm=10.0, clearance_cm=20.0)
