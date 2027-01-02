from __future__ import annotations

import pytest

from jetank.config.deliver import DeliverConfig
from jetank.config.reposition import FloorViewConfig
from jetank.domain.detection import BoundingBox
from jetank.domain.drop_off import DropOffSighting, drive_to_drop_off, locate
from tests.unit.control.drop_off_helpers import marker_points
from tests.unit.control.lying_toy_helpers import project

CONFIG = DeliverConfig()
VIEW = FloorViewConfig()


@pytest.mark.parametrize("ahead_cm", [43.0, 80.0, 150.0])
@pytest.mark.parametrize("right_cm", [-25.0, 0.0, 10.0])
@pytest.mark.parametrize("turned_deg", [0.0, 35.0])
def test_the_marker_is_found_where_it_stands(
    ahead_cm: float, right_cm: float, turned_deg: float
) -> None:
    x, y = project(marker_points(right_cm, ahead_cm, turned_deg))
    at = locate(BoundingBox(x1=x.min(), y1=y.min(), x2=x.max(), y2=y.max()), 12.0, VIEW)
    assert at is not None
    assert at.distance_cm == pytest.approx(ahead_cm, rel=0.15)
    assert (at.bearing_deg > 0) is (right_cm < 0) or right_cm == 0.0


def test_an_impossible_box_is_no_marker() -> None:
    assert locate(BoundingBox(x1=0.4, y1=0.3, x2=0.5, y2=0.3), 12.0, VIEW) is None


def test_it_steers_toward_the_marker_slows_down_and_stops() -> None:
    far = drive_to_drop_off(DropOffSighting(distance_cm=100.0, bearing_deg=5.0), CONFIG)
    near = drive_to_drop_off(DropOffSighting(distance_cm=45.0, bearing_deg=-60.0), CONFIG)
    assert far is not None
    assert near is not None
    assert far.angular == pytest.approx(0.2)  # left, where the marker is
    assert near.angular == -CONFIG.max_steer
    assert CONFIG.slow_speed < near.linear < far.linear == CONFIG.speed
    assert drive_to_drop_off(DropOffSighting(distance_cm=43.0, bearing_deg=0.0), CONFIG) is None


def test_contradicting_settings_are_refused() -> None:
    with pytest.raises(ValueError, match="slow_speed"):
        DeliverConfig(speed=0.3, slow_speed=0.5)
    with pytest.raises(ValueError, match="blind_s"):
        DeliverConfig(blind_s=2.0, lost_timeout_s=1.0)
