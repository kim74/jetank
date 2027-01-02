"""Runs on the robot only: the laptop has no OpenCV."""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from jetank.domain.models import Frame  # noqa: E402
from jetank.drivers.fake import FakeFrameAnalyzer  # noqa: E402
from jetank.perception.markers import ArucoFinder, MarkerAnalyzer  # noqa: E402


def picture(marker_id: int, side: int = 60) -> Frame:
    """A grey frame with a marker on white paper, its corner at (300, 200)."""
    aruco = cv2.aruco
    if hasattr(aruco, "ArucoDetector"):
        dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        marker = aruco.generateImageMarker(dictionary, marker_id, side)
    else:
        marker = aruco.drawMarker(aruco.Dictionary_get(aruco.DICT_4X4_50), marker_id, side)
    image = np.full((480, 640, 3), 150, np.uint8)
    image[180 : 220 + side, 280 : 320 + side] = 255
    image[200 : 200 + side, 300 : 300 + side] = marker[:, :, None]
    return Frame(image=image, timestamp_s=1.0)


def test_the_marker_is_found_where_it_is() -> None:
    (found,) = ArucoFinder(0).find(picture(0))
    assert found.label == "drop_off"
    assert found.box.x1 == pytest.approx(300 / 640, abs=0.005)
    assert found.box.y2 == pytest.approx(260 / 480, abs=0.005)


def test_other_markers_and_empty_pictures_do_not_count() -> None:
    assert ArucoFinder(0).find(picture(7)) == ()
    empty = Frame(image=np.full((480, 640, 3), 150, np.uint8), timestamp_s=1.0)
    assert ArucoFinder(0).find(empty) == ()


def test_it_is_added_to_what_the_model_finds() -> None:
    analyzer = MarkerAnalyzer(FakeFrameAnalyzer(), ArucoFinder(0))
    assert [d.label for d in analyzer.analyze(picture(0)).detections] == ["drop_off"]
    analyzer.close()
