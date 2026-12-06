from __future__ import annotations

import json

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from jetank.domain.detection import BoundingBox, Track
from jetank.domain.perception import FloorMask, PerceptionFault, PerceptionSnapshot
from jetank.domain.perception_view import FloorView, PerceptionView, RateMeter


@given(
    arrays(
        np.bool_,
        st.tuples(st.integers(1, 30), st.integers(1, 30)),
    )
)
def test_floor_bits_round_trip(cells: np.ndarray) -> None:  # type: ignore[type-arg]
    view = FloorView.of(FloorMask(cells=cells))
    assert (view.rows, view.columns) == cells.shape
    assert np.array_equal(view.cells(), cells)


def test_floor_bits_are_row_major_msb_first() -> None:
    cells = np.zeros((2, 8), dtype=np.bool_)
    cells[0, 0] = True  # first bit of the first byte
    cells[1, 7] = True  # last bit of the second byte
    view = FloorView.of(FloorMask(cells=cells))
    assert view.bits == "gAE="  # bytes 0x80 0x01


def test_view_before_any_frame() -> None:
    view = PerceptionView.of(PerceptionSnapshot(taken_s=1.0, max_age_s=0.5), fps=0.0)
    assert view.age_ms is None
    assert view.latency_ms is None
    assert not view.usable
    assert view.tracks == ()
    assert view.floor is None
    assert json.loads(view.model_dump_json())["type"] == "perception"


def test_view_of_a_fresh_result() -> None:
    track = Track(
        track_id=7,
        label="toy_animal",
        box=BoundingBox(x1=0.1, y1=0.2, x2=0.3, y2=0.4),
        confidence=0.85,
        hits=3,
        first_seen_s=0.9,
        last_seen_s=1.0,
        confirmed=True,
    )
    snapshot = PerceptionSnapshot(
        taken_s=1.04,
        frame_s=1.0,
        analysed_s=1.025,
        tracks=(track,),
        floor=FloorMask(cells=np.ones((3, 4), dtype=np.bool_)),
        max_age_s=0.5,
        frames_analysed=12,
    )
    view = PerceptionView.of(snapshot, fps=14.96)
    assert view.age_ms == pytest.approx(40.0)
    assert view.latency_ms == pytest.approx(25.0)
    assert view.fps == 15.0
    assert view.usable
    assert view.fault is None
    assert view.tracks[0].box == (0.1, 0.2, 0.3, 0.4)
    assert view.tracks[0].confirmed
    assert view.floor is not None
    assert (view.floor.rows, view.floor.columns) == (3, 4)


def test_view_of_a_fault() -> None:
    snapshot = PerceptionSnapshot(
        taken_s=2.0,
        frame_s=1.0,
        analysed_s=1.0,
        fault=PerceptionFault.CAMERA_STALLED,
        fault_detail="no new frame for 1 s",
        max_age_s=0.5,
    )
    data = json.loads(PerceptionView.of(snapshot, fps=0.0).model_dump_json())
    assert data["fault"] == "camera_stalled"
    assert data["fault_detail"] == "no new frame for 1 s"
    assert data["usable"] is False


def test_rate_meter_averages_over_its_window() -> None:
    meter = RateMeter(window_s=1.0)
    assert meter.update(10.0, 100) == 0.0
    assert meter.update(10.5, 108) == 0.0  # window not full yet
    assert meter.update(11.0, 115) == pytest.approx(15.0)
    assert meter.update(11.5, 120) == pytest.approx(15.0)  # kept until the next window
    assert meter.update(12.0, 125) == pytest.approx(10.0)


def test_rate_meter_restarts_when_the_counter_goes_back() -> None:
    meter = RateMeter(window_s=1.0)
    meter.update(0.0, 0)
    assert meter.update(1.0, 30) == pytest.approx(30.0)
    meter.update(1.5, 2)  # source restarted
    assert meter.update(2.5, 12) == pytest.approx(10.0)


def test_rate_meter_window_must_be_positive() -> None:
    with pytest.raises(ValueError, match="window_s"):
        RateMeter(window_s=0.0)
