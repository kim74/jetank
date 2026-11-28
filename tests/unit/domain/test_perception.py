from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from jetank.domain.detection import BoundingBox, Track
from jetank.domain.perception import (
    FloorMask,
    FrameAnalysis,
    NetworkOutputs,
    PerceptionFault,
    PerceptionSnapshot,
)


def test_outputs_are_found_by_their_rank() -> None:
    outputs = NetworkOutputs(
        tensors={
            "output0": np.zeros((1, 38, 10), np.float32),
            "output1": np.zeros((1, 32, 4, 4), np.float32),
        }
    )
    assert outputs.with_rank(4).shape == (1, 32, 4, 4)
    assert outputs.has_rank(3)
    assert not outputs.has_rank(2)
    with pytest.raises(ValueError, match="one output with 2 dimensions"):
        outputs.with_rank(2)


def test_outputs_need_a_tensor() -> None:
    with pytest.raises(ValidationError):
        NetworkOutputs(tensors={})


def test_floor_mask_is_a_bool_grid() -> None:
    cells = np.zeros((4, 8), dtype=bool)
    cells[2:] = True
    assert FloorMask(cells=cells).fraction == 0.5
    with pytest.raises(ValidationError):
        FloorMask(cells=np.zeros((4, 8), dtype=np.uint8))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        FloorMask(cells=np.zeros((0, 8), dtype=bool))


def test_an_analysis_defaults_to_nothing_found() -> None:
    analysis = FrameAnalysis(timestamp_s=1.0)
    assert analysis.detections == ()
    assert analysis.floor is None


def _track(confirmed: bool, track_id: int = 1) -> Track:
    return Track(
        track_id=track_id,
        label="toy_animal",
        box=BoundingBox(x1=0.1, y1=0.1, x2=0.2, y2=0.2),
        confidence=0.9,
        hits=3 if confirmed else 1,
        first_seen_s=1.0,
        last_seen_s=1.0,
        confirmed=confirmed,
    )


def _snapshot(**changes: object) -> PerceptionSnapshot:
    fields: dict[str, object] = {
        "taken_s": 1.2,
        "frame_s": 1.0,
        "analysed_s": 1.05,
        "tracks": (_track(True), _track(False, 2)),
        "max_age_s": 0.5,
    }
    fields.update(changes)
    return PerceptionSnapshot.model_validate(fields)


def test_fresh_snapshot_offers_only_confirmed_tracks() -> None:
    snapshot = _snapshot()
    assert snapshot.age_s == pytest.approx(0.2)
    assert snapshot.latency_s == pytest.approx(0.05)
    assert snapshot.usable
    assert [t.track_id for t in snapshot.targets] == [1]


def test_stale_snapshot_offers_no_target() -> None:
    snapshot = _snapshot(taken_s=1.6)
    assert snapshot.stale
    assert not snapshot.usable
    assert snapshot.targets == ()


def test_snapshot_without_a_frame_is_stale_forever() -> None:
    snapshot = PerceptionSnapshot(taken_s=0.0, max_age_s=0.5)
    assert snapshot.age_s == math.inf
    assert snapshot.latency_s is None
    assert snapshot.stale
    assert snapshot.targets == ()


def test_faulted_snapshot_offers_no_target_even_when_fresh() -> None:
    snapshot = _snapshot(tracks=(), fault=PerceptionFault.CAMERA_STALLED, fault_detail="hung")
    assert not snapshot.stale
    assert not snapshot.usable
    assert snapshot.targets == ()


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"analysed_s": None}, "both be set"),
        ({"frame_s": None}, "both be set"),
        ({"analysed_s": 0.9}, "frame_s <= analysed_s <= taken_s"),
        ({"taken_s": 1.01}, "frame_s <= analysed_s <= taken_s"),
        ({"fault_detail": "why"}, "needs a fault"),
        ({"fault": PerceptionFault.ANALYZER_FAILED}, "no tracks and no floor"),
        (
            {
                "tracks": (),
                "floor": FloorMask(cells=np.ones((2, 2), dtype=np.bool_)),
                "fault": PerceptionFault.CAMERA_FAILED,
            },
            "no tracks and no floor",
        ),
        ({"max_age_s": 0.0}, "greater than 0"),
    ],
)
def test_inconsistent_snapshots_are_rejected(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        _snapshot(**changes)
