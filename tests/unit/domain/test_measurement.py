from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.domain.detection import BoundingBox, Track
from jetank.domain.measurement import (
    MeasurementResult,
    MeasurementSample,
    farthest_reliable,
    nearest_rank,
    summarize,
)
from jetank.domain.perception import PerceptionFault, PerceptionSnapshot

WHEN = datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc)
BOX = BoundingBox(x1=0.4, y1=0.6, x2=0.6, y2=0.8)


def track(
    label: str = "toy_animal",
    confidence: float = 0.8,
    confirmed: bool = True,
    track_id: int = 1,
    box: BoundingBox = BOX,
) -> Track:
    return Track(
        track_id=track_id,
        label=label,
        box=box,
        confidence=confidence,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=confirmed,
    )


def sample(
    frame_s: float, latency_s: float = 0.03, target: Track | None = None
) -> MeasurementSample:
    return MeasurementSample(frame_s=frame_s, latency_s=latency_s, target=target)


def fault(frame_s: float) -> MeasurementSample:
    return MeasurementSample(frame_s=frame_s, fault=PerceptionFault.CAMERA_STALLED)


def result(distance_cm: float, confirmed_rate: float, frames: int = 100) -> MeasurementResult:
    return MeasurementResult(
        recorded_at=WHEN,
        distance_cm=distance_cm,
        label="toy_animal",
        duration_s=10.0,
        frames=frames,
        faults=0,
        fps=10.0,
        seen_rate=confirmed_rate,
        confirmed_rate=confirmed_rate,
    )


# --- samples from snapshots ---


def snapshot(*tracks: Track) -> PerceptionSnapshot:
    return PerceptionSnapshot(
        taken_s=10.05, frame_s=10.0, analysed_s=10.04, tracks=tracks, max_age_s=0.5
    )


def test_sample_takes_the_delay_from_capture_to_end_of_analysis() -> None:
    s = MeasurementSample.of(snapshot(), "toy_animal")
    assert s.frame_s == 10.0
    assert s.latency_s == pytest.approx(0.04)
    assert not s.seen


def test_sample_prefers_a_confirmed_track_over_a_more_confident_one() -> None:
    confirmed = track(confidence=0.5, confirmed=True, track_id=1)
    tentative = track(confidence=0.9, confirmed=False, track_id=2)
    s = MeasurementSample.of(snapshot(tentative, confirmed), "toy_animal")
    assert s.target == confirmed
    assert s.confirmed


def test_sample_ignores_other_labels() -> None:
    s = MeasurementSample.of(snapshot(track(label="sock")), "toy_animal")
    assert s.target is None


def test_sample_of_a_faulted_snapshot_has_no_target_and_no_delay() -> None:
    faulted = PerceptionSnapshot(
        taken_s=3.0, max_age_s=0.5, fault=PerceptionFault.CAMERA_FAILED, fault_detail="gone"
    )
    s = MeasurementSample.of(faulted, "toy_animal")
    assert s.fault is PerceptionFault.CAMERA_FAILED
    assert s.frame_s == 3.0
    assert s.latency_s is None
    assert not s.seen


# --- summary of a run ---


def test_summary_counts_rates_speed_and_delay() -> None:
    samples = [
        sample(0.0, 0.020),  # toy not yet confirmed
        sample(0.1, 0.030, track(confirmed=False, confidence=0.6)),
        sample(0.2, 0.040, track(confidence=0.8)),
        sample(0.3, 0.100, track(confidence=0.9)),
    ]
    r = summarize(samples, distance_cm=50, label="toy_animal", recorded_at=WHEN, note="carpet")
    assert r.frames == 4
    assert r.faults == 0
    assert r.duration_s == pytest.approx(0.3)
    assert r.fps == pytest.approx(10.0)
    assert r.latency_ms_median == pytest.approx(35.0)
    assert r.latency_ms_p95 == pytest.approx(100.0)
    assert r.latency_ms_max == pytest.approx(100.0)
    assert r.seen_rate == 0.75
    assert r.confirmed_rate == 0.5
    assert r.first_confirmed_s == pytest.approx(0.2)
    assert r.confidence_median == pytest.approx(0.8)
    assert r.box is not None
    assert r.box.center_x == pytest.approx(0.5)
    assert r.box.bottom_y == pytest.approx(0.8)
    assert r.box.height == pytest.approx(0.2)
    assert r.note == "carpet"


def test_faults_count_as_frames_without_the_toy() -> None:
    samples = [sample(0.0, target=track()), fault(0.5), sample(1.0, target=track())]
    r = summarize(samples, distance_cm=50, label="toy_animal", recorded_at=WHEN)
    assert r.frames == 3
    assert r.faults == 1
    assert r.confirmed_rate == pytest.approx(2 / 3)
    assert r.fps == pytest.approx(1.0)  # two analysed frames, one second apart


def test_empty_run_has_no_numbers() -> None:
    r = summarize([], distance_cm=50, label="toy_animal", recorded_at=WHEN)
    assert (r.frames, r.fps, r.seen_rate, r.confirmed_rate) == (0, 0.0, 0.0, 0.0)
    assert r.latency_ms_median is None
    assert r.first_confirmed_s is None
    assert r.box is None
    assert not r.reliable()


def test_toy_never_seen_has_no_box_or_confidence() -> None:
    r = summarize([sample(0.0), sample(0.1)], distance_cm=300, label="toy_animal", recorded_at=WHEN)
    assert r.seen_rate == 0.0
    assert r.box is None
    assert r.confidence_median is None


def test_negative_distance_is_rejected() -> None:
    with pytest.raises(ValidationError):
        summarize([], distance_cm=-1, label="toy_animal", recorded_at=WHEN)


def test_recorded_at_needs_a_utc_offset() -> None:
    with pytest.raises(ValidationError):
        summarize([], distance_cm=1, label="toy_animal", recorded_at=datetime(2026, 12, 6))


def test_reliable_needs_the_confirmed_share() -> None:
    assert result(50, 0.9).reliable(0.9)
    assert not result(50, 0.89).reliable(0.9)
    assert result(50, 0.5).reliable(0.5)


# --- farthest reliable distance ---


def test_farthest_reliable_is_the_end_of_the_reliable_range() -> None:
    results = [result(150, 0.95), result(50, 1.0), result(100, 0.92), result(200, 0.3)]
    assert farthest_reliable(results) == 150


def test_a_gap_ends_the_range_even_if_farther_worked() -> None:
    results = [result(50, 1.0), result(100, 0.5), result(150, 0.95)]
    assert farthest_reliable(results) == 50


def test_a_distance_measured_twice_must_be_reliable_both_times() -> None:
    results = [result(50, 1.0), result(100, 0.95), result(100, 0.6)]
    assert farthest_reliable(results) == 50


def test_no_reliable_distance() -> None:
    assert farthest_reliable([result(50, 0.2)]) is None
    assert farthest_reliable([]) is None


# --- percentile ---


def test_nearest_rank() -> None:
    values = [float(v) for v in range(1, 21)]  # 1..20
    assert nearest_rank(values, 0.95) == 19.0
    assert nearest_rank(values, 1.0) == 20.0
    assert nearest_rank([7.0], 0.5) == 7.0


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_nearest_rank_rejects_bad_fractions(fraction: float) -> None:
    with pytest.raises(ValueError, match="fraction"):
        nearest_rank([1.0], fraction)


def test_nearest_rank_needs_values() -> None:
    with pytest.raises(ValueError, match="no values"):
        nearest_rank([], 0.5)


@given(st.lists(st.floats(0, 1e3), min_size=1), st.floats(0.01, 1.0))
def test_nearest_rank_is_one_of_the_values_within_their_range(
    values: list[float], fraction: float
) -> None:
    ordered = sorted(values)
    p = nearest_rank(ordered, fraction)
    assert p in ordered
    assert ordered[0] <= p <= ordered[-1]
