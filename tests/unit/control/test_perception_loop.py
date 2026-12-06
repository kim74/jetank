from __future__ import annotations

import logging

import numpy as np
import pytest

from jetank.config.perception import PerceptionConfig
from jetank.config.settings import TrackerConfig
from jetank.control.perception_loop import PerceptionLoop
from jetank.domain.detection import BoundingBox, Detection
from jetank.domain.models import Frame
from jetank.domain.perception import FloorMask, FrameAnalysis, PerceptionFault
from jetank.drivers.fake import FakeClock, FakeFrameAnalyzer, FakeFrameSource
from jetank.errors import CameraError, InferenceError
from jetank.interfaces import ObjectTracker, PerceptionFeed
from jetank.perception.tracker import IouTracker

MAX_AGE_S = 0.5
TIMEOUT_S = 1.0
FLOOR = FloorMask(cells=np.ones((4, 4), dtype=np.bool_))


def frame(timestamp_s: float) -> Frame:
    return Frame(image=np.zeros((6, 8, 3), dtype=np.uint8), timestamp_s=timestamp_s)


def toy_seen() -> FrameAnalysis:
    box = BoundingBox(x1=0.4, y1=0.6, x2=0.5, y2=0.7)
    detection = Detection(label="toy_animal", confidence=0.8, box=box)
    return FrameAnalysis(timestamp_s=0.0, detections=(detection,), floor=FLOOR)


class Rig:
    """A perception loop on fakes; ``confirm_hits`` 2 so two frames confirm a toy."""

    def __init__(self, script: list[Frame | CameraError | None], analyses: int = 0) -> None:
        self.clock = FakeClock(10.0)
        self.frames = FakeFrameSource(list(script))
        self.analyzer = FakeFrameAnalyzer([toy_seen() for _ in range(analyses)])
        self.tracker = IouTracker(TrackerConfig(confirm_hits=2))
        self.loop = PerceptionLoop(
            self.frames,
            self.analyzer,
            self.tracker,
            self.clock,
            PerceptionConfig(max_age_s=MAX_AGE_S),
            frame_timeout_s=TIMEOUT_S,
        )


def test_is_a_perception_feed_and_the_tracker_fits_its_port() -> None:
    rig = Rig([])
    assert isinstance(rig.loop, PerceptionFeed)
    assert isinstance(rig.tracker, ObjectTracker)


def test_before_any_frame_there_is_no_target() -> None:
    snapshot = Rig([]).loop.snapshot()
    assert snapshot.frame_s is None
    assert snapshot.fault is None
    assert snapshot.stale
    assert snapshot.targets == ()


def test_a_toy_seen_in_two_frames_becomes_a_target_with_floor_and_timing() -> None:
    rig = Rig([frame(10.0), frame(10.033)], analyses=2)
    rig.clock.advance(0.03)
    first = rig.loop.step()
    assert len(first.tracks) == 1
    assert first.targets == ()  # one sighting is not enough
    rig.clock.advance(0.03)
    second = rig.loop.step()
    assert [t.track_id for t in second.targets] == [first.tracks[0].track_id]
    assert second.floor is FLOOR
    assert second.frame_s == 10.033
    assert second.latency_s == pytest.approx(0.027)
    assert second.frames_analysed == 2
    assert rig.loop.snapshot() == second


def test_each_step_asks_for_a_frame_newer_than_the_last_one() -> None:
    first = frame(10.0)
    rig = Rig([first, frame(10.1)])
    rig.loop.step()
    rig.loop.step()
    assert rig.frames.waits == [(None, TIMEOUT_S), (first, TIMEOUT_S)]


def test_results_go_stale_with_time_and_then_offer_no_target() -> None:
    rig = Rig([frame(10.0), frame(10.0)], analyses=2)
    rig.loop.step()
    rig.loop.step()
    assert rig.loop.snapshot().targets
    rig.clock.advance(MAX_AGE_S + 0.01)
    late = rig.loop.snapshot()
    assert late.age_s == pytest.approx(MAX_AGE_S + 0.01)
    assert late.stale
    assert late.tracks, "tracks are kept for display"
    assert late.targets == ()


def test_stalled_camera_is_a_fault_without_tracks_or_floor() -> None:
    rig = Rig([frame(10.0), frame(10.0), None], analyses=2)
    rig.loop.step()
    rig.loop.step()
    stalled = rig.loop.step()
    assert stalled.fault is PerceptionFault.CAMERA_STALLED
    assert "1 s" in stalled.fault_detail
    assert stalled.tracks == ()
    assert stalled.floor is None
    assert stalled.targets == ()
    assert stalled.frame_s == 10.0, "the age of the last good frame keeps counting"


def test_after_a_fault_the_tracker_starts_over() -> None:
    rig = Rig([frame(10.0), frame(10.0), None, frame(10.5)], analyses=3)
    rig.loop.step()
    rig.loop.step()
    rig.loop.step()  # stall: tracks forgotten
    rig.clock.advance(0.5)
    recovered = rig.loop.step()
    assert recovered.fault is None
    assert len(recovered.tracks) == 1
    assert not recovered.tracks[0].confirmed, "must be confirmed again after the gap"


def test_failed_camera_is_a_fault_that_stays() -> None:
    rig = Rig([frame(10.0), CameraError("cable came loose")], analyses=1)
    rig.loop.step()
    failed = rig.loop.step()
    assert failed.fault is PerceptionFault.CAMERA_FAILED
    assert "cable came loose" in failed.fault_detail
    again = rig.loop.step()
    assert again.fault is PerceptionFault.CAMERA_FAILED


def test_closed_frame_source_is_a_camera_fault() -> None:
    rig = Rig([])
    rig.frames.close()
    assert rig.loop.step().fault is PerceptionFault.CAMERA_FAILED


@pytest.mark.parametrize(
    "error", [InferenceError("GPU fell over"), RuntimeError("bug in the decoder")]
)
def test_model_failure_is_a_fault_and_the_loop_recovers(error: Exception) -> None:
    rig = Rig([frame(10.0), frame(10.1)], analyses=1)
    rig.analyzer.fail_with = error
    failed = rig.loop.step()
    assert failed.fault is PerceptionFault.ANALYZER_FAILED
    assert type(error).__name__ in failed.fault_detail
    assert failed.frames_analysed == 0
    rig.analyzer.fail_with = None
    rig.clock.advance(0.1)
    ok = rig.loop.step()
    assert ok.fault is None
    assert ok.fault_detail == ""


def test_long_fault_details_are_cut() -> None:
    rig = Rig([CameraError("x" * 1000)])
    assert len(rig.loop.step().fault_detail) == 200


def test_snapshot_time_moves_with_the_clock_but_never_backwards() -> None:
    rig = Rig([frame(10.0)])
    published = rig.loop.step()
    rig.clock.advance(0.2)
    assert rig.loop.snapshot().taken_s == pytest.approx(published.taken_s + 0.2)


def test_frames_from_ahead_of_the_clock_do_not_break_the_snapshot() -> None:
    rig = Rig([frame(20.0)])  # camera clock ahead of the loop's clock
    snapshot = rig.loop.step()
    assert snapshot.analysed_s == snapshot.taken_s == 20.0
    assert snapshot.latency_s == 0.0


def test_timeout_must_be_positive() -> None:
    rig = Rig([])
    with pytest.raises(ValueError, match="frame_timeout_s"):
        PerceptionLoop(rig.frames, rig.analyzer, rig.tracker, rig.clock, PerceptionConfig(), 0.0)


def test_halt_publishes_stopped_without_targets(caplog: pytest.LogCaptureFixture) -> None:
    rig = Rig([frame(10.0), frame(10.0)], analyses=2)
    rig.loop.step()
    rig.loop.step()
    with caplog.at_level(logging.INFO):
        halted = rig.loop.halt("perception shut down")
    assert [r.levelno for r in caplog.records] == [logging.INFO]  # a normal shutdown
    assert halted.fault is PerceptionFault.STOPPED
    assert halted.fault_detail == "perception shut down"
    assert rig.loop.snapshot().targets == ()
