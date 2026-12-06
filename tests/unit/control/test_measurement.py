from __future__ import annotations

import numpy as np
import pytest

from jetank.config.perception import PerceptionConfig
from jetank.config.settings import TrackerConfig
from jetank.control.measurement import measure_run
from jetank.control.perception_loop import PerceptionLoop
from jetank.domain.detection import BoundingBox, Detection
from jetank.domain.models import Frame
from jetank.domain.perception import FrameAnalysis, PerceptionSnapshot
from jetank.drivers.fake import FakeClock, FakeFrameAnalyzer, FakeFrameSource
from jetank.perception.tracker import IouTracker

ANALYSIS_S = 0.03


class Steps:
    """Stands in for ``PerceptionLoop.step``: each call takes ``ANALYSIS_S`` on the clock."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls = 0

    def __call__(self) -> PerceptionSnapshot:
        self.calls += 1
        frame_s = self.clock.monotonic()
        self.clock.advance(ANALYSIS_S)
        now = self.clock.monotonic()
        return PerceptionSnapshot(taken_s=now, frame_s=frame_s, analysed_s=now, max_age_s=0.5)


def test_run_is_paced_to_max_fps_and_lasts_the_duration() -> None:
    clock = FakeClock(100.0)
    steps = Steps(clock)
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)

    samples = measure_run(steps, clock, sleep, label="toy_animal", duration_s=0.95, max_fps=10.0)
    assert len(samples) == 10
    assert all(s == pytest.approx(0.1 - ANALYSIS_S) for s in sleeps)
    assert [s.frame_s for s in samples][:3] == pytest.approx([100.0, 100.1, 100.2])
    assert all(s.latency_s == pytest.approx(ANALYSIS_S) for s in samples)


def test_a_slow_step_is_not_followed_by_a_sleep() -> None:
    clock = FakeClock()
    sleeps: list[float] = []

    def slow_step() -> PerceptionSnapshot:
        clock.advance(0.5)
        return PerceptionSnapshot(taken_s=clock.monotonic(), max_age_s=0.5)

    samples = measure_run(
        slow_step, clock, sleeps.append, label="toy_animal", duration_s=1.0, max_fps=10.0
    )
    assert len(samples) == 2
    assert sleeps == []


@pytest.mark.parametrize(("duration_s", "max_fps"), [(0.0, 10.0), (1.0, 0.0), (-1.0, 5.0)])
def test_rejects_non_positive_duration_or_rate(duration_s: float, max_fps: float) -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="positive"):
        measure_run(
            Steps(clock), clock, clock.advance, label="x", duration_s=duration_s, max_fps=max_fps
        )


def test_with_a_real_perception_loop_the_toy_is_confirmed_after_the_tracker_threshold() -> None:
    clock = FakeClock(10.0)
    frames = [
        Frame(image=np.zeros((4, 4, 3), dtype=np.uint8), timestamp_s=10.0 + i * 0.1)
        for i in range(5)
    ]
    toy = Detection(
        label="toy_animal", confidence=0.7, box=BoundingBox(x1=0.4, y1=0.5, x2=0.6, y2=0.7)
    )
    analyzer = FakeFrameAnalyzer(
        [FrameAnalysis(timestamp_s=0.0, detections=(toy,)) for _ in range(5)]
    )
    loop = PerceptionLoop(
        FakeFrameSource(list(frames)),
        analyzer,
        IouTracker(TrackerConfig(confirm_hits=3)),
        clock,
        PerceptionConfig(),
        frame_timeout_s=1.0,
    )
    samples = measure_run(
        loop.step, clock, clock.advance, label="toy_animal", duration_s=0.45, max_fps=10.0
    )
    assert [s.seen for s in samples] == [True] * 5
    assert [s.confirmed for s in samples] == [False, False, True, True, True]
