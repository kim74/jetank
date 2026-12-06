from __future__ import annotations

import time
from typing import TYPE_CHECKING

import numpy as np
import pytest

from jetank.app.perception_worker import PerceptionWorker
from jetank.config.perception import PerceptionConfig
from jetank.config.settings import TrackerConfig
from jetank.control.perception_loop import PerceptionLoop
from jetank.domain.models import Frame
from jetank.domain.perception import PerceptionFault
from jetank.drivers.fake import FakeFrameAnalyzer, FakeFrameSource
from jetank.drivers.system_clock import SystemClock
from jetank.perception.tracker import IouTracker

if TYPE_CHECKING:
    from collections.abc import Callable


class EndlessFrames(FakeFrameSource):
    """A frame source that always has a new frame at once."""

    def next_frame(self, previous: Frame | None, timeout_s: float) -> Frame | None:
        self.waits.append((previous, timeout_s))
        image = np.zeros((6, 8, 3), dtype=np.uint8)
        return Frame(image=image, timestamp_s=time.monotonic())


def make_loop(analyzer: FakeFrameAnalyzer | None = None) -> tuple[PerceptionLoop, EndlessFrames]:
    frames = EndlessFrames()
    loop = PerceptionLoop(
        frames,
        analyzer or FakeFrameAnalyzer(),
        IouTracker(TrackerConfig()),
        SystemClock(),
        PerceptionConfig(),
        frame_timeout_s=1.0,
    )
    return loop, frames


def wait_for(condition: Callable[[], bool], timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.005)


def test_runs_the_loop_in_the_background_and_stops_on_close() -> None:
    loop, _frames = make_loop()
    worker = PerceptionWorker(loop, max_fps=200.0).start()
    wait_for(lambda: loop.snapshot().frames_analysed >= 3)
    assert loop.snapshot().frames_analysed >= 3
    assert loop.snapshot().usable
    worker.close()
    assert not worker.running
    stopped = loop.snapshot()
    assert stopped.fault is PerceptionFault.STOPPED
    assert stopped.targets == ()


def test_max_fps_limits_the_steps() -> None:
    loop, frames = make_loop()
    with PerceptionWorker(loop, max_fps=20.0):
        time.sleep(0.25)
    assert len(frames.waits) <= 7  # ~5 at 20 fps; unlimited would be thousands


def test_a_crash_publishes_stopped_and_ends_the_thread() -> None:
    loop, _frames = make_loop()

    def broken_step() -> None:
        raise ValueError("frames must be given in capture order")

    loop.step = broken_step  # type: ignore[method-assign]
    worker = PerceptionWorker(loop, max_fps=100.0).start()
    wait_for(lambda: not worker.running)
    snapshot = loop.snapshot()
    assert snapshot.fault is PerceptionFault.STOPPED
    assert "ValueError" in snapshot.fault_detail
    worker.close()


def test_close_is_idempotent_and_a_closed_worker_cannot_start() -> None:
    loop, _frames = make_loop()
    worker = PerceptionWorker(loop, max_fps=10.0)
    worker.close()
    worker.close()
    assert loop.snapshot().fault is PerceptionFault.STOPPED
    with pytest.raises(RuntimeError, match="closed"):
        worker.start()


def test_start_twice_is_one_thread() -> None:
    loop, _frames = make_loop()
    worker = PerceptionWorker(loop, max_fps=10.0)
    try:
        assert worker.start() is worker.start()
        assert worker.running
    finally:
        worker.close()


@pytest.mark.parametrize(("fps", "join", "match"), [(0.0, 1.0, "max_fps"), (5.0, -1.0, "join")])
def test_bad_settings_are_rejected(fps: float, join: float, match: str) -> None:
    loop, _frames = make_loop()
    with pytest.raises(ValueError, match=match):
        PerceptionWorker(loop, max_fps=fps, join_timeout_s=join)
