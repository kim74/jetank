"""
The perception loop: newest frame -> camera model -> tracker -> snapshot for the behaviour.

Layer: control

:meth:`PerceptionLoop.step` handles one frame and is meant to be called over and over from
its own worker thread (never from the event loop that runs the drive watchdog); it only
blocks while waiting for the next frame, at most the configured timeout. Any other thread
reads the result with :meth:`PerceptionLoop.snapshot`, which never blocks.

Fail-safe: a failed camera, a stalled camera or a failed model publishes a faulted snapshot
without tracks or floor, and the tracker starts over once frames come back, so nothing seen
before the gap is trusted after it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from jetank.domain.perception import PerceptionFault, PerceptionSnapshot
from jetank.errors import CameraError, DriverClosedError

if TYPE_CHECKING:
    from jetank.config.perception import PerceptionConfig
    from jetank.domain.models import Frame
    from jetank.interfaces.analyzer import FrameAnalyzer
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.frame_source import FrameSource
    from jetank.interfaces.tracker import ObjectTracker

logger = logging.getLogger(__name__)

#: Longest fault detail kept in a snapshot; enough for the page, short enough for a log line.
_MAX_DETAIL = 200


class PerceptionLoop:
    """:class:`~jetank.interfaces.PerceptionFeed` that analyses the newest frames.

    Args:
        frames: Where frames come from; not owned.
        analyzer: The camera model; not owned.
        tracker: Follows detections from frame to frame; owned and reset on faults.
        clock: Same time base as the frames' timestamps.
        config: How old a result may be before it is stale.
        frame_timeout_s: Longest wait for a new frame before reporting a stalled camera.

    Raises:
        ValueError: ``frame_timeout_s`` is not positive.
    """

    def __init__(
        self,
        frames: FrameSource,
        analyzer: FrameAnalyzer,
        tracker: ObjectTracker,
        clock: Clock,
        config: PerceptionConfig,
        frame_timeout_s: float,
    ) -> None:
        if frame_timeout_s <= 0:
            raise ValueError("frame_timeout_s must be positive")
        self._frames = frames
        self._analyzer = analyzer
        self._tracker = tracker
        self._clock = clock
        self._max_age_s = config.max_age_s
        self._frame_timeout_s = frame_timeout_s
        self._previous: Frame | None = None
        self._faulted = False
        # Replaced as a whole (never mutated), so readers in other threads always see a
        # complete result without a lock.
        self._latest = PerceptionSnapshot(taken_s=clock.monotonic(), max_age_s=self._max_age_s)

    def snapshot(self) -> PerceptionSnapshot:
        latest = self._latest
        return latest.model_copy(update={"taken_s": max(latest.taken_s, self._clock.monotonic())})

    def step(self) -> PerceptionSnapshot:
        """Wait for the next frame, analyse it and publish the result.

        Returns:
            The published snapshot: tracks and floor of the new frame, or a fault.
        """
        try:
            frame = self._frames.next_frame(self._previous, self._frame_timeout_s)
        except (CameraError, DriverClosedError) as exc:
            return self._fail(PerceptionFault.CAMERA_FAILED, str(exc))
        if frame is None:
            return self._fail(
                PerceptionFault.CAMERA_STALLED, f"no new frame for {self._frame_timeout_s:g} s"
            )
        self._previous = frame
        try:
            analysis = self._analyzer.analyze(frame)
        except Exception as exc:  # a model that cannot run must stop the robot, not the thread
            return self._fail(PerceptionFault.ANALYZER_FAILED, f"{type(exc).__name__}: {exc}")
        if self._faulted:
            logger.info("perception: recovered")
            self._faulted = False
        tracks = self._tracker.update(analysis.detections, frame.timestamp_s)
        now = max(frame.timestamp_s, self._clock.monotonic())  # never "before" the capture
        return self._publish(
            PerceptionSnapshot(
                taken_s=now,
                frame_s=frame.timestamp_s,
                analysed_s=now,
                tracks=tuple(tracks),
                floor=analysis.floor,
                max_age_s=self._max_age_s,
                frames_analysed=self._latest.frames_analysed + 1,
            )
        )

    def halt(self, detail: str) -> PerceptionSnapshot:
        """Publish that perception has stopped (shut down or crashed); offers no target.

        Logged at info level: a crash is logged with its traceback by whoever caught it.

        Args:
            detail: Why, for the log and the page.
        """
        return self._fail(PerceptionFault.STOPPED, detail, logging.INFO)

    def _fail(
        self, fault: PerceptionFault, detail: str, level: int = logging.ERROR
    ) -> PerceptionSnapshot:
        if not self._faulted or self._latest.fault is not fault:
            logger.log(level, "perception: %s: %s", fault.value, detail)
        self._faulted = True
        self._tracker.reset()
        latest = self._latest
        return self._publish(
            latest.model_copy(
                update={
                    "taken_s": max(latest.taken_s, self._clock.monotonic()),
                    "tracks": (),
                    "floor": None,
                    "fault": fault,
                    "fault_detail": detail[:_MAX_DETAIL],
                }
            )
        )

    def _publish(self, snapshot: PerceptionSnapshot) -> PerceptionSnapshot:
        self._latest = snapshot
        return snapshot
