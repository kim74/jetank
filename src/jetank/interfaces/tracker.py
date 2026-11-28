"""
Port for following detected objects from frame to frame.

Layer: interfaces
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jetank.domain.detection import Detection, Track


@runtime_checkable
class ObjectTracker(Protocol):
    def update(self, detections: Sequence[Detection], timestamp_s: float) -> list[Track]:
        """Match the detections of one frame to the tracks; returns every track still alive.

        Args:
            detections: What was found in the frame.
            timestamp_s: Capture time of the frame (monotonic seconds, not decreasing).

        Raises:
            ValueError: ``timestamp_s`` is older than a previous frame's.
        """
        ...

    def reset(self) -> None:
        """Forget every track."""
        ...
