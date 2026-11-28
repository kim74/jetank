"""
Port for the newest camera frame, shared by everyone who needs images.

Layer: interfaces

One capture thread keeps the newest frame; the live video, the camera model and the scene
recorder all read from it, so none of them can block another or the control loop, and the
camera is captured even when nobody watches the video.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from jetank.domain.models import Frame


@runtime_checkable
class FrameSource(Protocol):
    def latest(self) -> Frame | None:
        """The newest frame without waiting, or ``None`` if none has been captured yet.

        Raises:
            CameraError: The camera has failed; it does not recover.
            DriverClosedError: The source is closed.
        """
        ...

    def next_frame(self, previous: Frame | None, timeout_s: float) -> Frame | None:
        """Wait for a frame newer than ``previous`` and return the newest one.

        Frames captured in between are skipped, so a slow reader always gets a fresh image.

        Args:
            previous: The frame the caller already has, or ``None`` to take any frame.
            timeout_s: Longest wait in seconds.

        Returns:
            The newest frame, or ``None`` if no newer one arrived within ``timeout_s`` (the
            camera may have stalled).

        Raises:
            CameraError: The camera has failed; it does not recover.
            DriverClosedError: The source is closed.
        """
        ...

    def close(self) -> None:
        """Stop capturing and wake every waiting reader. Idempotent."""
        ...
