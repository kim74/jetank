"""
A capture thread that always holds the newest camera frame.

Layer: drivers

Implements :class:`~jetank.interfaces.FrameSource` on top of any
:class:`~jetank.interfaces.Camera`. Only this thread ever calls ``camera.read()``, so a slow
or hung camera blocks nobody else: readers wait with a timeout and see a stall as "no new
frame". Older frames are simply replaced, never queued.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

from jetank.errors import CameraError, DriverClosedError

if TYPE_CHECKING:
    from types import TracebackType

    from jetank.domain.models import Frame
    from jetank.interfaces.camera import Camera

logger = logging.getLogger(__name__)


class FrameGrabber:
    """Reads ``camera`` in a background thread and hands out the newest frame.

    Args:
        camera: Frame source; owned by the caller, who closes it *after* this grabber.
        min_period_s: Shortest time between two reads in seconds. A real camera paces
            itself; this keeps a camera that returns at once (the fake) from spinning.
        join_timeout_s: How long :meth:`close` waits for the thread; a read that hangs
            longer is abandoned (the thread is a daemon).

    Raises:
        ValueError: A negative period or timeout.
    """

    def __init__(
        self, camera: Camera, min_period_s: float = 0.0, join_timeout_s: float = 0.5
    ) -> None:
        if min_period_s < 0 or join_timeout_s < 0:
            raise ValueError("min_period_s and join_timeout_s must not be negative")
        self._camera = camera
        self._min_period_s = min_period_s
        self._join_timeout_s = join_timeout_s
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._latest: Frame | None = None
        self._failure: BaseException | None = None
        self._closed = False
        self._thread: threading.Thread | None = None

    def start(self) -> FrameGrabber:
        """Start capturing. Returns ``self`` so it can be used in a ``with`` statement.

        Raises:
            DriverClosedError: The grabber is closed.
        """
        if self._closed:
            raise DriverClosedError("frame grabber is closed")
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
            self._thread.start()
        return self

    def __enter__(self) -> FrameGrabber:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def failed(self) -> bool:
        """True once the camera has failed; capture does not recover."""
        return self._failure is not None

    def latest(self) -> Frame | None:
        with self._condition:
            self._raise_if_unusable()
            return self._latest

    def next_frame(self, previous: Frame | None, timeout_s: float) -> Frame | None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with self._condition:
            while True:
                self._raise_if_unusable()
                if self._latest is not None and self._latest is not previous:
                    return self._latest
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def close(self) -> None:
        """Stop the thread and wake every reader; does not close the camera. Idempotent."""
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            self._condition.notify_all()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(self._join_timeout_s)
            if thread.is_alive():
                logger.warning("camera read still blocked after close; abandoning the thread")

    def _raise_if_unusable(self) -> None:
        if self._closed:
            raise DriverClosedError("frame grabber is closed")
        if self._failure is not None:
            raise CameraError(f"camera failed: {self._failure}") from self._failure

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                frame = self._camera.read()
            except Exception as exc:  # cv2.error too: any failure ends capture for good
                if self._stop.is_set():
                    return  # the owner closed the camera under a read during shutdown
                logger.error("camera failed, capture stopped: %s", exc)
                with self._condition:
                    self._failure = exc
                    self._condition.notify_all()
                return
            with self._condition:
                self._latest = frame
                self._condition.notify_all()
            remaining = self._min_period_s - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)
