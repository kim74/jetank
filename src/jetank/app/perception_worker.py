"""
Runs the perception loop in its own thread, never on the event loop.

Layer: app

The camera model takes tens of milliseconds per frame on the GPU and CPU; on the event loop it
would delay the drive watchdog. The worker calls
:meth:`~jetank.control.perception_loop.PerceptionLoop.step` over and over, at most
``max_fps`` times a second, until closed. If the loop crashes, the worker publishes a
``stopped`` fault and ends; it never takes the process down. Readers use the loop's
non-blocking :meth:`~jetank.control.perception_loop.PerceptionLoop.snapshot`.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import TracebackType

    from jetank.control.perception_loop import PerceptionLoop

logger = logging.getLogger(__name__)


class PerceptionWorker:
    """Owns the thread that drives a :class:`PerceptionLoop`.

    Args:
        loop: The loop to run; its frame source, analyzer and tracker are not owned.
        max_fps: Upper limit on steps per second.
        join_timeout_s: How long :meth:`close` waits for the thread to finish its step; it
            should cover the loop's frame timeout plus one analysis.

    Raises:
        ValueError: ``max_fps`` is not positive or ``join_timeout_s`` is negative.
    """

    def __init__(self, loop: PerceptionLoop, max_fps: float, join_timeout_s: float = 2.0) -> None:
        if max_fps <= 0:
            raise ValueError("max_fps must be positive")
        if join_timeout_s < 0:
            raise ValueError("join_timeout_s must not be negative")
        self._loop = loop
        self._period_s = 1.0 / max_fps
        self._join_timeout_s = join_timeout_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False

    def start(self) -> PerceptionWorker:
        """Start the thread (once). Returns ``self``.

        Raises:
            RuntimeError: The worker was closed.
        """
        if self._closed:
            raise RuntimeError("perception worker is closed")
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
            self._thread.start()
        return self

    def __enter__(self) -> PerceptionWorker:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def running(self) -> bool:
        """True while the thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def close(self) -> None:
        """Stop the thread, wait for its step to end, publish ``stopped``. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(self._join_timeout_s)
            if thread.is_alive():
                logger.warning("perception step still running after close; abandoning it")
        self._loop.halt("perception shut down")

    def _run(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                self._loop.step()
            except Exception as exc:  # a bug must stop perception, not the robot's process
                logger.exception("perception crashed")
                self._loop.halt(f"perception crashed: {type(exc).__name__}: {exc}")
                return
            remaining = self._period_s - (time.monotonic() - started)
            if remaining > 0:
                self._stop.wait(remaining)
