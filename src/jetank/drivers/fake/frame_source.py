"""
Scripted frame source for deterministic tests of frame consumers.

Layer: drivers (fake)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from jetank.errors import CameraError, DriverClosedError

if TYPE_CHECKING:
    from jetank.domain.models import Frame


@dataclass
class FakeFrameSource:
    """:class:`~jetank.interfaces.FrameSource` that hands out prepared results in order.

    Each :meth:`next_frame` takes the next entry of ``script``: a frame is returned, ``None``
    acts like a timeout (stalled camera), and a :class:`CameraError` is raised and then sticks,
    like a real failed camera. Once the script is used up, every call times out. It never
    waits.

    Attributes:
        script: What the next calls return, in order.
        waits: The ``(previous, timeout_s)`` of every :meth:`next_frame` call.
        closed: Whether :meth:`close` was called.
    """

    script: list[Frame | CameraError | None] = field(default_factory=list)
    waits: list[tuple[Frame | None, float]] = field(default_factory=list)
    closed: bool = False
    _latest: Frame | None = field(default=None, init=False, repr=False)
    _failure: CameraError | None = field(default=None, init=False, repr=False)

    def latest(self) -> Frame | None:
        self._raise_if_unusable()
        return self._latest

    def next_frame(self, previous: Frame | None, timeout_s: float) -> Frame | None:
        self._raise_if_unusable()
        self.waits.append((previous, timeout_s))
        step = self.script.pop(0) if self.script else None
        if isinstance(step, CameraError):
            self._failure = step
            raise CameraError(f"camera failed: {step}")
        if step is not None:
            self._latest = step
        return step

    def close(self) -> None:
        self.closed = True

    def _raise_if_unusable(self) -> None:
        if self.closed:
            raise DriverClosedError("frame source is closed")
        if self._failure is not None:
            raise CameraError(f"camera failed: {self._failure}")
