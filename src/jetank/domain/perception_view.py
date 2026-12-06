"""
What the teleop page is told about perception, to draw it over the live video.

Layer: domain

The page draws the overlay itself, so camera images (video, scenes, poses) stay clean. Boxes are
normalised to the frame (0..1, origin top-left). The floor mask travels as bits: row-major,
most significant bit first (``numpy.packbits``), base64-encoded; a 120 x 160 mask is 2400
bytes.
"""

from __future__ import annotations

import base64
import math
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from jetank.domain.perception import FloorMask, PerceptionFault, PerceptionSnapshot

if TYPE_CHECKING:
    from numpy.typing import NDArray

_MESSAGE: Final = ConfigDict(frozen=True, extra="forbid")


class TrackView(BaseModel):
    """One tracked object as the page draws it.

    Attributes:
        box: ``(x1, y1, x2, y2)``, normalised to the frame.
    """

    model_config = _MESSAGE

    track_id: int = Field(ge=1)
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    confirmed: bool
    box: tuple[float, float, float, float]


class FloorView(BaseModel):
    """The floor mask, packed for the page (see the module docstring)."""

    model_config = _MESSAGE

    rows: int = Field(ge=1)
    columns: int = Field(ge=1)
    bits: str

    @classmethod
    def of(cls, floor: FloorMask) -> FloorView:
        rows, columns = floor.cells.shape
        packed = np.packbits(floor.cells, axis=None).tobytes()
        return cls(rows=rows, columns=columns, bits=base64.b64encode(packed).decode("ascii"))

    def cells(self) -> NDArray[np.bool_]:
        """Unpack back into a ``bool`` grid (the inverse of :meth:`of`)."""
        packed = np.frombuffer(base64.b64decode(self.bits), dtype=np.uint8)
        flat = np.unpackbits(packed, count=self.rows * self.columns).astype(np.bool_)
        return flat.reshape(self.rows, self.columns)


class PerceptionView(BaseModel):
    """One ``/perception`` message.

    Attributes:
        age_ms: Milliseconds since the analysed frame was captured; ``None`` before the first.
        latency_ms: Capture to end of analysis in milliseconds; ``None`` before the first.
        fps: Frames analysed per second, measured over the last second or so.
        usable: Fresh and not faulted, i.e. confirmed tracks count as targets.
        fault / fault_detail: Why perception has no valid result, if so.
    """

    model_config = _MESSAGE

    type: Literal["perception"] = "perception"
    age_ms: float | None
    latency_ms: float | None
    fps: float = Field(ge=0.0)
    usable: bool
    fault: PerceptionFault | None
    fault_detail: str
    tracks: tuple[TrackView, ...]
    floor: FloorView | None

    @classmethod
    def of(cls, snapshot: PerceptionSnapshot, fps: float) -> PerceptionView:
        latency = snapshot.latency_s
        return cls(
            age_ms=None if math.isinf(snapshot.age_s) else round(snapshot.age_s * 1000, 1),
            latency_ms=None if latency is None else round(latency * 1000, 1),
            fps=round(fps, 1),
            usable=snapshot.usable,
            fault=snapshot.fault,
            fault_detail=snapshot.fault_detail,
            tracks=tuple(
                TrackView(
                    track_id=t.track_id,
                    label=t.label,
                    confidence=t.confidence,
                    confirmed=t.confirmed,
                    box=(t.box.x1, t.box.y1, t.box.x2, t.box.y2),
                )
                for t in snapshot.tracks
            ),
            floor=None if snapshot.floor is None else FloorView.of(snapshot.floor),
        )


class RateMeter:
    """Frames per second from a running frame counter, averaged over ``window_s``.

    Args:
        window_s: Length of the averaging window in seconds.

    Raises:
        ValueError: ``window_s`` is not positive.
    """

    def __init__(self, window_s: float = 1.0) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        self._window_s = window_s
        self._start: tuple[float, int] | None = None
        self._rate = 0.0

    def update(self, now_s: float, count: int) -> float:
        """Record the counter at ``now_s`` (monotonic seconds) and return the current rate.

        The rate is updated once a full window has passed; a counter that went backwards (the
        source was restarted) starts a new window.
        """
        if self._start is None or count < self._start[1] or now_s < self._start[0]:
            self._start = (now_s, count)
            return self._rate
        started_s, started_count = self._start
        elapsed = now_s - started_s
        if elapsed >= self._window_s:
            self._rate = (count - started_count) / elapsed
            self._start = (now_s, count)
        return self._rate
