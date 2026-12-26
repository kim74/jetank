"""
What the camera model sees in one frame: the objects found and where the floor is.

Layer: domain

A :class:`PerceptionSnapshot` is what the behaviour reads: the tracks and floor of the newest
analysed frame, how old they are, and whether perception has failed. Old or failed results
never offer a target.

The floor is a coarse grid of booleans over the whole frame (row 0 at the top), at the
model's mask resolution (e.g. 120 x 160 for a 640 x 480 frame). It is what the free-space
scan reads later: in each column, the first non-floor cell from the bottom is the nearest
obstacle in that direction.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from jetank.domain.detection import Detection, Track

_ARRAYS: Final = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)


class NetworkOutputs(BaseModel):
    """The output tensors of one network run, by the network's output name.

    Attributes:
        tensors: ``float32`` arrays, e.g. ``{"output0": (1, 38, 8400), "output1": (1, 32,
            160, 160)}`` for a YOLO segmentation model.
    """

    model_config = _ARRAYS

    tensors: dict[str, NDArray[np.float32]] = Field(min_length=1)

    def with_rank(self, rank: int) -> NDArray[np.float32]:
        """The one output with ``rank`` dimensions.

        Raises:
            ValueError: No output, or more than one, has that many dimensions.
        """
        found = [t for t in self.tensors.values() if t.ndim == rank]
        if len(found) != 1:
            shapes = [t.shape for t in self.tensors.values()]
            raise ValueError(f"expected one output with {rank} dimensions, got shapes {shapes}")
        return found[0]

    def has_rank(self, rank: int) -> bool:
        """Whether some output has ``rank`` dimensions."""
        return any(t.ndim == rank for t in self.tensors.values())


class FloorMask(BaseModel):
    """Which parts of the frame show drivable floor.

    Attributes:
        cells: ``bool`` array ``(rows, columns)`` covering the frame; ``True`` = floor.
    """

    model_config = _ARRAYS

    cells: NDArray[np.bool_]

    @field_validator("cells")
    @classmethod
    def _check_cells(cls, value: NDArray[np.bool_]) -> NDArray[np.bool_]:
        if not isinstance(value, np.ndarray) or value.dtype != np.bool_:
            raise ValueError("floor cells must be a bool numpy array")
        if value.ndim != 2 or 0 in value.shape:
            raise ValueError(f"floor cells must be a non-empty 2-D array, got {value.shape}")
        return value

    @property
    def fraction(self) -> float:
        """Share of the frame that is floor, 0..1."""
        return float(self.cells.mean())


class FrameAnalysis(BaseModel):
    """Everything the model found in one frame.

    Attributes:
        timestamp_s: Capture time of the frame (monotonic seconds), so stale results show.
        detections: Objects found, best first; the floor is not among them.
        floor: Where the floor is, or ``None`` if the model does not segment the floor.
    """

    model_config = _ARRAYS

    timestamp_s: float = Field(ge=0.0)
    detections: tuple[Detection, ...] = ()
    floor: FloorMask | None = None


class PerceptionFault(str, Enum):
    """Why perception currently has no valid result."""

    CAMERA_FAILED = "camera_failed"
    """The camera reported an error; it does not recover by itself."""
    CAMERA_STALLED = "camera_stalled"
    """No new frame arrived in time (e.g. a hung capture pipeline)."""
    ANALYZER_FAILED = "analyzer_failed"
    """The model could not be run on the newest frame."""
    STOPPED = "stopped"
    """Perception is not running: shut down, or its worker crashed."""


class PerceptionSnapshot(BaseModel):
    """The newest perception result, as seen at one moment.

    Attributes:
        taken_s: When the snapshot was taken (monotonic seconds).
        frame_s: Capture time of the frame behind ``tracks`` and ``floor``; ``None`` until a
            frame has been analysed.
        analysed_s: When that frame's analysis finished; ``None`` exactly when ``frame_s`` is.
        tracks: Objects followed across frames, oldest first; empty while faulted.
        floor: Where the floor was in that frame; ``None`` while faulted or without a floor model.
        fault: Why there is no valid result, or ``None``.
        fault_detail: Human-readable cause of ``fault``; empty without a fault.
        max_age_s: Results older than this (from capture) are stale.
        frames_analysed: Frames analysed since start, to measure the frame rate.
    """

    model_config = _ARRAYS

    taken_s: float = Field(ge=0.0)
    frame_s: float | None = Field(default=None, ge=0.0)
    analysed_s: float | None = Field(default=None, ge=0.0)
    tracks: tuple[Track, ...] = ()
    floor: FloorMask | None = None
    fault: PerceptionFault | None = None
    fault_detail: str = ""
    max_age_s: float = Field(gt=0.0)
    frames_analysed: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _check_consistency(self) -> PerceptionSnapshot:
        if (self.frame_s is None) != (self.analysed_s is None):
            raise ValueError("frame_s and analysed_s must both be set or both be None")
        if (
            self.frame_s is not None
            and self.analysed_s is not None
            and not self.frame_s <= self.analysed_s <= self.taken_s
        ):
            raise ValueError("need frame_s <= analysed_s <= taken_s")
        if self.fault is None and self.fault_detail:
            raise ValueError("fault_detail needs a fault")
        if self.fault is not None and (self.tracks or self.floor is not None):
            raise ValueError("a faulted snapshot carries no tracks and no floor")
        return self

    @property
    def age_s(self) -> float:
        """Seconds from capture of the analysed frame to ``taken_s``; infinite without one."""
        return math.inf if self.frame_s is None else self.taken_s - self.frame_s

    @property
    def latency_s(self) -> float | None:
        """Seconds from capture to the end of analysis, or ``None`` without a frame."""
        if self.frame_s is None or self.analysed_s is None:
            return None
        return self.analysed_s - self.frame_s

    @property
    def stale(self) -> bool:
        """True when there is no result yet or it is older than ``max_age_s``."""
        return self.age_s > self.max_age_s

    @property
    def usable(self) -> bool:
        """True when the result is fresh and perception has not failed."""
        return self.fault is None and not self.stale

    @property
    def seen(self) -> tuple[Track, ...]:
        """Tracks seen in this very frame, confirmed or not.

        ``tracks`` also holds objects the tracker only remembers (``tracker.max_age_s``).
        """
        if self.frame_s is None:
            return ()
        return tuple(track for track in self.tracks if track.last_seen_s >= self.frame_s)

    @property
    def targets(self) -> tuple[Track, ...]:
        """Confirmed tracks the behaviour may act on; empty when stale or faulted (fail-safe)."""
        if not self.usable:
            return ()
        return tuple(track for track in self.tracks if track.confirmed)
