"""
"Face the toy" decisions: which toy, which way to turn and for how long (M2).

Layer: domain

Pure functions; :class:`~jetank.control.facing.FaceTarget` applies them over time.
Positive ``angular`` turns the robot left (counter-clockwise from above, as in
:class:`~jetank.domain.models.DriveCommand`). A toy left of the target position has a positive
offset and so turns the robot left, toward it.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from collections.abc import Iterable

    from jetank.config.facing import FacingConfig
    from jetank.domain.detection import Track

_VALUE_OBJECT: Final = ConfigDict(frozen=True, extra="forbid")


class FacingOutcome(str, Enum):
    """How a "face the toy" attempt ended."""

    CENTRED = "centred"
    """The toy is straight ahead."""
    LOST = "lost"
    """No confirmed toy for ``lost_timeout_s``."""
    TIMED_OUT = "timed_out"
    """``time_limit_s`` or ``max_pulses`` used up."""
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""
    STALLED = "stalled"
    """Pulses did not move the toy in the image: the robot is stuck (e.g. carpet)."""


class TurnPulse(BaseModel):
    """One turn, in place or on a forward arc: command and duration.

    Attributes:
        angular: Turn command, ``-1..1``; positive turns left.
        linear: Forward command, ``0..1``; 0 turns in place.
        duration_s: How long to turn before stopping to look again.
    """

    model_config = _VALUE_OBJECT

    angular: float = Field(ge=-1.0, le=1.0)
    linear: float = Field(default=0.0, ge=0.0, le=1.0)
    duration_s: float = Field(gt=0.0)

    @property
    def command(self) -> DriveCommand:
        """The drive command for this pulse."""
        return DriveCommand(linear=self.linear, angular=self.angular)


def offset_of(track: Track, target_x: float) -> float:
    """Horizontal offset of the toy from the target position; positive = toy is to the left."""
    return target_x - track.box.center[0]


def pulse_for(offset: float, config: FacingConfig) -> TurnPulse | None:
    """The pulse that turns toward a toy at ``offset``, or ``None`` if it is centred.

    The length grows with the offset (``pulse_s_per_offset``), within the configured limits,
    so a toy at the edge of the image is reached in a few pulses and one near the middle is
    nudged.
    """
    if abs(offset) <= config.dead_band:
        return None
    duration_s = min(
        config.max_pulse_s, max(config.min_pulse_s, abs(offset) * config.pulse_s_per_offset)
    )
    return TurnPulse(
        angular=math.copysign(config.turn_speed, offset),
        linear=config.turn_forward,
        duration_s=duration_s,
    )


def pulse_progress(offset_before: float, offset_after: float, duration_s: float) -> float:
    """How fast a pulse moved the toy toward the target, in image widths per second.

    Positive when the toy moved toward (or past) the target, negative when it moved away;
    near zero when the robot did not turn.

    Args:
        offset_before: Offset when the pulse started; not zero (a centred toy gets no pulse).
        offset_after: Offset seen after the pulse, once the robot settled.
        duration_s: How long the pulse turned the robot; positive.
    """
    moved = (offset_before - offset_after) * math.copysign(1.0, offset_before)
    return moved / duration_s


def choose_target(tracks: Iterable[Track], label: str, previous_id: int | None) -> Track | None:
    """The toy to face among confirmed tracks: the one followed so far, else the nearest.

    Nearest means the lowest bottom edge in the image (largest ``y2``), which is the closest
    on a flat floor. Unconfirmed tracks are never chosen.

    Args:
        tracks: Tracks of one snapshot.
        label: Only tracks with this label count, e.g. ``toy_animal``.
        previous_id: Track ID chosen last time, to stay with the same toy.
    """
    candidates = [t for t in tracks if t.confirmed and t.label == label]
    same = next((t for t in candidates if t.track_id == previous_id), None)
    if same is not None:
        return same
    return max(candidates, key=lambda t: t.box.y2, default=None)
