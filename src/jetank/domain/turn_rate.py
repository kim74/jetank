"""
Turn-rate calibration: how many degrees per second the robot turns for a given command.

Layer: domain

Without an IMU or wheel encoders, the camera is the only way to know how far the robot has
turned. The robot turns in place at a fixed command; each time the toy's centre passes the
target position in the image, the robot is facing the same way again. The time between two
such crossings is one full turn. Crossing times are interpolated between frames by their
capture time, so the perception delay cancels out.

Positive ``angular`` turns the robot left (counter-clockwise from above). Turning left moves
the scene, and so the toy, to the right in the image.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from jetank.domain.detection import Track

_VALUE_OBJECT: Final = ConfigDict(frozen=True, extra="forbid")

#: Degrees in one full turn.
FULL_TURN_DEG: Final = 360.0


class TurnDirection(str, Enum):
    """Which way the robot turns, seen from above."""

    LEFT = "left"
    RIGHT = "right"

    @property
    def sign(self) -> float:
        """Sign of the ``angular`` command: +1 left, -1 right."""
        return 1.0 if self is TurnDirection.LEFT else -1.0


class Sighting(BaseModel):
    """Where one tracked toy was in one frame.

    Attributes:
        track_id: The tracker's ID; only sightings of the same track are compared.
        x: Horizontal centre of the box, 0 (left edge) to 1 (right edge).
        frame_s: Capture time of the frame (monotonic seconds).
    """

    model_config = _VALUE_OBJECT

    track_id: int
    x: float = Field(ge=0.0, le=1.0)
    frame_s: float = Field(ge=0.0)

    @classmethod
    def of(cls, track: Track, frame_s: float) -> Sighting:
        """The sighting of ``track`` in the frame captured at ``frame_s``."""
        return cls(track_id=track.track_id, x=track.box.center[0], frame_s=frame_s)


def crossing_s(
    before: Sighting,
    after: Sighting,
    target_x: float,
    direction: TurnDirection,
    max_gap_s: float,
) -> float | None:
    """When the toy passed ``target_x`` between two sightings, or ``None`` if it did not.

    Only a crossing in the direction the turn moves the toy counts (left turn: toy moves
    right), so jitter back and forth is not counted twice in a row.

    Args:
        before: The earlier sighting.
        after: The later sighting.
        target_x: Image position that counts as straight ahead.
        direction: Which way the robot is turning.
        max_gap_s: Sightings further apart than this are not interpolated.

    Returns:
        The interpolated capture time of the crossing, in monotonic seconds.
    """
    if before.track_id != after.track_id:
        return None
    gap_s = after.frame_s - before.frame_s
    if not 0.0 < gap_s <= max_gap_s:
        return None
    if direction is TurnDirection.LEFT:
        crossed = before.x < target_x <= after.x
    else:
        crossed = before.x > target_x >= after.x
    if not crossed:
        return None
    fraction = (target_x - before.x) / (after.x - before.x)
    return before.frame_s + fraction * gap_s


class TurnRateResult(BaseModel):
    """One measured full turn.

    Attributes:
        recorded_at: When it was measured (local time with offset).
        note: Free text, e.g. the floor (``carpet``, ``hard floor``) or ``on cable``.
        direction: Which way the robot turned.
        turn_command: The ``angular`` command's size, ``0..1``, before ``max_speed``.
        forward: Forward command added to the turn; 0 = in place, more = a forward arc.
        max_speed: The drive limit the turn ran under: ``drive.max_turn_speed`` when turning
            on the spot (if set), else ``drive.max_speed``.
        period_s: Time for one full turn.
    """

    model_config = _VALUE_OBJECT

    recorded_at: AwareDatetime
    note: str = ""
    direction: TurnDirection
    turn_command: float = Field(gt=0.0, le=1.0)
    forward: float = Field(default=0.0, ge=0.0, le=1.0)
    max_speed: float = Field(gt=0.0, le=1.0)
    period_s: float = Field(gt=0.0)

    @property
    def track_power(self) -> float:
        """Fraction of full motor power of the turn part: ``turn_command * max_speed``.

        On an arc the outer track gets more and the inner less (see ``forward``).
        """
        return self.turn_command * self.max_speed

    @property
    def rate_dps(self) -> float:
        """Turn rate in degrees per second."""
        return FULL_TURN_DEG / self.period_s
