"""
Where the drop-off is, worked out from its marker, and how to drive there (M5).

Layer: domain
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

from jetank.domain.lie import view_ray
from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from jetank.config.deliver import DeliverConfig
    from jetank.config.reposition import FloorViewConfig
    from jetank.domain.detection import BoundingBox

#: Detection label of the drop-off's marker.
DROP_OFF_LABEL: Final = "drop_off"


class DeliveryOutcome(str, Enum):
    """What became of a toy that was to be delivered."""

    DELIVERED = "delivered"
    """Put down in front of the marker."""
    TOY_LOST = "toy_lost"
    """The jaws were empty on arrival."""
    NOT_REACHED = "not_reached"
    """The marker was not found or not reached; the toy was put down where the robot was."""
    FAILED = "failed"
    """Putting it down failed (servo)."""


class DropOffSighting(BaseModel):
    """Where the marker stands.

    Attributes:
        distance_cm: From the robot's front edge, along the floor.
        bearing_deg: Direction from the camera; left positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    distance_cm: float
    bearing_deg: float = Field(ge=-180.0, le=180.0)


def locate(box: BoundingBox, marker_cm: float, view: FloorViewConfig) -> DropOffSighting | None:
    """Where a marker with this box stands, or ``None`` if the box is impossible for one.

    Only its height counts: it stands upright, so seen from the side it is narrower, not lower.
    """
    x = box.center[0]
    top, bottom = view_ray(x, box.y1, view), view_ray(x, box.y2, view)
    level_top, level_bottom = math.hypot(top[0], top[2]), math.hypot(bottom[0], bottom[2])
    if min(top[2], bottom[2]) <= 0.0:
        return None  # not in front of the robot
    height_per_cm = bottom[1] / level_bottom - top[1] / level_top
    if height_per_cm <= 0.0:
        return None
    away_cm = marker_cm / height_per_cm
    bearing = math.atan2(top[0] + bottom[0], top[2] + bottom[2])
    return DropOffSighting(
        distance_cm=away_cm * math.cos(bearing) + view.ahead_of_front_cm,
        bearing_deg=-math.degrees(bearing),
    )


def drive_to_drop_off(at: DropOffSighting, config: DeliverConfig) -> DriveCommand | None:
    """The command that drives toward the marker, or ``None`` when it is close enough."""
    left_cm = at.distance_cm - config.stop_cm
    if left_cm <= 0.0:
        return None
    share = min(1.0, left_cm / config.slow_from_cm)
    steer = config.steer_per_deg * at.bearing_deg
    return DriveCommand(
        linear=config.slow_speed + (config.speed - config.slow_speed) * share,
        angular=max(-config.max_steer, min(config.max_steer, steer)),
    )
