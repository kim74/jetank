"""
Whether a toy can be grasped the way it lies, and the way round to its end if not.

Layer: domain

Pure functions; :class:`~jetank.control.detour.DriveDetour` carries the detour out. Turns are in
degrees, positive = to the left, like :class:`~jetank.domain.models.DriveCommand`.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from jetank.config.reposition import RepositionConfig
    from jetank.domain.lie import ToyLie


class LieVerdict(str, Enum):
    """What the way a toy lies means for grasping it."""

    END_ON = "end_on"
    """Near enough to end-on: grasp it."""
    ROUND = "round"
    """About as long as it is wide: no end to go to, grasp it from here."""
    ACROSS = "across"
    """The jaws would have to close along the body: drive round to its end."""
    UNCLEAR = "unclear"
    """The readings disagree about the direction."""


def judge_lie(lie: ToyLie, config: RepositionConfig) -> LieVerdict:
    """What to do about a toy that lies like ``lie``."""
    if lie.elongation < config.min_elongation:
        return LieVerdict.ROUND
    if lie.agreement < config.min_agreement:
        return LieVerdict.UNCLEAR
    return LieVerdict.ACROSS if lie.off_deg > config.max_off_deg else LieVerdict.END_ON


class Detour(BaseModel):
    """Turn on the spot, drive straight, turn back towards the toy.

    Attributes:
        turn_out_deg: First turn, away from the toy.
        drive_cm: Straight drive.
        turn_back_deg: Second turn, which faces the toy again.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    turn_out_deg: float = Field(ge=-180.0, le=180.0)
    drive_cm: float = Field(gt=0.0)
    turn_back_deg: float = Field(ge=-180.0, le=180.0)


def plan_detour(lie: ToyLie, config: RepositionConfig) -> Detour | None:
    """The shorter way to a place in line with the toy's body, ``standoff_cm`` from it.

    A way longer than ``max_drive_cm`` is cut short: the robot then looks again from there.

    Returns:
        The detour, or ``None`` if both ways come closer to the toy than ``clearance_cm``.
    """
    # Seen from the middle the robot turns around: x to the right, y ahead.
    toy_x, toy_y = lie.right_cm, lie.ahead_cm + config.turn_centre_cm
    axis = math.radians(lie.axis_deg)
    ways = []
    for end in (-1.0, 1.0):
        x = toy_x - end * config.standoff_cm * math.sin(axis)
        y = toy_y + end * config.standoff_cm * math.cos(axis)
        length = math.hypot(x, y)
        if length == 0.0:
            continue
        drive = min(length, config.max_drive_cm)
        x, y = x * drive / length, y * drive / length
        if _distance_to_way(toy_x, toy_y, x, y) >= config.clearance_cm:
            ways.append((drive, x, y))
    if not ways:
        return None
    drive, x, y = min(ways)
    turn_out = _heading(x, y)
    return Detour(
        turn_out_deg=turn_out,
        drive_cm=drive,
        turn_back_deg=_wrap(_heading(toy_x - x, toy_y - y) - turn_out),
    )


def _heading(x: float, y: float) -> float:
    return -math.degrees(math.atan2(x, y))


def _wrap(angle_deg: float) -> float:
    return (angle_deg + 180.0) % 360.0 - 180.0


def _distance_to_way(px: float, py: float, x: float, y: float) -> float:
    """Distance of point ``p`` from the straight way from the origin to ``(x, y)``."""
    along = (px * x + py * y) / (x * x + y * y)
    along = min(1.0, max(0.0, along))
    return math.hypot(px - along * x, py - along * y)
