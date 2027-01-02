"""
How a toy lies on the floor: where it is, and which way its body points.

Layer: domain

The camera looks at the floor at a slant, so a body pointing away from the robot looks shorter
than it is, and turned more "across". Only its length is foreshortened, not its thickness: seen
from any side a rounded body is as thick as it is wide. Flattening the outline onto the floor
would therefore stretch a thick toy away from the robot (2027-01-02: a cow lying across came out
as nearly end-on). Instead the outline is taken as that of an ellipsoid, as high as it is wide:
then only the long axis of its image has to be corrected.

Headings are in degrees, 0 = straight ahead of the robot, positive = to the left.
"""

from __future__ import annotations

import logging
import math
import statistics
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jetank.config.reposition import FloorViewConfig
    from jetank.domain.detection import BodyShape

logger = logging.getLogger(__name__)

#: Mean length of the looks' doubled directions below which they contradict each other: two
#: looks may differ by up to 70 degrees.
_MIN_LOOK_AGREEMENT: Final = math.cos(math.radians(70.0))
#: Step for the numerical derivative of the lens, in image widths.
_STEP: Final = 1e-4
#: Rays flatter than this (radians below the horizon) do not meet the floor usefully.
_MIN_DEPRESSION: Final = math.radians(2.0)

_Vector = tuple[float, float, float]


class ToyLie(BaseModel):
    """Where a toy lies and which way its body points.

    Attributes:
        right_cm: Right of the robot's middle line.
        ahead_cm: In front of the robot's front edge.
        axis_deg: Heading of the body's long axis, in (-90, 90]; which end is the head is unknown.
        sight_deg: Heading of the line of sight to the toy.
        off_deg: Angle between that axis and the line of sight: 0 = end-on, 90 = across.
        elongation: Length of the body's core divided by its width.
        agreement: How well several readings agree on the axis, 0..1; 1 for a single one, 0 if
            nothing tells the axis (a rectangle instead of an outline).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    right_cm: float
    ahead_cm: float
    axis_deg: float = Field(gt=-90.0, le=90.0)
    sight_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    off_deg: float = Field(ge=0.0, le=90.0)
    elongation: float = Field(ge=1.0)
    agreement: float = Field(default=1.0, ge=0.0, le=1.0)


def lie_of(body: BodyShape, view: FloorViewConfig) -> ToyLie | None:
    """How the toy lies whose body looks like ``body``; ``None`` if it is not on the floor."""
    ray = view_ray(body.center.x, body.center.y, view)
    right, down, ahead = ray
    level = math.hypot(right, ahead)
    depression = math.atan2(down, level)
    if depression < _MIN_DEPRESSION or level == 0.0:
        return None
    # Two directions square to the ray: level to the right, and up (= away along the floor).
    sideways: _Vector = (ahead / level, 0.0, -right / level)
    up: _Vector = (right * down / level, -level, ahead * down / level)
    by_x = _derivative(body, view, 1.0, 0.0)
    by_y = _derivative(body, view, 0.0, 1.0)
    sx, sy = _dot(sideways, by_x), _dot(sideways, by_y)
    ux, uy = _dot(up, by_x), _dot(up, by_y)
    vx, vy, cov = body.var_x, body.var_y, body.cov_xy
    ss = sx * sx * vx + 2 * sx * sy * cov + sy * sy * vy
    uu = ux * ux * vx + 2 * ux * uy * cov + uy * uy * vy
    su = sx * ux * vx + (sx * uy + sy * ux) * cov + sy * uy * vy
    middle, spread = (ss + uu) / 2, math.hypot((ss - uu) / 2, su)
    width2 = max(middle - spread, 1e-12)
    angle = 0.5 * math.atan2(2 * su, ss - uu)  # of the long axis, from sideways towards up
    axis_side, axis_away = math.cos(angle), math.sin(angle) / math.sin(depression)
    length2 = width2 + 2 * spread * (axis_side**2 + axis_away**2)
    off = math.degrees(math.atan2(abs(axis_side), abs(axis_away)))
    sight = -math.degrees(math.atan2(right, ahead))
    axis = sight - math.degrees(math.atan2(axis_side, axis_away))
    scale = (view.height_cm - view.body_height_cm) / down
    return ToyLie(
        right_cm=right * scale,
        ahead_cm=ahead * scale + view.ahead_of_front_cm,
        axis_deg=half_turn(axis),
        sight_deg=sight,
        off_deg=min(90.0, off),
        elongation=max(1.0, math.sqrt(length2 / width2)),
        agreement=0.0 if body.rectangle else 1.0,
    )


def combine(lies: Sequence[ToyLie]) -> ToyLie:
    """One lie from several readings of a toy the robot stood still in front of.

    Readings that tell no axis only count against the agreement.

    Raises:
        ValueError: ``lies`` is empty.
    """
    if not lies:
        raise ValueError("no readings to combine")
    # Axes repeat every 180 deg, so their mean is taken on the doubled angles.
    cos = statistics.fmean(r.agreement * math.cos(math.radians(2 * r.axis_deg)) for r in lies)
    sin = statistics.fmean(r.agreement * math.sin(math.radians(2 * r.axis_deg)) for r in lies)
    telling = [lie for lie in lies if lie.agreement > 0.0] or lies
    return ToyLie(
        right_cm=statistics.median(lie.right_cm for lie in lies),
        ahead_cm=statistics.median(lie.ahead_cm for lie in lies),
        axis_deg=half_turn(math.degrees(math.atan2(sin, cos)) / 2),
        sight_deg=statistics.median(lie.sight_deg for lie in lies),
        off_deg=statistics.median(lie.off_deg for lie in telling),
        elongation=statistics.median(lie.elongation for lie in telling),
        agreement=min(1.0, math.hypot(cos, sin)),
    )


def bearing_of(lie: ToyLie, turn_centre_cm: float) -> float:
    """Direction to the toy from the point the robot turns around, left positive, in degrees."""
    return -math.degrees(math.atan2(lie.right_cm, lie.ahead_cm + turn_centre_cm))


class Look(BaseModel):
    """How a toy lay in one look, and which way the robot faced then.

    Attributes:
        heading_deg: The robot's heading, left positive, from any fixed direction.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    lie: ToyLie
    heading_deg: float


def merge_looks(looks: Sequence[Look]) -> ToyLie:
    """The last look, with the axis that all the looks from different places agree on best.

    Legs that stick out make an outline wider, so every look takes the toy to lie more across
    than it does (2027-01-02: a cow by 10-40 degrees). Seen from about a quarter turn further
    round, the same error points the other way, so it mostly cancels out in the mean.

    Looks that tell no axis are left out. If the rest contradict each other (one of them is
    wrong, or the toy has moved), only the last look counts.

    Raises:
        ValueError: ``looks`` is empty.
    """
    if not looks:
        raise ValueError("no looks to merge")
    last = looks[-1]
    telling = [look for look in looks if look.lie.agreement > 0.0]
    if len(telling) < 2 or last.lie.agreement == 0.0:
        return last.lie
    doubled = [math.radians(2 * (look.lie.axis_deg + look.heading_deg)) for look in telling]
    cos, sin = statistics.fmean(map(math.cos, doubled)), statistics.fmean(map(math.sin, doubled))
    if math.hypot(cos, sin) < _MIN_LOOK_AGREEMENT:
        return last.lie
    axis = math.degrees(math.atan2(sin, cos)) / 2 - last.heading_deg
    off = abs(half_turn(last.lie.sight_deg - axis))
    logger.info(
        "lie: %.0f deg from end-on in the last look, %.0f in %d looks together",
        last.lie.off_deg,
        off,
        len(telling),
    )
    return last.lie.model_copy(update={"axis_deg": half_turn(axis), "off_deg": off})


def half_turn(axis_deg: float) -> float:
    """The same axis as a heading in (-90, 90]."""
    return 90.0 - (90.0 - axis_deg) % 180.0


def reach_per_drop(y: float, view: FloorViewConfig) -> float | None:
    """How far ahead something in the middle column at ``y`` is, per cm it is below the camera.

    Returns:
        The ratio, or ``None`` at or above the horizon.
    """
    _, down, ahead = view_ray(0.5, y, view)
    return ahead / down if down > math.sin(_MIN_DEPRESSION) else None


def view_ray(x: float, y: float, view: FloorViewConfig) -> _Vector:
    """Unit vector (right, down, ahead) seen at normalised image position ``(x, y)``."""
    u, v = x - 0.5, (y - 0.5) / view.aspect
    radius = math.hypot(u, v)
    angle = radius * math.radians(view.fov_deg)
    share = math.sin(angle) / radius if radius > 0.0 else math.radians(view.fov_deg)
    right, below, along = share * u, share * v, math.cos(angle)
    pitch = math.radians(view.pitch_deg)
    return (
        right,
        below * math.cos(pitch) + along * math.sin(pitch),
        along * math.cos(pitch) - below * math.sin(pitch),
    )


def _derivative(body: BodyShape, view: FloorViewConfig, dx: float, dy: float) -> _Vector:
    x, y = body.center.x, body.center.y
    after = view_ray(x + dx * _STEP, y + dy * _STEP, view)
    before = view_ray(x - dx * _STEP, y - dy * _STEP, view)
    return (
        (after[0] - before[0]) / (2 * _STEP),
        (after[1] - before[1]) / (2 * _STEP),
        (after[2] - before[2]) / (2 * _STEP),
    )


def _dot(a: _Vector, b: _Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
