"""
"Approach the toy" decisions: how to drive toward a toy and when it is in the grasp zone (M3).

Layer: domain

Pure functions; :class:`~jetank.control.approach.ApproachToy` applies them over time. The
distance cue is the top edge of the toy's box (``y1``), which grows as the robot gets closer.
Positive ``angular`` turns the robot left; a toy left of ``target_x`` has a positive offset.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jetank.config.approach import ApproachConfig
    from jetank.domain.detection import Track


class ApproachOutcome(str, Enum):
    """How an approach ended."""

    REACHED = "reached"
    """The toy is in the grasp zone: close enough and straight ahead."""
    OVERSHOT = "overshot"
    """The robot stopped too close (the top edge is past the grasp zone)."""
    OFF_CENTRE = "off_centre"
    """Close enough, but the toy is beside the grasp position."""
    LOST = "lost"
    """No confirmed toy for ``lost_timeout_s``."""
    TIMED_OUT = "timed_out"
    """``time_limit_s`` used up."""
    STALLED = "stalled"
    """Driving did not bring the toy closer in the image: the robot is stuck."""
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


def top_of(track: Track) -> float:
    """The toy's distance cue: the top edge of its box (larger = closer)."""
    return track.box.y1


def x_offset(track: Track, config: ApproachConfig) -> float:
    """Horizontal offset of the toy from ``target_x``; positive = toy is to the left."""
    return config.target_x - track.aim_x


def grasp_top(track: Track, config: ApproachConfig) -> float:
    """Where the top edge must be for the jaws to reach the toy: ``stop_top`` or lower.

    The top edge is the toy's far side. The body of a toy lying across the view is close to it:
    with the far side at ``stop_top`` the body is still beyond the jaws. It has to come closer,
    until the body is at ``reach_aim``, by at most ``reach_extra``. The bottom edge does not
    tell: legs or a shadow may reach toward the robot.
    """
    if track.aim is None:
        return config.stop_top
    wanted = config.reach_aim - (track.aim.y - top_of(track))
    return min(config.stop_top + config.reach_extra, max(config.stop_top, wanted))


def remaining(track: Track, config: ApproachConfig) -> float:
    """How far the top edge still has to move down to :func:`grasp_top`; negative past it."""
    return grasp_top(track, config) - top_of(track)


def close_enough(track: Track, config: ApproachConfig) -> bool:
    """True when it is time to stop: the robot coasts on into the grasp zone from here."""
    return remaining(track, config) <= max(config.top_tolerance, config.coast)


def drive_toward(track: Track, config: ApproachConfig) -> DriveCommand:
    """The command that drives toward ``track``, steering it to ``target_x``.

    The forward command falls linearly from ``cruise_speed`` to ``slow_speed`` over the last
    ``slow_from`` of the top edge's way; the turn command follows the offset, capped at
    ``max_steer``. Forward only: the robot never reverses here.
    """
    if config.slow_from == 0.0:
        share = 1.0
    else:
        share = min(1.0, max(0.0, remaining(track, config) / config.slow_from))
    linear = config.slow_speed + (config.cruise_speed - config.slow_speed) * share
    steer = config.steer_gain * x_offset(track, config)
    angular = max(-config.max_steer, min(config.max_steer, steer))
    return DriveCommand(linear=linear, angular=angular)


def back_off_command(config: ApproachConfig) -> DriveCommand:
    """Reverse straight back at ``back_speed``, without turning (the camera cannot see behind)."""
    return DriveCommand(linear=-config.back_speed, angular=0.0)


def backed_off_enough(track: Track, config: ApproachConfig, room: float = 0.0) -> bool:
    """True when it is time to stop reversing: ``room`` short of :func:`grasp_top`, less the coast.

    The robot coasts backwards too.
    """
    return remaining(track, config) >= room - config.coast


def judge_stop(track: Track, config: ApproachConfig) -> ApproachOutcome | None:
    """Where the robot came to rest: ``None`` if still short of the grasp zone.

    Returns:
        ``OVERSHOT`` past the zone, ``OFF_CENTRE`` in it but beside the target, ``REACHED``
        in it and aligned, ``None`` when it should drive on.
    """
    left = remaining(track, config)
    if left > config.top_tolerance:
        return None
    if left < -config.top_tolerance:
        return ApproachOutcome.OVERSHOT
    if abs(x_offset(track, config)) > config.x_tolerance:
        return ApproachOutcome.OFF_CENTRE
    return ApproachOutcome.REACHED


def line_slope(times_s: Sequence[float], values: Sequence[float]) -> float:
    """Slope of the least-squares line through ``(times_s, values)``, per second.

    Fitting all the readings of a window, rather than comparing its first and last, keeps the
    detection's frame-to-frame jitter from deciding whether the toy came closer.

    Raises:
        ValueError: Fewer than two points, a length mismatch, or all at the same time.
    """
    if len(times_s) != len(values) or len(times_s) < 2:
        raise ValueError("need two or more points, as many times as values")
    mean_t = sum(times_s) / len(times_s)
    mean_v = sum(values) / len(values)
    spread = sum((t - mean_t) ** 2 for t in times_s)
    if spread == 0.0:
        raise ValueError("all points at the same time")
    return sum((t - mean_t) * (v - mean_v) for t, v in zip(times_s, values, strict=True)) / spread
