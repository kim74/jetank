"""
Approach the toy: drive up to a confirmed toy until it sits in the grasp zone (M3).

Layer: control

Unlike facing, the approach steers continuously: every fresh frame sets a new forward and
turn command (see :func:`~jetank.domain.approach.drive_toward`), slowing down as the toy's
top edge nears the grasp zone. Once it reaches the zone's near side the robot stops, waits for
a frame captured after it settled, and judges where it came to rest: still short drives on,
too close reverses straight back over the ground just driven and looks again; beside the toy
reverses a little farther, to steer in again. Both together at most ``max_back_offs`` times,
each at most ``back_off_s``; otherwise the attempt ends (reached, overshot or off centre).
The robot coasts 1-2 cm after the stop decision (2026-12-06, carpet).

:meth:`ApproachToy.step` never blocks; the caller calls it often (every 50 ms or so), from
the same thread that ticks the drive watchdog. Between frames the last command is repeated,
but only while the last sighting is younger than ``blind_s``: the robot never drives on an
old picture for long.

Fail-safe: the robot stops on every outcome, including failed perception and a toy not seen
for ``blind_s``, and :meth:`ApproachToy.cancel` stops it from outside. Without encoders a
stall shows as the toy's top edge not moving down while driving, judged over whole
windows of readings so that the detection's jitter does not count. There is no obstacle check
yet: test in a cleared area.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.approach import (
    ApproachOutcome,
    back_off_command,
    backed_off_enough,
    close_enough,
    drive_toward,
    judge_stop,
    line_slope,
    top_of,
    x_offset,
)
from jetank.domain.facing import choose_target
from jetank.domain.hidden_end import HiddenEnd

if TYPE_CHECKING:
    from jetank.config.approach import ApproachConfig
    from jetank.config.reposition import FloorViewConfig
    from jetank.control.drive import DriveController
    from jetank.domain.detection import Track
    from jetank.domain.models import DriveCommand
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class ApproachPhase(str, Enum):
    """What the behaviour is doing right now."""

    WAITING = "waiting"
    """Stopped, waiting for a fresh sighting of the toy."""
    DRIVING = "driving"
    SETTLING = "settling"
    """Stopped at the grasp zone, waiting for a frame taken after the robot settled."""
    BACKING = "backing"
    """Reversing a little after stopping too close or beside the toy."""
    DONE = "done"


class ApproachStatus(BaseModel):
    """Progress of one approach, as returned by every step.

    Attributes:
        phase: Waiting, driving, settling, backing or done.
        outcome: How it ended; ``None`` until ``phase`` is done.
        offset: Horizontal offset of the toy last seen (positive = left of target).
        top: Top edge of the toy's box last seen (the distance cue; larger = closer).
        track_id: The toy being approached, if any.
        back_offs: Times the robot reversed after stopping too close or beside the toy.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: ApproachPhase
    outcome: ApproachOutcome | None = None
    offset: float | None = None
    top: float | None = None
    track_id: int | None = None
    back_offs: int = 0


@dataclass
class _Window:
    """The toy's top-edge readings in the current stretch of driving, to judge progress."""

    track_id: int
    started_s: float
    times_s: list[float] = field(default_factory=list)
    tops: list[float] = field(default_factory=list)


class ApproachToy:
    """Drives the robot to a confirmed toy with ``label`` until it is in the grasp zone.

    The attempt starts at construction. The caller owns the drive controller and keeps
    ticking its watchdog.

    Args:
        drive: Moves the robot; not owned.
        perception: Newest tracks; not owned.
        clock: Same time base as the perception snapshots.
        config: Grasp zone, speeds and limits.
        label: Detection label of the toys, e.g. ``toy_animal``.
        view: The camera over the floor, to tell where a toy's middle is that runs out of the
            picture. Without it, only the part in view counts.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: ApproachConfig,
        label: str,
        view: FloorViewConfig | None = None,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._label = label
        self._hidden_end = None if view is None else HiddenEnd(view)
        now = clock.monotonic()
        self._started_s = now
        self._last_seen_s = now
        self._last_frame_s: float | None = None
        self._look_from_s = 0.0
        self._command: DriveCommand | None = None
        self._window: _Window | None = None
        self._slow_windows = 0
        self._backing_until_s = 0.0
        self._backing_room = 0.0
        self._status = ApproachStatus(phase=ApproachPhase.WAITING)

    @property
    def status(self) -> ApproachStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> ApproachStatus:
        """Advance the approach; returns the new status. Does nothing once done."""
        if self._status.phase is ApproachPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(
                ApproachOutcome.TIMED_OUT, f"no result in {self._config.time_limit_s:g} s"
            )
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(ApproachOutcome.PERCEPTION_FAILED, snapshot.fault.value)
        if self._status.phase is ApproachPhase.BACKING and now >= self._backing_until_s:
            return self._settle(now)  # reversed as far as allowed: look again
        frame_s = snapshot.frame_s
        fresh = (
            not snapshot.stale
            and frame_s is not None
            and frame_s >= self._look_from_s
            and frame_s != self._last_frame_s
        )
        target = None
        if fresh:
            self._last_frame_s = frame_s
            # Only what this frame shows: driving on a remembered toy would be driving blind.
            target = choose_target(snapshot.seen, self._label, self._status.track_id)
        if target is None:
            return self._without_sighting(now)
        if self._hidden_end is not None:
            target = self._hidden_end.complete(target)
        self._last_seen_s = now
        self._status = self._status.model_copy(
            update={
                "offset": x_offset(target, self._config),
                "top": top_of(target),
                "track_id": target.track_id,
            }
        )
        if self._status.phase is ApproachPhase.SETTLING:
            return self._judge(target, now)
        if self._status.phase is ApproachPhase.BACKING:
            return self._keep_backing(target, now)
        if close_enough(target, self._config):
            return self._settle(now)
        if self._stalled(target, now):
            seconds = self._config.stall_s * self._config.stall_windows
            return self._finish(ApproachOutcome.STALLED, f"toy not closer in {seconds:g} s")
        return self._drive_toward(target)

    def cancel(self) -> ApproachStatus:
        """Stop the robot and end the attempt (STOP, Ctrl-C). Idempotent."""
        if self._status.phase is ApproachPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(ApproachOutcome.CANCELLED, "cancelled")

    def _drive_toward(self, target: Track) -> ApproachStatus:
        self._command = drive_toward(target, self._config)
        self._drive.command(self._command)
        if self._status.phase is not ApproachPhase.DRIVING:
            self._status = self._status.model_copy(update={"phase": ApproachPhase.DRIVING})
        return self._status

    def _without_sighting(self, now: float) -> ApproachStatus:
        """No fresh sighting this step: drive on briefly, then stop and wait, then give up."""
        recent = now - self._last_seen_s <= self._config.blind_s
        moving = self._status.phase in {ApproachPhase.DRIVING, ApproachPhase.BACKING}
        if moving and recent and self._command is not None:
            self._drive.command(self._command)  # feeds the watchdog
            return self._status
        if now - self._last_seen_s > self._config.lost_timeout_s:
            return self._finish(
                ApproachOutcome.LOST, f"no toy for {self._config.lost_timeout_s:g} s"
            )
        if moving:
            self._stop()
            self._status = self._status.model_copy(update={"phase": ApproachPhase.WAITING})
        return self._status

    def _settle(self, now: float) -> ApproachStatus:
        self._stop()
        self._look_from_s = now + self._config.settle_s
        self._last_seen_s = max(self._last_seen_s, self._look_from_s)
        self._status = self._status.model_copy(update={"phase": ApproachPhase.SETTLING})
        return self._status

    def _judge(self, target: Track, now: float) -> ApproachStatus:
        verdict = judge_stop(target, self._config)
        if (
            verdict in {ApproachOutcome.OVERSHOT, ApproachOutcome.OFF_CENTRE}
            and self._status.back_offs < self._config.max_back_offs
        ):
            beside = verdict is ApproachOutcome.OFF_CENTRE
            return self._back_off(now, self._config.reaim_back if beside else 0.0)
        if verdict is not None:
            detail = f"top {top_of(target):.3f}, offset {x_offset(target, self._config):+.3f}"
            return self._finish(verdict, detail)
        logger.debug("approach: stopped short (top %.3f), driving on", top_of(target))
        return self._drive_toward(target)

    def _back_off(self, now: float, room: float) -> ApproachStatus:
        """Reverse straight back, for at most ``back_off_s``, over ground just driven.

        Args:
            now: Current time.
            room: How far short of the grasp position to go, as top-edge distance.
        """
        logger.info(
            "approach: %s (top %.3f, offset %+.3f), backing off",
            "beside the toy" if room else "too close",
            self._status.top or 0.0,
            self._status.offset or 0.0,
        )
        self._backing_room = room
        self._command = back_off_command(self._config)
        self._drive.command(self._command)
        self._backing_until_s = now + self._config.back_off_s
        self._status = self._status.model_copy(
            update={"phase": ApproachPhase.BACKING, "back_offs": self._status.back_offs + 1}
        )
        return self._status

    def _keep_backing(self, target: Track, now: float) -> ApproachStatus:
        if not backed_off_enough(target, self._config, self._backing_room):
            if self._command is not None:
                self._drive.command(self._command)
            return self._status
        return self._settle(now)

    def _stalled(self, target: Track, now: float) -> bool:
        """True after ``stall_windows`` windows in a row in which the toy came no closer."""
        if self._config.stall_move == 0.0:
            return False
        window = self._window
        if (
            window is None
            or window.track_id != target.track_id
            or self._status.phase is not ApproachPhase.DRIVING
        ):
            self._window = window = _Window(target.track_id, now)
            self._slow_windows = 0
        window.times_s.append(now)
        window.tops.append(top_of(target))
        if now - window.started_s < self._config.stall_s:
            return False
        moved = line_slope(window.times_s, window.tops) * (now - window.started_s)
        if moved < self._config.stall_move:
            self._slow_windows += 1
            logger.debug("approach: slow window, top edge moved %.4f", moved)
        else:
            self._slow_windows = 0
        self._window = _Window(target.track_id, now)
        return self._slow_windows >= self._config.stall_windows

    def _stop(self) -> None:
        self._drive.stop()
        self._command = None
        self._window = None

    def _finish(self, outcome: ApproachOutcome, detail: str) -> ApproachStatus:
        self._stop()
        logger.info("approach: %s (%s)", outcome.value, detail)
        self._status = self._status.model_copy(
            update={"phase": ApproachPhase.DONE, "outcome": outcome}
        )
        return self._status
