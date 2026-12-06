"""
Approach the toy: drive up to a confirmed toy until it sits in the grasp zone (M3).

Layer: control

Unlike facing, the approach steers continuously: every fresh frame sets a new forward and
turn command (see :func:`~jetank.domain.approach.drive_toward`), slowing down as the toy's
top edge nears the grasp zone. Once it reaches the zone's near side the robot stops, waits for
a frame captured after it settled, and judges where it came to rest: still short drives on,
otherwise the attempt ends (reached, overshot or off centre).

:meth:`ApproachToy.step` never blocks; the caller calls it often (every 50 ms or so), from
the same thread that ticks the drive watchdog. Between frames the last command is repeated,
but only while the last sighting is younger than ``blind_s``: the robot never drives on an
old picture for long.

Fail-safe: the robot stops on every outcome, including failed perception and a toy not seen
for ``blind_s``, and :meth:`ApproachToy.cancel` stops it from outside. Without encoders a
stall shows as the toy's top edge not moving down while driving. There is no obstacle check
yet: test in a cleared area.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.approach import (
    ApproachOutcome,
    close_enough,
    drive_toward,
    judge_stop,
    top_of,
    x_offset,
)
from jetank.domain.facing import choose_target

if TYPE_CHECKING:
    from jetank.config.approach import ApproachConfig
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
    DONE = "done"


class ApproachStatus(BaseModel):
    """Progress of one approach, as returned by every step.

    Attributes:
        phase: Waiting, driving, settling or done.
        outcome: How it ended; ``None`` until ``phase`` is done.
        offset: Horizontal offset of the toy last seen (positive = left of target).
        top: Top edge of the toy's box last seen (the distance cue; larger = closer).
        track_id: The toy being approached, if any.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: ApproachPhase
    outcome: ApproachOutcome | None = None
    offset: float | None = None
    top: float | None = None
    track_id: int | None = None


@dataclass(frozen=True)
class _Progress:
    """Where the toy's top edge was when the current stretch of driving was last judged."""

    track_id: int
    at_s: float
    top: float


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
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: ApproachConfig,
        label: str,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._label = label
        now = clock.monotonic()
        self._started_s = now
        self._last_seen_s = now
        self._last_frame_s: float | None = None
        self._look_from_s = 0.0
        self._command: DriveCommand | None = None
        self._progress: _Progress | None = None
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
            target = choose_target(snapshot.targets, self._label, self._status.track_id)
        if target is None:
            return self._without_sighting(now)
        self._last_seen_s = now
        self._status = self._status.model_copy(
            update={
                "offset": x_offset(target, self._config),
                "top": top_of(target),
                "track_id": target.track_id,
            }
        )
        if self._status.phase is ApproachPhase.SETTLING:
            return self._judge(target)
        if close_enough(target, self._config):
            return self._settle(now)
        if self._stalled(target, now):
            return self._finish(
                ApproachOutcome.STALLED, f"toy not closer in {self._config.stall_s:g} s"
            )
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
        if self._status.phase is ApproachPhase.DRIVING and recent and self._command is not None:
            self._drive.command(self._command)  # feeds the watchdog
            return self._status
        if now - self._last_seen_s > self._config.lost_timeout_s:
            return self._finish(
                ApproachOutcome.LOST, f"no toy for {self._config.lost_timeout_s:g} s"
            )
        if self._status.phase is ApproachPhase.DRIVING:
            self._stop()
            self._status = self._status.model_copy(update={"phase": ApproachPhase.WAITING})
        return self._status

    def _settle(self, now: float) -> ApproachStatus:
        self._stop()
        self._look_from_s = now + self._config.settle_s
        self._last_seen_s = max(self._last_seen_s, self._look_from_s)
        self._status = self._status.model_copy(update={"phase": ApproachPhase.SETTLING})
        return self._status

    def _judge(self, target: Track) -> ApproachStatus:
        verdict = judge_stop(target, self._config)
        if verdict is not None:
            detail = f"top {top_of(target):.3f}, offset {x_offset(target, self._config):+.3f}"
            return self._finish(verdict, detail)
        logger.debug("approach: stopped short (top %.3f), driving on", top_of(target))
        return self._drive_toward(target)

    def _stalled(self, target: Track, now: float) -> bool:
        """True if driving has not moved the toy's top edge down enough in ``stall_s``."""
        if self._config.stall_move == 0.0:
            return False
        progress = self._progress
        if (
            progress is None
            or progress.track_id != target.track_id
            or self._status.phase is not ApproachPhase.DRIVING
        ):
            self._progress = _Progress(target.track_id, now, top_of(target))
            return False
        if now - progress.at_s < self._config.stall_s:
            return False
        moved = top_of(target) - progress.top
        if moved < self._config.stall_move:
            return True
        self._progress = _Progress(target.track_id, now, top_of(target))
        return False

    def _stop(self) -> None:
        self._drive.stop()
        self._command = None
        self._progress = None

    def _finish(self, outcome: ApproachOutcome, detail: str) -> ApproachStatus:
        self._stop()
        logger.info("approach: %s (%s)", outcome.value, detail)
        self._status = self._status.model_copy(
            update={"phase": ApproachPhase.DONE, "outcome": outcome}
        )
        return self._status
