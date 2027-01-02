"""
Drive to the drop-off: steer toward its marker and stop in front of it (M5).

Layer: control

Non-blocking, like the other behaviours. Between frames the last command is repeated, but only
while the last sighting is younger than ``blind_s``. Fail-safe: the robot stops on every outcome,
including failed perception, a marker out of sight and a stall. There is no obstacle check.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.drop_off import DROP_OFF_LABEL, drive_to_drop_off, locate
from jetank.domain.facing import choose_target

if TYPE_CHECKING:
    from jetank.config.deliver import DeliverConfig
    from jetank.config.reposition import FloorViewConfig
    from jetank.control.drive import DriveController
    from jetank.domain.models import DriveCommand
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class DropOffPhase(str, Enum):
    """What the behaviour is doing right now."""

    WAITING = "waiting"
    """Stopped, waiting for a fresh sighting."""
    DRIVING = "driving"
    DONE = "done"


class DropOffOutcome(str, Enum):
    """How the drive ended."""

    REACHED = "reached"
    LOST = "lost"
    """The marker was not seen for ``lost_timeout_s``."""
    STALLED = "stalled"
    """Told to drive, but the marker came no closer."""
    TIMED_OUT = "timed_out"
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


class DropOffStatus(BaseModel):
    """Progress; ``outcome`` is ``None`` until ``phase`` is done.

    Attributes:
        distance_cm: To the marker when last seen, from the robot's front edge.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: DropOffPhase
    outcome: DropOffOutcome | None = None
    distance_cm: float | None = None


class DriveToDropOff:
    """Drives until the marker is ``stop_cm`` away. Starts at construction.

    Args:
        drive: Moves the robot; not owned, and the caller keeps ticking its watchdog.
        perception: Newest tracks, with the marker among them; not owned.
        clock: Same time base as the perception snapshots.
        config: Speeds, distances and limits.
        view: The camera's geometry in the pose the arm is in.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: DeliverConfig,
        view: FloorViewConfig,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._view = view
        self._started_s = self._last_seen_s = self._progress_s = clock.monotonic()
        self._last_frame_s: float | None = None
        self._closest_cm: float | None = None
        self._command: DriveCommand | None = None
        self._status = DropOffStatus(phase=DropOffPhase.WAITING)

    @property
    def status(self) -> DropOffStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> DropOffStatus:
        """Advance; returns the new status. Does nothing once done."""
        if self._status.phase is DropOffPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(DropOffOutcome.PERCEPTION_FAILED)
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(DropOffOutcome.TIMED_OUT)
        marker = None
        if not snapshot.stale and snapshot.frame_s != self._last_frame_s:
            self._last_frame_s = snapshot.frame_s
            marker = choose_target(snapshot.seen, DROP_OFF_LABEL, None)
        at = None if marker is None else locate(marker.box, self._config.marker_cm, self._view)
        if marker is None or at is None:
            return self._without_sighting(now)
        self._last_seen_s = marker.last_seen_s
        self._status = self._status.model_copy(update={"distance_cm": at.distance_cm})
        command = drive_to_drop_off(at, self._config)
        if command is None:
            return self._finish(DropOffOutcome.REACHED)
        if self._stalled(at.distance_cm, now):
            return self._finish(DropOffOutcome.STALLED)
        self._command = command
        self._drive.command(command)
        self._status = self._status.model_copy(update={"phase": DropOffPhase.DRIVING})
        return self._status

    def cancel(self) -> DropOffStatus:
        """Stop the robot and end. Idempotent."""
        if self._status.phase is DropOffPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(DropOffOutcome.CANCELLED)

    def _without_sighting(self, now: float) -> DropOffStatus:
        unseen_s = now - self._last_seen_s
        if unseen_s > self._config.lost_timeout_s:
            return self._finish(DropOffOutcome.LOST)
        if self._command is not None and unseen_s <= self._config.blind_s:
            self._drive.command(self._command)  # feeds the watchdog
            return self._status
        self._drive.stop()
        self._command = None
        self._progress_s = now  # standing still is no stall
        self._status = self._status.model_copy(update={"phase": DropOffPhase.WAITING})
        return self._status

    def _stalled(self, distance_cm: float, now: float) -> bool:
        if self._closest_cm is None or distance_cm <= self._closest_cm - self._config.stall_cm:
            self._closest_cm = distance_cm
            self._progress_s = now
        return now - self._progress_s > self._config.stall_s

    def _finish(self, outcome: DropOffOutcome) -> DropOffStatus:
        self._drive.stop()
        self._command = None
        away = self._status.distance_cm
        logger.info(
            "drop-off: %s%s", outcome.value, "" if away is None else f", marker at {away:.0f} cm"
        )
        self._status = self._status.model_copy(
            update={"phase": DropOffPhase.DONE, "outcome": outcome}
        )
        return self._status
