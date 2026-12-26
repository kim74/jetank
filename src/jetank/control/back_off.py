"""
Back off: reverse straight back for a short, fixed time, to approach a missed toy again (M4).

Layer: control

The camera cannot see behind the robot, so the reverse is bounded by time and speed only
(``grasp.retry_back_s`` / ``retry_back_speed``) and meant for ground the robot has just driven
over. :meth:`BackOff.step` never blocks and repeats the command, which feeds the drive
watchdog. Fail-safe: the robot stops when the time is up, on failed perception (nothing could
be approached again) and on :meth:`BackOff.cancel`.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from jetank.control.drive import DriveController
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class BackOffPhase(str, Enum):
    """What the behaviour is doing right now."""

    BACKING = "backing"
    DONE = "done"


class BackOffOutcome(str, Enum):
    """How a back-off ended."""

    BACKED_OFF = "backed_off"
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


class BackOffStatus(BaseModel):
    """Progress of a back-off; ``outcome`` is ``None`` until ``phase`` is done."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: BackOffPhase
    outcome: BackOffOutcome | None = None


class BackOff:
    """Reverses for ``duration_s``, starting with the first step.

    Args:
        drive: Moves the robot; not owned, and the caller keeps ticking its watchdog.
        perception: Watched for faults only; not owned.
        clock: Measures the duration.
        speed: Reverse command in (0, 1], before the drive limit scales it.
        duration_s: How long to reverse, in seconds.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        speed: float,
        duration_s: float,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._command = DriveCommand(linear=-speed, angular=0.0)
        self._duration_s = duration_s
        self._until_s: float | None = None
        self._status = BackOffStatus(phase=BackOffPhase.BACKING)

    @property
    def status(self) -> BackOffStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> BackOffStatus:
        """Keep reversing, or stop when it is time. Does nothing once done."""
        if self._status.phase is BackOffPhase.DONE:
            return self._status
        if self._perception.snapshot().fault is not None:
            return self._finish(BackOffOutcome.PERCEPTION_FAILED)
        now = self._clock.monotonic()
        if self._until_s is None:
            self._until_s = now + self._duration_s
        if now >= self._until_s:
            return self._finish(BackOffOutcome.BACKED_OFF)
        self._drive.command(self._command)
        return self._status

    def cancel(self) -> BackOffStatus:
        """Stop the robot and end the back-off. Idempotent."""
        if self._status.phase is BackOffPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(BackOffOutcome.CANCELLED)

    def _finish(self, outcome: BackOffOutcome) -> BackOffStatus:
        self._drive.stop()
        logger.info("back off: %s", outcome.value)
        self._status = BackOffStatus(phase=BackOffPhase.DONE, outcome=outcome)
        return self._status
