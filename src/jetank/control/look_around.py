"""
Look around: turn on the spot in steps until a toy is in view.

Layer: control

The robot stands still for every look, because a moving camera blurs the picture. If there is no toy
in any direction, it turns back to where it started. Non-blocking, like the other behaviours.
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.facing import choose_target
from jetank.domain.look_around import look_headings
from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from jetank.config.facing import FacingConfig
    from jetank.config.look_around import LookAroundConfig
    from jetank.control.drive import DriveController
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class LookAroundPhase(str, Enum):
    """What the behaviour is doing right now."""

    LOOKING = "looking"
    TURNING = "turning"
    DONE = "done"


class LookAroundOutcome(str, Enum):
    """How looking around ended."""

    FOUND = "found"
    """A confirmed toy is in view; the robot stands still."""
    NOT_FOUND = "not_found"
    """No toy in any direction; the robot has turned back."""
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


class LookAroundStatus(BaseModel):
    """Progress; ``outcome`` is ``None`` until ``phase`` is done.

    Attributes:
        heading_deg: Where the robot looks or turns to, from its heading at the start; left
            positive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: LookAroundPhase
    heading_deg: float = 0.0
    outcome: LookAroundOutcome | None = None


class LookAround:
    """Looks for a confirmed toy with ``label``, straight ahead first.

    It ends by itself: the looks are limited in number and time, the turns in angle.

    Args:
        drive: Turns the robot; not owned, and the caller keeps ticking its watchdog.
        perception: Newest tracks; not owned.
        clock: Same time base as the perception snapshots.
        config: How far, in which steps and how long to look.
        facing: Turn command and the turn rate it gives.
        label: Detection label of the toys, e.g. ``toy_animal``.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: LookAroundConfig,
        facing: FacingConfig,
        label: str,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._facing = facing
        self._label = label
        self._to_look = list(look_headings(config))[1:]
        self._command: DriveCommand | None = None
        self._turn_until_s = 0.0
        self._look_from_s = clock.monotonic()  # it stands still already
        self._returning = False
        self._status = LookAroundStatus(phase=LookAroundPhase.LOOKING)

    @property
    def status(self) -> LookAroundStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> LookAroundStatus:
        """Advance; returns the new status. Does nothing once done."""
        if self._status.phase is LookAroundPhase.DONE:
            return self._status
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(LookAroundOutcome.PERCEPTION_FAILED)
        now = self._clock.monotonic()
        if self._command is not None:
            if now < self._turn_until_s:
                self._drive.command(self._command)  # feeds the watchdog
                return self._status
            return self._stand_still(now)
        fresh = not snapshot.stale and (snapshot.frame_s or 0.0) >= self._look_from_s
        if fresh and choose_target(snapshot.seen, self._label, None) is not None:
            return self._finish(LookAroundOutcome.FOUND)
        if now < self._look_from_s + self._config.look_s:
            return self._status
        if self._to_look:
            return self._turn_to(self._to_look.pop(0), now)
        if self._returning or self._status.heading_deg == 0.0:
            return self._finish(LookAroundOutcome.NOT_FOUND)
        self._returning = True
        return self._turn_to(0.0, now)

    def cancel(self) -> LookAroundStatus:
        """Stop the robot and end. Idempotent."""
        if self._status.phase is LookAroundPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(LookAroundOutcome.CANCELLED)

    def _turn_to(self, heading_deg: float, now: float) -> LookAroundStatus:
        # The shorter way: after looking all the way round, that is on in the same direction.
        angle_deg = math.remainder(heading_deg - self._status.heading_deg, 360.0)
        self._command = DriveCommand(
            linear=0.0, angular=math.copysign(self._facing.turn_speed, angle_deg)
        )
        self._turn_until_s = now + max(
            self._facing.min_pulse_s, abs(angle_deg) / self._facing.turn_rate_dps
        )
        self._drive.command(self._command)
        self._status = LookAroundStatus(phase=LookAroundPhase.TURNING, heading_deg=heading_deg)
        return self._status

    def _stand_still(self, now: float) -> LookAroundStatus:
        self._drive.stop()
        self._command = None
        self._look_from_s = now + self._config.settle_s
        self._status = self._status.model_copy(update={"phase": LookAroundPhase.LOOKING})
        return self._status

    def _finish(self, outcome: LookAroundOutcome) -> LookAroundStatus:
        self._drive.stop()
        self._command = None
        logger.info("look around: %s at %+.0f deg", outcome.value, self._status.heading_deg)
        self._status = self._status.model_copy(
            update={"phase": LookAroundPhase.DONE, "outcome": outcome}
        )
        return self._status
