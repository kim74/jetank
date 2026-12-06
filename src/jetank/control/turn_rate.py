"""
Turn-rate calibration: turn in place at a fixed command until the toy has come round once.

Layer: control

See :mod:`jetank.domain.turn_rate` for the method. :meth:`TurnRateCalibration.step` never
blocks; the caller calls it often (every 50 ms or so) from the thread that ticks the drive
watchdog. Every step repeats the turn command, so the watchdog stops the robot if the caller
stops stepping.

Fail-safe: the robot stops on every outcome, including a perception fault and a stall
(the toy stays put in the image while the robot is told to turn), and
:meth:`TurnRateCalibration.cancel` stops it from outside. Stale results offer no toy, so they
are ignored, and the time limit ends the attempt.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from jetank.domain.facing import choose_target
from jetank.domain.models import DriveCommand
from jetank.domain.turn_rate import Sighting, TurnDirection, crossing_s

if TYPE_CHECKING:
    from jetank.config.facing import TurnCalibrationConfig
    from jetank.control.drive import DriveController
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class CalibrationPhase(str, Enum):
    """What the calibration is doing right now."""

    SEARCHING = "searching"
    """Turning until the toy first passes the target position."""
    TIMING = "timing"
    """Turning until it has left the view and passes again, one full turn later."""
    DONE = "done"


class CalibrationOutcome(str, Enum):
    """How a calibration attempt ended."""

    MEASURED = "measured"
    TIMED_OUT = "timed_out"
    STALLED = "stalled"
    """The toy stayed put in the image while the robot was told to turn."""
    PERCEPTION_FAILED = "perception_failed"
    CANCELLED = "cancelled"


class CalibrationStatus(BaseModel):
    """Progress of one attempt, as returned by every step.

    Attributes:
        phase: Searching, timing or done.
        outcome: How it ended; ``None`` until ``phase`` is done.
        period_s: Time for one full turn, once measured.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: CalibrationPhase
    outcome: CalibrationOutcome | None = None
    period_s: float | None = Field(default=None, gt=0.0)


class TurnRateCalibration:
    """Turns the robot in one direction until the toy has passed ``target_x`` twice.

    The attempt starts turning at construction. The caller owns the drive controller and
    keeps ticking its watchdog.

    Args:
        drive: Turns the robot; not owned.
        perception: Newest tracks; not owned.
        clock: Same time base as the perception snapshots.
        config: Turn command, time limits and guards.
        target_x: Image position that counts as straight ahead (``facing.target_x``).
        label: Detection label of the toy, e.g. ``toy_animal``.
        direction: Which way to turn.
        turn_speed: Turn command, ``0..1`` (``facing.turn_speed``).
        forward: Forward command added to the turn (``facing.turn_forward``); 0 turns in
            place. On an arc the robot drives a circle and is back at the same spot and
            heading after one revolution, so the timing stays valid.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: TurnCalibrationConfig,
        target_x: float,
        label: str,
        direction: TurnDirection,
        *,
        turn_speed: float,
        forward: float = 0.0,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._target_x = target_x
        self._label = label
        self._direction = direction
        self._command = DriveCommand(linear=forward, angular=direction.sign * turn_speed)
        self._started_s = clock.monotonic()
        self._last: Sighting | None = None
        self._last_frame_s: float | None = None
        self._away_since_s: float | None = None
        self._went_away = False
        self._still: Sighting | None = None
        self._first_crossing_s: float | None = None
        self._status = CalibrationStatus(phase=CalibrationPhase.SEARCHING)
        self._drive.command(self._command)

    @property
    def status(self) -> CalibrationStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> CalibrationStatus:
        """Advance the attempt; returns the new status. Does nothing once done."""
        if self._status.phase is CalibrationPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(CalibrationOutcome.TIMED_OUT)
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(CalibrationOutcome.PERCEPTION_FAILED)
        self._drive.command(self._command)  # feeds the watchdog
        frame_s = snapshot.frame_s
        if frame_s is None or (self._last_frame_s is not None and frame_s <= self._last_frame_s):
            return self._status  # nothing new
        self._last_frame_s = frame_s
        previous_id = None if self._last is None else self._last.track_id
        toy = choose_target(snapshot.targets, self._label, previous_id)
        if toy is None:
            self._note_absent(frame_s)
            self._still = None
            return self._status
        self._away_since_s = None
        sighting = Sighting.of(toy, frame_s)
        if self._stalled(sighting):
            return self._finish(CalibrationOutcome.STALLED)
        before, self._last = self._last, sighting
        if before is None:
            return self._status
        crossed_s = crossing_s(
            before, sighting, self._target_x, self._direction, self._config.max_gap_s
        )
        if crossed_s is None or crossed_s - self._started_s < self._config.spin_up_s:
            return self._status
        return self._on_crossing(crossed_s)

    def cancel(self) -> CalibrationStatus:
        """Stop the robot and end the attempt (STOP, Ctrl-C). Idempotent."""
        if self._status.phase is CalibrationPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(CalibrationOutcome.CANCELLED)

    def _stalled(self, sighting: Sighting) -> bool:
        """True once the toy has stayed within ``stall_move`` for ``stall_s`` after spin-up."""
        if sighting.frame_s - self._started_s < self._config.spin_up_s:
            return False
        still = self._still
        if (
            still is None
            or still.track_id != sighting.track_id
            or abs(sighting.x - still.x) > self._config.stall_move
        ):
            self._still = sighting  # moving: measure stillness from here
            return False
        return sighting.frame_s - still.frame_s >= self._config.stall_s

    def _note_absent(self, frame_s: float) -> None:
        if self._first_crossing_s is None:
            return
        if self._away_since_s is None:
            self._away_since_s = frame_s
        if frame_s - self._away_since_s >= self._config.min_away_s:
            self._went_away = True

    def _on_crossing(self, crossed_s: float) -> CalibrationStatus:
        if self._first_crossing_s is None:
            self._first_crossing_s = crossed_s
            self._status = CalibrationStatus(phase=CalibrationPhase.TIMING)
            return self._status
        if not self._went_away:
            return self._status  # jitter around the target (robot stalled?), not a full turn
        return self._finish(CalibrationOutcome.MEASURED, crossed_s - self._first_crossing_s)

    def _finish(
        self, outcome: CalibrationOutcome, period_s: float | None = None
    ) -> CalibrationStatus:
        self._drive.stop()
        logger.info(
            "turn calibration %s: %s%s",
            self._direction.value,
            outcome.value,
            "" if period_s is None else f", {period_s:.2f} s per turn",
        )
        self._status = CalibrationStatus(
            phase=CalibrationPhase.DONE, outcome=outcome, period_s=period_s
        )
        return self._status
