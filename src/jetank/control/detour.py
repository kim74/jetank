"""
Drive round a toy to its end: turn away, drive straight, turn back until the toy is in view.

Layer: control

The robot has no wheel encoders, so turns and the drive are timed, from the turn rate and speed in
the config. The turn rate differs between floors, and turning too little would lead the robot into
the toy. So it first turns a part of the way, with the toy still in view, and measures by where it
sees the toy how far it really turned; the other turns use that rate. The last turn goes on in small
steps until the camera sees a toy again; the caller then faces it and looks again how it lies.

THE ROBOT DOES NOT SEE THE TOY FOR PART OF THE WAY, AND THERE IS NO OBSTACLE CHECK. The detour is
bounded in distance (the plan), angle and time. :meth:`DriveDetour.step` never blocks and repeats
the command, which feeds the drive watchdog. Fail-safe: the robot stops on every outcome,
including failed perception, and on :meth:`DriveDetour.cancel`.
"""

from __future__ import annotations

import logging
import math
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.facing import choose_target
from jetank.domain.lie import bearing_of, lie_of
from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from jetank.config.facing import FacingConfig
    from jetank.config.reposition import RepositionConfig
    from jetank.control.drive import DriveController
    from jetank.domain.detection import Track
    from jetank.domain.detour import Detour
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class DetourPhase(str, Enum):
    """What the behaviour is doing right now."""

    PROBING = "probing"
    """Turning a part of the way to measure the turn rate."""
    TURNING_OUT = "turning_out"
    DRIVING = "driving"
    TURNING_BACK = "turning_back"
    SEARCHING = "searching"
    """Standing still to look for the toy, or turning on by a small step."""
    DONE = "done"


class DetourOutcome(str, Enum):
    """How a detour ended."""

    TOY_IN_VIEW = "toy_in_view"
    TOY_LOST = "toy_lost"
    """Not seen again within ``search_extra_deg`` past the planned turn."""
    NOT_TURNED = "not_turned"
    """The probe turn hardly moved the robot: it is stuck."""
    TIMED_OUT = "timed_out"
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


class DetourStatus(BaseModel):
    """Progress of a detour; ``outcome`` is ``None`` until ``phase`` is done.

    Attributes:
        toy_bearing_deg: Where the toy was found again: its direction, left positive, from
            the robot's heading before the detour. ``None`` if it was not, or has no outline.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: DetourPhase
    outcome: DetourOutcome | None = None
    toy_bearing_deg: float | None = None


class DriveDetour:
    """Carries out a :class:`~jetank.domain.detour.Detour`, starting with the first step.

    Args:
        drive: Moves the robot; not owned, and the caller keeps ticking its watchdog.
        perception: Finds the toy again and is watched for faults; not owned.
        clock: Measures the moves; same time base as the perception snapshots.
        config: Speed, pauses, search steps and the time limit.
        facing: Turn command and the turn rate it gives.
        detour: What to drive.
        label: Detection label of the toys, e.g. ``toy_animal``.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: RepositionConfig,
        facing: FacingConfig,
        detour: Detour,
        label: str,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._facing = facing
        self._detour = detour
        self._label = label
        self._started_s: float | None = None
        self._command: DriveCommand | None = None
        self._until_s = 0.0
        self._look_until_s = 0.0
        planned = abs(detour.turn_back_deg)
        self._turn_left_deg = planned * (1 - config.first_turn_share) + config.search_extra_deg
        self._probe_deg = math.copysign(
            min(config.probe_turn_deg, abs(detour.turn_out_deg)), detour.turn_out_deg
        )
        self._bearing_deg: float | None = None
        self._heading_deg = 0.0  # from the heading at the start, once the probe turn is over
        self._turn_factor = 1.0  # real turn rate / configured one
        self._status = DetourStatus(phase=DetourPhase.PROBING)

    @property
    def status(self) -> DetourStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> DetourStatus:
        """Advance the detour; returns the new status. Does nothing once done."""
        if self._status.phase is DetourPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        if self._started_s is None:
            self._started_s = now
            self._until_s = now
            self._look_until_s = now + self._facing.lost_timeout_s
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(DetourOutcome.TIMED_OUT)
        if self._perception.snapshot().fault is not None:
            return self._finish(DetourOutcome.PERCEPTION_FAILED)
        if self._command is not None and now < self._until_s:
            self._drive.command(self._command)
            return self._status
        if self._command is not None:  # the move is over: stand still for a moment
            self._drive.stop()
            self._command = None
            self._until_s = now + self._config.pause_s
            # Only frames from after the pause count; time for a few of them to arrive.
            self._look_until_s = self._until_s + self._facing.lost_timeout_s
        if now < self._until_s:
            return self._status
        return self._next(now)

    def cancel(self) -> DetourStatus:
        """Stop the robot and end the detour. Idempotent."""
        if self._status.phase is DetourPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(DetourOutcome.CANCELLED)

    def _next(self, now: float) -> DetourStatus:
        phase = self._status.phase
        if phase is DetourPhase.PROBING:
            return self._probe(now)
        if phase is DetourPhase.TURNING_OUT:
            self._command = DriveCommand(linear=self._config.drive_command, angular=0.0)
            self._until_s = now + self._detour.drive_cm / self._config.drive_speed_cps
            return self._enter(DetourPhase.DRIVING)
        if phase is DetourPhase.DRIVING:
            self._turn(self._detour.turn_back_deg * self._config.first_turn_share, now)
            return self._enter(DetourPhase.TURNING_BACK)
        if (toy := self._toy_now()) is not None:
            return self._found(toy)
        if now < self._look_until_s:
            return self._enter(DetourPhase.SEARCHING)
        if self._turn_left_deg <= 0.0:
            return self._finish(DetourOutcome.TOY_LOST)
        step = min(self._config.search_step_deg, self._turn_left_deg)
        self._turn_left_deg -= step
        self._turn(math.copysign(step, self._detour.turn_back_deg), now)
        return self._enter(DetourPhase.SEARCHING)

    def _turn(self, angle_deg: float, now: float) -> None:
        self._command = DriveCommand(
            linear=0.0, angular=math.copysign(self._facing.turn_speed, angle_deg)
        )
        rate_dps = self._facing.turn_rate_dps * self._turn_factor
        duration_s = max(self._facing.min_pulse_s, abs(angle_deg) / rate_dps)
        self._until_s = now + duration_s
        self._heading_deg += math.copysign(duration_s * rate_dps, angle_deg)

    def _probe(self, now: float) -> DetourStatus:
        """See where the toy is, turn a little, see where it is then: that is the turn rate."""
        toy = self._toy_now()
        lie = None if toy is None or toy.body is None else lie_of(toy.body, self._config.view)
        if lie is None:
            return (
                self._status if now < self._look_until_s else self._finish(DetourOutcome.TOY_LOST)
            )
        bearing_deg = bearing_of(lie, self._config.turn_centre_cm)
        if self._bearing_deg is None:
            self._bearing_deg = bearing_deg
            self._turn(self._probe_deg, now)
            return self._status
        turned_deg = self._bearing_deg - bearing_deg
        factor = turned_deg / self._probe_deg
        logger.info("detour: turned %+.0f of %+.0f deg", turned_deg, self._probe_deg)
        if factor < self._config.min_turn_share:
            return self._finish(DetourOutcome.NOT_TURNED)
        self._turn_factor = factor
        self._heading_deg = turned_deg
        rest_deg = self._detour.turn_out_deg - turned_deg
        if rest_deg * self._detour.turn_out_deg > 0.0:
            self._turn(rest_deg, now)
        return self._enter(DetourPhase.TURNING_OUT)

    def _toy_now(self) -> Track | None:
        """The nearest toy in a frame from after the last move and its pause."""
        snapshot = self._perception.snapshot()
        if snapshot.stale or snapshot.frame_s is None or snapshot.frame_s < self._until_s:
            return None
        return choose_target(snapshot.seen, self._label, None)

    def _enter(self, phase: DetourPhase) -> DetourStatus:
        self._status = DetourStatus(phase=phase)
        return self._status

    def _found(self, toy: Track) -> DetourStatus:
        lie = None if toy.body is None else lie_of(toy.body, self._config.view)
        bearing_deg = None
        if lie is not None:
            bearing_deg = self._heading_deg + bearing_of(lie, self._config.turn_centre_cm)
        return self._finish(DetourOutcome.TOY_IN_VIEW, bearing_deg)

    def _finish(self, outcome: DetourOutcome, toy_bearing_deg: float | None = None) -> DetourStatus:
        self._drive.stop()
        self._command = None
        logger.info("detour: %s", outcome.value)
        self._status = DetourStatus(
            phase=DetourPhase.DONE, outcome=outcome, toy_bearing_deg=toy_bearing_deg
        )
        return self._status
