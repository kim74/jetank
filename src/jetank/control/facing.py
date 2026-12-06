"""
Face the toy: turn in place, in short pulses, until a confirmed toy is straight ahead (M2).

Layer: control

Stop and look: turn for a pulse, stop, wait for a frame captured after the robot settled,
then decide again. With ~50 ms between capture and result, no IMU and tracks that slip, this
cannot overshoot far, at the price of speed.

:meth:`FaceTarget.step` never blocks; the caller calls it often (every 50 ms or so), from the
same thread that ticks the drive watchdog. While turning, every step repeats the turn
command, so the watchdog stays fed only as long as the behaviour is alive.

Fail-safe: the robot stops on every outcome, including failed or stale perception (stale
results offer no target), and :meth:`FaceTarget.cancel` stops it from outside. Without
encoders, a stall shows as pulses that do not move the toy in the image: after
``stall_pulses`` of them in a row the attempt ends as stalled.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.facing import (
    FacingOutcome,
    TurnPulse,
    choose_target,
    offset_of,
    pulse_for,
    pulse_progress,
)
from jetank.domain.models import DriveCommand

if TYPE_CHECKING:
    from jetank.config.facing import FacingConfig
    from jetank.control.drive import DriveController
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class FacingPhase(str, Enum):
    """What the behaviour is doing right now."""

    LOOKING = "looking"
    TURNING = "turning"
    DONE = "done"


class FacingStatus(BaseModel):
    """Progress of one attempt, as returned by every step.

    Attributes:
        phase: Looking, turning or done.
        outcome: How it ended; ``None`` until ``phase`` is done.
        offset: Offset of the toy last seen (positive = left of target); ``None`` before.
        pulses: Pulses started so far.
        track_id: The toy being faced, if any.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: FacingPhase
    outcome: FacingOutcome | None = None
    offset: float | None = None
    pulses: int = 0
    track_id: int | None = None


@dataclass(frozen=True)
class _PulseStart:
    """Where the toy was when a pulse started, to judge the pulse once the robot settled."""

    track_id: int
    offset: float
    duration_s: float


class FaceTarget:
    """Turns the robot until a confirmed toy with ``label`` is centred.

    The attempt starts at construction. The caller owns the drive controller and keeps
    ticking its watchdog.

    Args:
        drive: Turns the robot; not owned.
        perception: Newest tracks; not owned.
        clock: Same time base as the perception snapshots.
        config: Target position, pulse sizes and limits.
        label: Detection label of the toys, e.g. ``toy_animal``.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: FacingConfig,
        label: str,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._label = label
        now = clock.monotonic()
        self._started_s = now
        # Frames captured before this are not trusted; standing still, any fresh frame will do.
        self._look_from_s = 0.0
        self._last_seen_s = now
        self._last_frame_s: float | None = None
        self._pulse: TurnPulse | None = None
        self._pulse_end_s = 0.0
        self._centred = 0
        self._pulse_start: _PulseStart | None = None
        self._slow_pulses = 0
        self._status = FacingStatus(phase=FacingPhase.LOOKING)

    @property
    def status(self) -> FacingStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> FacingStatus:
        """Advance the attempt; returns the new status. Does nothing once done."""
        if self._status.phase is FacingPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(
                FacingOutcome.TIMED_OUT, f"no result in {self._config.time_limit_s:g} s"
            )
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(FacingOutcome.PERCEPTION_FAILED, snapshot.fault.value)
        if self._status.phase is FacingPhase.TURNING:
            return self._keep_turning(now)
        frame_s = snapshot.frame_s
        if snapshot.stale or frame_s is None or frame_s < self._look_from_s:
            return self._wait_or_lose(now)
        if frame_s == self._last_frame_s:
            return self._wait_or_lose(now)  # nothing new; a frozen result still times out
        self._last_frame_s = frame_s
        target = choose_target(snapshot.targets, self._label, self._status.track_id)
        if target is None:
            return self._wait_or_lose(now)
        self._last_seen_s = now
        offset = offset_of(target, self._config.target_x)
        pulse = pulse_for(offset, self._config)
        self._status = self._status.model_copy(
            update={"offset": offset, "track_id": target.track_id}
        )
        if pulse is None:
            self._centred += 1
            if self._centred >= self._config.centred_frames:
                return self._finish(FacingOutcome.CENTRED, f"offset {offset:+.3f}")
            return self._status
        self._centred = 0
        if self._stalled(target.track_id, offset):
            return self._finish(
                FacingOutcome.STALLED, f"{self._slow_pulses} pulses without progress"
            )
        if self._status.pulses >= self._config.max_pulses:
            return self._finish(
                FacingOutcome.TIMED_OUT, f"{self._config.max_pulses} pulses used up"
            )
        return self._start_pulse(pulse, now)

    def cancel(self) -> FacingStatus:
        """Stop the robot and end the attempt (STOP, Ctrl-C). Idempotent."""
        if self._status.phase is FacingPhase.DONE:
            self._drive.stop()
            return self._status
        return self._finish(FacingOutcome.CANCELLED, "cancelled")

    def _start_pulse(self, pulse: TurnPulse, now: float) -> FacingStatus:
        logger.debug("facing: turn %+.2f for %.2f s", pulse.angular, pulse.duration_s)
        self._pulse = pulse
        self._pulse_end_s = now + pulse.duration_s
        if self._status.track_id is not None and self._status.offset is not None:
            self._pulse_start = _PulseStart(
                track_id=self._status.track_id,
                offset=self._status.offset,
                duration_s=pulse.duration_s,
            )
        self._drive.command(DriveCommand(angular=pulse.angular))
        self._status = self._status.model_copy(
            update={"phase": FacingPhase.TURNING, "pulses": self._status.pulses + 1}
        )
        return self._status

    def _keep_turning(self, now: float) -> FacingStatus:
        if now < self._pulse_end_s and self._pulse is not None:
            self._drive.command(DriveCommand(angular=self._pulse.angular))  # feeds the watchdog
            return self._status
        self._drive.stop()
        self._pulse = None
        self._look_from_s = now + self._config.settle_s
        self._last_seen_s = max(self._last_seen_s, self._look_from_s)
        self._status = self._status.model_copy(update={"phase": FacingPhase.LOOKING})
        return self._status

    def _stalled(self, track_id: int, offset: float) -> bool:
        """Judge the last pulse by where it moved the toy; True after too many slow ones."""
        start, self._pulse_start = self._pulse_start, None
        if start is None or self._config.stall_rate == 0.0:
            return False
        if start.track_id != track_id:
            self._slow_pulses = 0  # a different toy: no comparison possible
            return False
        progress = pulse_progress(start.offset, offset, start.duration_s)
        if progress < self._config.stall_rate:
            self._slow_pulses += 1
            logger.debug("facing: slow pulse, %.3f image widths/s", progress)
        else:
            self._slow_pulses = 0
        return self._slow_pulses >= self._config.stall_pulses

    def _wait_or_lose(self, now: float) -> FacingStatus:
        if now - self._last_seen_s > self._config.lost_timeout_s:
            return self._finish(FacingOutcome.LOST, f"no toy for {self._config.lost_timeout_s:g} s")
        return self._status

    def _finish(self, outcome: FacingOutcome, detail: str) -> FacingStatus:
        self._drive.stop()
        self._pulse = None
        logger.info("facing: %s (%s, %d pulses)", outcome.value, detail, self._status.pulses)
        self._status = self._status.model_copy(
            update={"phase": FacingPhase.DONE, "outcome": outcome}
        )
        return self._status
