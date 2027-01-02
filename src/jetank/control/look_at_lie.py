"""
Look how the toy in front of the robot lies, over several frames, standing still.

Layer: control

:meth:`LookAtLie.step` never blocks and never moves anything.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.facing import choose_target
from jetank.domain.lie import ToyLie, combine, lie_of

if TYPE_CHECKING:
    from jetank.config.reposition import RepositionConfig
    from jetank.control.drive import DriveController
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class LookPhase(str, Enum):
    """What the behaviour is doing right now."""

    LOOKING = "looking"
    DONE = "done"


class LookOutcome(str, Enum):
    """How a look ended."""

    SEEN = "seen"
    NOT_SEEN = "not_seen"
    """No toy with an outline in enough frames."""
    PERCEPTION_FAILED = "perception_failed"
    """The camera or the model failed (fail-safe)."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""


class LookStatus(BaseModel):
    """Progress of a look; ``lie`` is set exactly when the outcome is ``SEEN``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: LookPhase
    outcome: LookOutcome | None = None
    lie: ToyLie | None = None


class LookAtLie:
    """Reads the way the nearest toy lies from ``look_frames`` fresh frames.

    Args:
        drive: Only ever stopped; not owned.
        perception: Newest tracks; not owned.
        clock: Same time base as the perception snapshots.
        config: How many frames, for how long, and the camera geometry.
        label: Detection label of the toys, e.g. ``toy_animal``.
    """

    def __init__(
        self,
        drive: DriveController,
        perception: PerceptionFeed,
        clock: Clock,
        config: RepositionConfig,
        label: str,
    ) -> None:
        self._drive = drive
        self._perception = perception
        self._clock = clock
        self._config = config
        self._label = label
        self._started_s = clock.monotonic()
        self._last_frame_s: float | None = None
        self._track_id: int | None = None
        self._lies: list[ToyLie] = []
        self._status = LookStatus(phase=LookPhase.LOOKING)

    @property
    def status(self) -> LookStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> LookStatus:
        """Take in the newest frame. Does nothing once done."""
        if self._status.phase is LookPhase.DONE:
            return self._status
        snapshot = self._perception.snapshot()
        if snapshot.fault is not None:
            return self._finish(LookOutcome.PERCEPTION_FAILED)
        frame_s = snapshot.frame_s
        if (
            not snapshot.stale
            and frame_s is not None
            and frame_s >= self._started_s
            and frame_s != self._last_frame_s
        ):
            self._last_frame_s = frame_s
            toy = choose_target(snapshot.seen, self._label, self._track_id)
            lie = None
            if toy is not None and toy.body is not None:
                self._track_id = toy.track_id
                lie = lie_of(toy.body, self._config.view)
            if lie is not None:
                self._lies.append(lie)
        if len(self._lies) >= self._config.look_frames:
            return self._finish(LookOutcome.SEEN, combine(self._lies))
        if self._clock.monotonic() - self._started_s > self._config.look_timeout_s:
            return self._finish(LookOutcome.NOT_SEEN)
        return self._status

    def cancel(self) -> LookStatus:
        """End the look. Idempotent."""
        if self._status.phase is LookPhase.DONE:
            return self._status
        return self._finish(LookOutcome.CANCELLED)

    def _finish(self, outcome: LookOutcome, lie: ToyLie | None = None) -> LookStatus:
        self._drive.stop()
        logger.info("look: %s %s", outcome.value, "" if lie is None else lie)
        self._status = LookStatus(phase=LookPhase.DONE, outcome=outcome, lie=lie)
        return self._status
