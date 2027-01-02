"""
Put a held toy down in front of the robot, which stands still (M5).

Layer: control
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.control.grasp import put_down_pose
from jetank.errors import ServoError

if TYPE_CHECKING:
    from jetank.config.grasp import GraspConfig
    from jetank.control.arm import ArmController
    from jetank.control.grasp import GraspPoses
    from jetank.control.gripper import GripperController
    from jetank.interfaces.clock import Clock

logger = logging.getLogger(__name__)


class PlacePhase(str, Enum):
    """What the sequence is doing right now."""

    STARTING = "starting"
    LOWERING = "lowering"
    """To ``pre_grasp``, above the floor."""
    PUTTING_DOWN = "putting_down"
    RELEASING = "releasing"
    RETURNING = "returning"
    """Back to ``search``."""
    DONE = "done"


class PlaceOutcome(str, Enum):
    """How it ended."""

    PLACED = "placed"
    FAILED = "failed"
    """A servo failed."""
    CANCELLED = "cancelled"


class PlaceStatus(BaseModel):
    """Progress; ``outcome`` is ``None`` until ``phase`` is done."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: PlacePhase
    outcome: PlaceOutcome | None = None
    detail: str = ""


class PlaceToy:
    """Lowers the arm, opens the jaws and raises the arm again.

    Args:
        arm: Moves through the poses; borrowed.
        gripper: Holds the toy; borrowed.
        clock: Times the moves.
        config: Waits after the moves.
        poses: The taught poses.
    """

    def __init__(
        self,
        arm: ArmController,
        gripper: GripperController,
        clock: Clock,
        config: GraspConfig,
        poses: GraspPoses,
    ) -> None:
        self._arm = arm
        self._gripper = gripper
        self._clock = clock
        self._config = config
        self._poses = poses
        self._wait_until_s = 0.0
        self._status = PlaceStatus(phase=PlacePhase.STARTING)

    @property
    def status(self) -> PlaceStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> PlaceStatus:
        """Advance; returns the new status. Does nothing once done."""
        if self._status.phase is PlacePhase.DONE or self._clock.monotonic() < self._wait_until_s:
            return self._status
        try:
            return self._advance()
        except ServoError as exc:
            return self._finish(PlaceOutcome.FAILED, str(exc))

    def cancel(self) -> PlaceStatus:
        """End without moving anything further. Idempotent."""
        if self._status.phase is PlacePhase.DONE:
            return self._status
        return self._finish(PlaceOutcome.CANCELLED)

    def _advance(self) -> PlaceStatus:
        phase = self._status.phase
        settle_s = self._config.settle_s
        if phase is PlacePhase.STARTING:
            moving_s = self._arm.move_pose(self._poses.pre_grasp)
            return self._enter(PlacePhase.LOWERING, moving_s + settle_s)
        if phase is PlacePhase.LOWERING:
            jaws = self._gripper.status().servo.position
            pose = put_down_pose(self._poses, self._gripper.calibration, jaws)
            return self._enter(PlacePhase.PUTTING_DOWN, self._arm.move_pose(pose) + settle_s)
        if phase is PlacePhase.PUTTING_DOWN:
            self._gripper.open()
            return self._enter(PlacePhase.RELEASING, self._config.open_s)
        if phase is PlacePhase.RELEASING:
            moving_s = self._arm.move_pose(self._poses.search)
            return self._enter(PlacePhase.RETURNING, moving_s + settle_s)
        return self._finish(PlaceOutcome.PLACED)

    def _enter(self, phase: PlacePhase, wait_s: float) -> PlaceStatus:
        self._wait_until_s = self._clock.monotonic() + wait_s
        self._status = PlaceStatus(phase=phase)
        return self._status

    def _finish(self, outcome: PlaceOutcome, detail: str = "") -> PlaceStatus:
        logger.info("place: %s%s", outcome.value, f" ({detail})" if detail else "")
        self._status = PlaceStatus(phase=PlacePhase.DONE, outcome=outcome, detail=detail)
        return self._status
