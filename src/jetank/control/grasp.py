"""
Grasp and check: pick up the toy in the grasp zone and find out whether it came off the floor
(M4).

Layer: control

The robot stands still. The arm goes through the taught poses: jaws open, ``pre_grasp``,
``grasp``, close, ``carry``. The jaw tips swing down while they close, so with a ``closed`` pose
the arm rises as far as the jaws really close: they stay low around a thick body, and closing on
something thin does not press the tips on the floor.

Then the camera looks at the spot where the toy lay (see
:func:`~jetank.domain.grasp.toy_at_spot`) over a few fresh frames: still there is a miss,
gone is a lift; the jaws tell a firm hold from a thin one. A miss opens the jaws and goes back
to ``search``; a lift either stays in ``carry`` or, with ``put_back``, sets the toy down where it
was and goes back to ``search``.

:meth:`GraspSequence.step` never blocks: every servo command only starts a move, and the
sequence waits on the clock for it (the move's duration plus ``settle_s``). A servo that does
not answer or reports a fault ends the attempt as failed without further commands; the owner
of the arm and gripper brings them to a safe state (the arm parks, the jaws go limp).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from jetank.domain.grasp import GraspOutcome, JawReading, judge_grasp, pose_for_jaws, toy_at_spot
from jetank.domain.servo import ArmPose
from jetank.errors import ServoError, ServoVoltageError

if TYPE_CHECKING:
    from jetank.config.grasp import GraspConfig
    from jetank.control.arm import ArmController
    from jetank.control.gripper import GripperController
    from jetank.domain.servo import GripperCalibration
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


class GraspPhase(str, Enum):
    """What the sequence is doing right now."""

    STARTING = "starting"
    OPENING = "opening"
    LOWERING = "lowering"
    """Moving to ``pre_grasp``: jaws open just above the toy."""
    REACHING = "reaching"
    """Moving to ``grasp``: jaws around the toy."""
    CLOSING = "closing"
    LIFTING = "lifting"
    CHECKING = "checking"
    """Looking at the spot where the toy lay."""
    EASING = "easing"
    """The supply voltage is too low: holding with less force before putting the toy down."""
    PUTTING_DOWN = "putting_down"
    RELEASING = "releasing"
    RETURNING = "returning"
    """Going back to ``search``."""
    DONE = "done"


@dataclass(frozen=True)
class GraspPoses:
    """The taught arm poses the sequence moves through."""

    pre_grasp: ArmPose
    grasp: ArmPose
    carry: ArmPose
    search: ArmPose
    closed: ArmPose | None = None
    """Where empty, fully closed jaws just clear the floor; ``None`` = the arm does not rise."""


class GraspStatus(BaseModel):
    """Progress of one attempt, as returned by every step.

    Attributes:
        phase: What the sequence is doing.
        outcome: How it ended; ``None`` until ``phase`` is done.
        closed_jaws: Where the jaws stopped after closing.
        lifted_jaws: Where they were after lifting.
        toy_left_on_floor: The camera's verdict; ``None`` before the check or if it could
            not judge.
        detail: Why, for failures.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    phase: GraspPhase
    outcome: GraspOutcome | None = None
    closed_jaws: JawReading | None = None
    lifted_jaws: JawReading | None = None
    toy_left_on_floor: bool | None = None
    detail: str = ""


def put_down_pose(poses: GraspPoses, calibration: GripperCalibration, jaws: int | None) -> ArmPose:
    """The grasp pose at the height that suits jaws at ``jaws``, still closed around the toy.

    Without the lead: moving down, the arm does reach its target.
    """
    if poses.closed is None or jaws is None:
        return poses.grasp
    risen = pose_for_jaws(poses.grasp, poses.closed, calibration.jaw_gap(jaws))
    return ArmPose(positions={**poses.grasp.positions, **risen.positions})


class GraspSequence:
    """Grasps the toy in front of the robot and checks the result.

    The attempt starts with the first step. The arm and gripper are borrowed: the caller
    brings them to a safe state when done.

    Args:
        arm: Moves through the poses.
        gripper: Opens and closes, with its torque cap.
        perception: Newest tracks, for the check after lifting.
        clock: Same time base as the perception snapshots.
        config: Waits, the check spot and limits.
        poses: The taught poses.
        label: Detection label of the toys, e.g. ``toy_animal``.
        holding_margin: Counts short of closed at which the jaws count as holding.
    """

    def __init__(
        self,
        arm: ArmController,
        gripper: GripperController,
        perception: PerceptionFeed,
        clock: Clock,
        config: GraspConfig,
        poses: GraspPoses,
        label: str,
        holding_margin: int,
    ) -> None:
        self._arm = arm
        self._gripper = gripper
        self._perception = perception
        self._clock = clock
        self._config = config
        self._poses = poses
        self._label = label
        self._holding_margin = holding_margin
        self._started_s = clock.monotonic()
        self._wait_until_s = 0.0
        self._look_from_s = 0.0
        self._last_frame_s: float | None = None
        self._votes: list[bool] = []
        self._verdict = GraspOutcome.MISSED
        self._status = GraspStatus(phase=GraspPhase.STARTING)

    @property
    def status(self) -> GraspStatus:
        """The status after the last step."""
        return self._status

    def step(self) -> GraspStatus:
        """Advance the attempt; returns the new status. Does nothing once done."""
        if self._status.phase is GraspPhase.DONE:
            return self._status
        now = self._clock.monotonic()
        if now - self._started_s > self._config.time_limit_s:
            return self._finish(
                GraspOutcome.TIMED_OUT, f"no result in {self._config.time_limit_s:g} s"
            )
        try:
            if self._status.phase is GraspPhase.CLOSING:
                self._rise_with_jaws()
            if now < self._wait_until_s:
                return self._status
            return self._advance(now)
        except ServoVoltageError as exc:
            return self._too_little_power(now, str(exc))
        except ServoError as exc:
            return self._finish(GraspOutcome.FAILED, str(exc))

    def cancel(self) -> GraspStatus:
        """End the attempt (STOP, Ctrl-C) without moving anything further. Idempotent."""
        if self._status.phase is GraspPhase.DONE:
            return self._status
        return self._finish(GraspOutcome.CANCELLED, "cancelled")

    def _advance(self, now: float) -> GraspStatus:
        phase = self._status.phase
        settle_s = self._config.settle_s
        if phase is GraspPhase.STARTING:
            self._gripper.open()
            return self._enter(GraspPhase.OPENING, now + self._config.open_s)
        if phase is GraspPhase.OPENING:
            moving_s = self._arm.move_pose(self._poses.pre_grasp)
            return self._enter(GraspPhase.LOWERING, now + moving_s + settle_s)
        if phase is GraspPhase.LOWERING:
            moving_s = self._arm.move_pose(self._poses.grasp)
            return self._enter(GraspPhase.REACHING, now + moving_s + settle_s)
        if phase is GraspPhase.REACHING:
            self._gripper.shut()
            return self._enter(GraspPhase.CLOSING, now + self._config.close_s)
        if phase is GraspPhase.CLOSING:
            jaws = self._read_jaws()
            self._status = self._status.model_copy(update={"closed_jaws": jaws})
            if jaws.holding:
                self._gripper.ease()
            moving_s = self._arm.move_pose(self._poses.carry)
            wait_s = moving_s + settle_s + self._config.lift_hold_s
            return self._enter(GraspPhase.LIFTING, now + wait_s)
        if phase is GraspPhase.LIFTING:
            self._status = self._status.model_copy(update={"lifted_jaws": self._read_jaws()})
            self._look_from_s = now
            return self._enter(GraspPhase.CHECKING, now)
        if phase is GraspPhase.CHECKING:
            return self._check(now)
        if phase is GraspPhase.EASING:
            return self._put_down(now)
        if phase is GraspPhase.PUTTING_DOWN:
            self._gripper.open()
            return self._enter(GraspPhase.RELEASING, now + self._config.open_s)
        if phase is GraspPhase.RELEASING:
            return self._return_to_search(now)
        # RETURNING: back in the search pose
        return self._finish(self._verdict, self._status.detail)

    def _too_little_power(self, now: float, detail: str) -> GraspStatus:
        """Put a lifted toy down gently; going limp at once would drop it and the arm."""
        if self._status.phase not in {GraspPhase.LIFTING, GraspPhase.CHECKING}:
            return self._finish(GraspOutcome.FAILED, detail)
        logger.warning("grasp: %s, putting the toy down", detail)
        try:
            self._gripper.ease()
        except ServoError as exc:
            return self._finish(GraspOutcome.FAILED, str(exc))
        self._verdict = GraspOutcome.FAILED
        self._status = self._status.model_copy(update={"detail": detail})
        return self._enter(GraspPhase.EASING, now + self._config.settle_s)

    def _check(self, now: float) -> GraspStatus:
        """Vote over fresh frames whether the toy is still on the floor, then act on it."""
        snapshot = self._perception.snapshot()
        frame_s = snapshot.frame_s
        timed_out = now - self._look_from_s > self._config.check_timeout_s
        fresh = (
            snapshot.fault is None
            and not snapshot.stale
            and frame_s is not None
            and frame_s >= self._look_from_s
            and frame_s != self._last_frame_s
        )
        if fresh:
            self._last_frame_s = frame_s
            # The tracker remembers a toy for a while: only one seen in this frame counts, or
            # a lifted toy would still "lie" where it was seen before the lift.
            jaws = self._status.lifted_jaws
            empty = jaws is not None and not jaws.holding
            self._votes.append(
                toy_at_spot(snapshot.seen, self._label, self._config, jaws_empty=empty)
            )
            for track in snapshot.seen:
                logger.info(
                    "grasp: check frame %d: %s %.2f at x %.2f, top %.2f",
                    len(self._votes),
                    track.label,
                    track.confidence,
                    track.box.center[0],
                    track.box.y1,
                )
        if len(self._votes) < self._config.check_frames and not timed_out:
            return self._status
        left: bool | None = None
        if self._votes:
            left = 2 * sum(self._votes) > len(self._votes)
        else:
            logger.warning("grasp: no fresh frame to check the spot; the jaws decide")
        self._verdict = judge_grasp(left, self._status.lifted_jaws)
        self._status = self._status.model_copy(update={"toy_left_on_floor": left})
        logger.info(
            "grasp: %s (toy on the floor in %d of %d frames)",
            self._verdict.value,
            sum(self._votes),
            len(self._votes),
        )
        if self._verdict is GraspOutcome.MISSED:
            self._gripper.open()
            return self._return_to_search(now, at_least_s=self._config.open_s)
        if self._config.put_back:
            return self._put_down(now)
        return self._finish(self._verdict, "holding in the carry pose")

    def _return_to_search(self, now: float, at_least_s: float = 0.0) -> GraspStatus:
        moving_s = max(self._arm.move_pose(self._poses.search), at_least_s)
        return self._enter(GraspPhase.RETURNING, now + moving_s + self._config.settle_s)

    def _rise_with_jaws(self) -> None:
        """Raise the arm as far as the jaws have closed, so the tips stay off the floor."""
        closed = self._poses.closed
        if closed is None:
            return
        gap = self._gripper.calibration.jaw_gap(self._gripper.status().servo.position)
        self._arm.follow(pose_for_jaws(self._poses.grasp, closed, gap, self._config.closing_lead))

    def _put_down(self, now: float) -> GraspStatus:
        jaws = self._status.lifted_jaws
        position = None if jaws is None else jaws.position
        pose = put_down_pose(self._poses, self._gripper.calibration, position)
        moving_s = self._arm.move_pose(pose)
        return self._enter(GraspPhase.PUTTING_DOWN, now + moving_s + self._config.settle_s)

    def _read_jaws(self) -> JawReading:
        position = self._gripper.status().servo.position
        holding = self._gripper.calibration.is_holding(
            position, self._gripper.target, self._holding_margin
        )
        return JawReading(position=position, holding=holding)

    def _enter(self, phase: GraspPhase, until_s: float) -> GraspStatus:
        self._wait_until_s = until_s
        self._status = self._status.model_copy(update={"phase": phase})
        return self._status

    def _finish(self, outcome: GraspOutcome, detail: str) -> GraspStatus:
        logger.info("grasp: ended %s%s", outcome.value, f" ({detail})" if detail else "")
        self._status = self._status.model_copy(
            update={"phase": GraspPhase.DONE, "outcome": outcome, "detail": detail}
        )
        return self._status
