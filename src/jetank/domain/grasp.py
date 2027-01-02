"""
"Grasp and check" decisions and the record of every attempt (M4).

Layer: domain

Pure functions; :class:`~jetank.control.grasp.GraspSequence` applies them over time. Every
attempt becomes a :class:`GraspAttempt`, saved in a folder per animal: the data that later
learns which way of grasping works for which animal.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

from jetank.domain.detection import BoundingBox, ImagePoint
from jetank.domain.records import ImageRecord, LabelName
from jetank.domain.servo import MAX_POSITION, ArmPose, JointName

if TYPE_CHECKING:
    from collections.abc import Iterable

    from jetank.config.grasp import GraspConfig
    from jetank.domain.detection import Track

_VALUE_OBJECT: Final = ConfigDict(frozen=True, extra="forbid")

#: Animal name for attempts whose animal nobody named.
UNKNOWN_ANIMAL: Final = "unknown"


class GraspOutcome(str, Enum):
    """How a grasp attempt ended."""

    HELD = "held"
    """Lifted: the spot is empty and the jaws stopped short of closed."""
    HELD_THIN = "held_thin"
    """Lifted, by something thin: the spot is empty, but the jaws closed as if empty."""
    MISSED = "missed"
    """The toy is still on the floor (or slipped out of the jaws)."""
    FAILED = "failed"
    """A servo did not answer or reported a fault."""
    TIMED_OUT = "timed_out"
    """``time_limit_s`` used up."""
    CANCELLED = "cancelled"
    """Stopped from outside (STOP, Ctrl-C)."""

    @property
    def lifted(self) -> bool:
        """Whether the toy came off the floor."""
        return self in {GraspOutcome.HELD, GraspOutcome.HELD_THIN}


def pose_for_jaws(opened: ArmPose, closed: ArmPose, jaw_gap: float, lead: int = 0) -> ArmPose:
    """The arm pose that keeps the jaw tips just above the floor at this jaw position.

    The tips swing down on their links while they close: fast at first, hardly at all near
    the end. The pose therefore goes from ``opened`` to ``closed`` with the square of the gap.

    Args:
        opened: Grasp pose for fully open jaws.
        closed: Grasp pose for empty jaws closed all the way.
        jaw_gap: 1.0 = fully open, 0.0 = closed (``GripperCalibration.jaw_gap``).
        lead: Counts to aim further, in the direction from ``opened`` to ``closed``: a joint
            that lifts the arm stops short of its target.

    Returns:
        A position for every joint that is in both poses.

    Raises:
        ValueError: The poses have no joint in common.
    """
    share = 1.0 - jaw_gap**2
    positions: dict[JointName, int] = {}
    for joint, start in opened.positions.items():
        if joint not in closed.positions:
            continue
        travel = closed.positions[joint] - start
        moved = round(share * travel)
        if moved:
            moved += lead if travel > 0 else -lead
        positions[joint] = max(0, min(MAX_POSITION, start + moved))
    if not positions:
        raise ValueError("the open and closed grasp poses have no joint in common")
    return ArmPose(positions=positions)


class JawReading(BaseModel):
    """Where the closed jaws stopped.

    Attributes:
        position: Raw servo position.
        holding: Stopped well short of closed: something is between them.
    """

    model_config = _VALUE_OBJECT

    position: int = Field(ge=0, le=1023)
    holding: bool


def toy_at_spot(
    tracks: Iterable[Track], label: str, config: GraspConfig, *, jaws_empty: bool = False
) -> bool:
    """Whether a toy with ``label`` is at the spot where the grasped toy lay.

    A toy closer than the spot (lower in the image) is on the floor too; a held one is higher.
    Unconfirmed tracks count too: after a miss the toy may have been pushed and re-found.
    Weak detections (below ``check_confidence``) do not: they may be a held toy's shadow.

    Args:
        tracks: What the camera sees in the carry pose.
        label: Detection label of the toys.
        config: The check spot and its tolerances.
        jaws_empty: The jaws closed as far as empty ones. Then it is enough that any part of the
            toy's box is at the spot: of a large toy lying across, only one half may be boxed
            (2027-01-02). With something firm in the jaws its middle must be there, or it is
            another toy.
    """
    for track in tracks:
        if track.label != label or track.confidence < config.check_confidence:
            continue
        x = track.box.center[0]
        if jaws_empty:
            x = min(max(config.check_x, track.box.x1), track.box.x2)  # the box's nearest part
        if (
            abs(x - config.check_x) <= config.check_tolerance
            and track.box.y1 >= config.check_top - config.check_rise
        ):
            return True
    return False


def worth_retrying(outcome: GraspOutcome, toy_left_on_floor: bool | None) -> bool:
    """Whether to try again: only a miss with the toy seen on the floor.

    The jaws alone never justify a retry: on thin parts they stop where empty jaws stop, so a
    toy may be in them. Failures, timeouts and cancellations end the run.
    """
    return outcome is GraspOutcome.MISSED and toy_left_on_floor is True


class GraspSubject(BaseModel):
    """What the operator says is being grasped, and on what.

    Attributes:
        animal: Which toy, or ``unknown``.
        floor: Floor type, e.g. ``tile`` or ``carpet``; ``None`` if not given.
    """

    model_config = _VALUE_OBJECT

    animal: LabelName = UNKNOWN_ANIMAL
    floor: LabelName | None = None


def judge_grasp(toy_left_on_floor: bool | None, lifted_jaws: JawReading | None) -> GraspOutcome:
    """The outcome from the camera check and the jaws after lifting.

    Args:
        toy_left_on_floor: The camera's verdict; ``None`` if it could not judge, then the
            jaws decide.
        lifted_jaws: Where the jaws were after lifting; ``None`` if they could not be read.

    Returns:
        ``MISSED``, ``HELD`` or ``HELD_THIN`` (never a failure: those are decided elsewhere).
    """
    holding = lifted_jaws is not None and lifted_jaws.holding
    if toy_left_on_floor is None:
        return GraspOutcome.HELD if holding else GraspOutcome.MISSED
    if toy_left_on_floor:
        return GraspOutcome.MISSED
    return GraspOutcome.HELD if holding else GraspOutcome.HELD_THIN


class GraspAttempt(ImageRecord):
    """One grasp attempt, as saved in the animal's folder; the image shows the toy before.

    Attributes (besides those of :class:`~jetank.domain.records.ImageRecord`):
        animal: Which toy, as named by the operator, or ``unknown``.
        toy_box: The toy's box in the search pose before grasping; ``None`` if not seen.
        toy_aim: Where the robot aimed on the toy (its thickest part); ``None`` if not seen or
            without an outline.
        approach: How the approach ended, e.g. ``reached`` or ``off_centre``.
        closed_jaws: Where the jaws stopped after closing; ``None`` if not reached.
        lifted_jaws: Where they were after lifting; ``None`` if not reached.
        toy_left_on_floor: The camera's verdict after lifting; ``None`` if it could not judge.
        outcome: How the attempt ended.
        detail: Why, for failures; free text.
        try_number: 1 for the first grasp of a run, 2 for the first retry, and so on.
        floor: Floor type, as named by the operator; ``None`` if not given.
        grasp_pose: The arm pose the jaws started closing in; ``None`` in records before 2026-12-26.
        lifted_image_file: Name of the image taken in the carry pose after lifting, if any.
    """

    animal: LabelName = UNKNOWN_ANIMAL
    toy_box: BoundingBox | None = None
    toy_aim: ImagePoint | None = None
    approach: str = ""
    closed_jaws: JawReading | None = None
    lifted_jaws: JawReading | None = None
    toy_left_on_floor: bool | None = None
    outcome: GraspOutcome
    detail: str = ""
    try_number: int = Field(default=1, ge=1)
    floor: LabelName | None = None
    grasp_pose: ArmPose | None = None
    lifted_image_file: str | None = None
