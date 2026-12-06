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

from jetank.domain.detection import BoundingBox
from jetank.domain.records import ImageRecord, LabelName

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


class JawReading(BaseModel):
    """Where the closed jaws stopped.

    Attributes:
        position: Raw servo position.
        holding: Stopped well short of closed: something is between them.
    """

    model_config = _VALUE_OBJECT

    position: int = Field(ge=0, le=1023)
    holding: bool


def toy_at_spot(tracks: Iterable[Track], label: str, config: GraspConfig) -> bool:
    """Whether a toy with ``label`` is at the spot where the grasped toy lay.

    Unconfirmed tracks count too: after a miss the toy may have been pushed and re-found.
    """
    for track in tracks:
        if track.label != label:
            continue
        x = track.box.center[0]
        if (
            abs(x - config.check_x) <= config.check_tolerance
            and abs(track.box.y1 - config.check_top) <= config.check_tolerance
        ):
            return True
    return False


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
        approach: How the approach ended, e.g. ``reached`` or ``off_centre``.
        closed_jaws: Where the jaws stopped after closing; ``None`` if not reached.
        lifted_jaws: Where they were after lifting; ``None`` if not reached.
        toy_left_on_floor: The camera's verdict after lifting; ``None`` if it could not judge.
        outcome: How the attempt ended.
        detail: Why, for failures; free text.
    """

    animal: LabelName = UNKNOWN_ANIMAL
    toy_box: BoundingBox | None = None
    approach: str = ""
    closed_jaws: JawReading | None = None
    lifted_jaws: JawReading | None = None
    toy_left_on_floor: bool | None = None
    outcome: GraspOutcome
    detail: str = ""
