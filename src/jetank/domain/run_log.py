"""
What is kept of every autonomous run, to see later what went well and what to improve.

Layer: domain

A run has one :class:`RunRecord` (what, when, with which result) and many :class:`RunEvent`.
"""

from __future__ import annotations

from enum import Enum

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from jetank.domain.detection import BodyShape, BoundingBox, ImagePoint, Track
from jetank.domain.drop_off import DeliveryOutcome
from jetank.domain.grasp import GraspOutcome, GraspSubject
from jetank.domain.records import RecordId
from jetank.domain.servo import ServoState

_VALUE_OBJECT = ConfigDict(frozen=True, extra="forbid")


class RunResult(str, Enum):
    """How a run ended, whatever became of the toy."""

    FINISHED = "finished"
    """It got as far as grasping; :attr:`RunRecord.grasp` tells how that went."""
    NOT_REACHED = "not_reached"
    """The robot did not get into position for the toy, so it did not grasp."""
    STOPPED = "stopped"
    """Stopped from outside (Ctrl-C, a signal)."""
    FAILED = "failed"
    """Something broke: camera, model, motors, servos or storage."""


class RunRecord(BaseModel):
    """One run.

    Attributes:
        run_id: Unique ID, from the time it started; also the name of its folder.
        started_at: When it started, with time zone.
        command: What was run, e.g. ``grasp``.
        software: Version of the code, e.g. the git commit.
        subject: Which toy on which floor, as told by the operator.
        duration_s: How long it took; ``None`` if it never ended properly (power cut).
        result: How it ended; ``None`` like ``duration_s``.
        grasp: How the last grasp ended; ``None`` if there was none.
        attempt_id: Record of the last grasp in the grasp memory.
        delivery: What became of the toy; ``None`` if it was not to be delivered.
        detail: The last thing the robot said, or the error.
        photos: How many photos were saved.
        note: What a person saw, added afterwards.
    """

    model_config = _VALUE_OBJECT

    run_id: RecordId
    started_at: AwareDatetime
    command: str
    software: str = ""
    subject: GraspSubject = GraspSubject()
    duration_s: float | None = Field(default=None, ge=0.0)
    result: RunResult | None = None
    grasp: GraspOutcome | None = None
    attempt_id: RecordId | None = None
    delivery: DeliveryOutcome | None = None
    detail: str = ""
    photos: int = Field(default=0, ge=0)
    note: str = Field(default="", max_length=1000)


class Sighting(BaseModel):
    """A toy as the robot saw it: everything the driving goes by."""

    model_config = _VALUE_OBJECT

    track_id: int
    label: str
    confidence: float
    confirmed: bool
    box: BoundingBox
    aim: ImagePoint | None = None
    body: BodyShape | None = None


class RunEventKind(str, Enum):
    """What a :class:`RunEvent` tells."""

    STEP = "step"
    """A line shown to the operator: what the robot is doing."""
    LOG = "log"
    """A line of the program's log, with the measured values."""
    SEEN = "seen"
    """The toys in view, a few times per second."""
    SERVOS = "servos"
    """Temperature, voltage, load and faults of the servos."""
    PHOTO = "photo"
    """``text`` is the name of the photo taken then."""


class RunEvent(BaseModel):
    """Something that happened ``t_s`` seconds after the run started."""

    model_config = _VALUE_OBJECT

    t_s: float
    kind: RunEventKind
    text: str = ""
    seen: tuple[Sighting, ...] = ()
    servos: tuple[ServoState, ...] = ()


def sighting_of(track: Track) -> Sighting:
    """What is kept of ``track``."""
    return Sighting(
        track_id=track.track_id,
        label=track.label,
        confidence=track.confidence,
        confirmed=track.confirmed,
        box=track.box,
        aim=track.aim,
        body=track.body,
    )


def summary_line(run: RunRecord) -> str:
    """One line per run, e.g. ``20270102-132322-123456  cow on tile  33 s  not reached: …``."""
    toy = run.subject.animal + ("" if run.subject.floor is None else f" on {run.subject.floor}")
    took = "   ? s" if run.duration_s is None else f"{run.duration_s:4.0f} s"
    if run.result is None:
        ended = "never ended (power cut?)"
    elif run.grasp is not None:
        ended = run.grasp.value.replace("_", " ")
        if run.delivery is not None:
            ended += f", {run.delivery.value.replace('_', ' ')}"
    elif run.delivery is not None:
        ended = run.delivery.value.replace("_", " ")
    else:
        ended = run.result.value.replace("_", " ") + (f": {run.detail}" if run.detail else "")
    return f"{run.run_id}  {toy}  {took}  {ended}" + (f'  "{run.note}"' if run.note else "")
