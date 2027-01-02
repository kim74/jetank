"""
``jetank grasp``: face the nearest toy, drive up to it, grasp it and check that it came off the
floor (M4); then put it back down. A miss is tried again (:mod:`jetank.app.grasp_attempt`).
Every attempt is saved in the animal's folder, and every run in ``runs.directory``.

Layer: app

DRIVES THE ROBOT AND MOVES THE ARM, with no obstacle check: clear the area and keep the stair
blocked off. The gripper's torque cap always applies. With ``--repeat`` it waits for Enter and
tries again, so the toy can be laid down another way. On exit, and on Ctrl-C or SIGTERM/SIGHUP,
the motors stop first, then the arm parks, then the jaws go limp, then perception and the
camera stop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from jetank.app.deliver import deliver
from jetank.app.grasp_attempt import grasp_with_retries
from jetank.app.grasp_rig import open_grasping_rig
from jetank.app.run_recorder import RunRecorder
from jetank.app.runs_command import run_store
from jetank.app.software import software_version
from jetank.app.standing_rig import arm_pose, target_label
from jetank.config.grasp import GraspConfig
from jetank.control.grasp import GraspPoses
from jetank.domain.drop_off import DeliveryOutcome
from jetank.domain.grasp import GraspOutcome, GraspSubject
from jetank.domain.records import LabelName, record_id_for
from jetank.domain.run_log import RunRecord
from jetank.drivers.grasp_memory_directory import GraspMemoryDirectory
from jetank.drivers.system_clock import SystemClock
from jetank.errors import JetankError

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from jetank.app.grasp_rig import GraspingRig
    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock

logger = logging.getLogger(__name__)

_NAME: Final[TypeAdapter[str]] = TypeAdapter(LabelName)


@dataclass(frozen=True)
class GraspOptions:
    """What the operator chose on the command line.

    Attributes:
        animal: Which toy it is.
        floor: Floor type, for the records; ``None`` if not given.
        label: Detection label of the toys; ``None`` for the model's first toy class.
        tries: Grasps per run instead of ``grasp.max_tries``; ``None`` keeps the config.
        repeat: Wait for Enter after each run and start another.
        deliver: Carry a lifted toy to the drop-off instead of putting it back.
    """

    animal: str
    floor: str | None = None
    label: str | None = None
    tries: int | None = None
    repeat: bool = False
    deliver: bool = False


def label_name(text: str, option: str) -> str:
    """``text`` as an animal or floor name (lower case, trimmed).

    Raises:
        JetankError: Not a valid name (letters, digits, spaces, ``-`` and ``_``).
    """
    try:
        return _NAME.validate_python(text)
    except ValidationError as exc:
        raise JetankError(f"invalid {option} {text!r}: letters, digits, spaces, - and _") from exc


def with_tries(settings: JetankSettings, tries: int | None) -> JetankSettings:
    """``settings`` with ``grasp.max_tries`` replaced by ``tries``, unless that is ``None``.

    Raises:
        JetankError: ``tries`` is outside the limits of ``grasp.max_tries``.
    """
    if tries is None:
        return settings
    try:
        grasp = GraspConfig.model_validate({**settings.grasp.model_dump(), "max_tries": tries})
    except ValidationError as exc:
        raise JetankError(f"invalid --tries {tries}: {exc.errors()[0]['msg']}") from exc
    return settings.model_copy(update={"grasp": grasp})


def cmd_grasp(settings: JetankSettings, options: GraspOptions) -> int:
    """Approach and grasp the nearest toy, retrying confirmed misses; again with ``repeat``.

    Returns:
        0 if the last attempt lifted the toy (and delivered it, if asked to), 2 otherwise.

    Raises:
        JetankError: A name, the tries, the label, a pose, the camera, model, servo bus or motors
            are not available.
    """
    floor = None if options.floor is None else label_name(options.floor, "--floor")
    subject = GraspSubject(animal=label_name(options.animal, "--animal"), floor=floor)
    settings = with_tries(settings, options.tries)
    if options.deliver:
        settings = for_delivery(settings)
    target = target_label(settings, options.label)
    poses = grasp_poses(settings)
    memory = GraspMemoryDirectory(settings.grasp.memory_directory)
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        rig = open_grasping_rig(settings, poses.search, clock, stack)
        outcome: GraspOutcome | None = None
        delivery: DeliveryOutcome | None = None
        try:
            while True:
                with _recorder(rig, settings, subject, clock, "grasp") as recorder:
                    show = print if recorder is None else recorder.show
                    attempt = grasp_with_retries(
                        rig,
                        settings,
                        poses,
                        target,
                        subject,
                        clock,
                        time.sleep,
                        memory,
                        _now,
                        show,
                    )
                    if recorder is not None:
                        recorder.grasped(attempt)
                    outcome = None if attempt is None else attempt.outcome
                    delivery = None
                    if options.deliver and outcome is not None and outcome.lifted:
                        delivery = deliver(rig, settings, poses, clock, time.sleep, show)
                        if recorder is not None:
                            recorder.delivered(delivery)
                if not options.repeat or not _again():
                    break
        except KeyboardInterrupt as exc:
            rig.drive.stop()
            logger.info("grasp stopped: %s", exc or "Ctrl-C")
            return 2
    if options.deliver:
        return 0 if delivery is DeliveryOutcome.DELIVERED else 2
    return 0 if outcome is not None and outcome.lifted else 2


def for_delivery(settings: JetankSettings) -> JetankSettings:
    """``settings`` with the marker looked for, and a lifted toy kept in the jaws."""
    return settings.model_copy(
        update={
            "deliver": settings.deliver.model_copy(update={"enabled": True}),
            "grasp": settings.grasp.model_copy(update={"put_back": False}),
        }
    )


def cmd_deliver(settings: JetankSettings) -> int:
    """The way to the drop-off alone, with empty jaws: find the marker, drive there, go through
    the motions of putting a toy down, back away.

    Returns:
        0 if the drop-off was reached, 2 otherwise.

    Raises:
        JetankError: A pose, the camera, model, servo bus or motors are not available.
    """
    settings = for_delivery(settings)
    poses = grasp_poses(settings)
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        rig = open_grasping_rig(settings, poses.search, clock, stack)
        try:
            with _recorder(rig, settings, GraspSubject(), clock, "deliver") as recorder:
                show = print if recorder is None else recorder.show
                delivery = deliver(rig, settings, poses, clock, time.sleep, show, holding=False)
                if recorder is not None:
                    recorder.delivered(delivery)
        except KeyboardInterrupt as exc:
            rig.drive.stop()
            logger.info("deliver stopped: %s", exc or "Ctrl-C")
            return 2
    return 0 if delivery is DeliveryOutcome.DELIVERED else 2


def _recorder(
    rig: GraspingRig, settings: JetankSettings, subject: GraspSubject, clock: Clock, command: str
) -> AbstractContextManager[RunRecorder | None]:
    """Records one run, if that is switched on."""
    if not settings.runs.enabled:
        return contextlib.nullcontext()
    started_at = _now()
    run = RunRecord(
        run_id=record_id_for(started_at),
        started_at=started_at,
        command=command,
        software=software_version(),
        subject=subject,
    )
    return RunRecorder(
        run_store(settings),
        run,
        settings.model_dump_json(indent=2),
        settings.runs,
        clock,
        rig.perception,
        rig.jpeg,
        rig.servos,
    )


def grasp_poses(settings: JetankSettings) -> GraspPoses:
    """The taught poses named in ``grasp``.

    Raises:
        ConfigurationError: One of them is not in ``arm.poses``.
    """
    config = settings.grasp
    return GraspPoses(
        pre_grasp=arm_pose(settings, config.pre_grasp_pose),
        grasp=arm_pose(settings, config.grasp_pose),
        carry=arm_pose(settings, config.carry_pose),
        search=arm_pose(settings, config.search_pose),
        closed=None if config.closed_pose is None else arm_pose(settings, config.closed_pose),
    )


def _now() -> datetime:
    return datetime.now().astimezone()


def _again() -> bool:
    try:
        answer = input("Enter = grasp again, q = quit: ")
    except EOFError:
        return False
    return answer.strip().lower() not in {"q", "quit", "exit"}
