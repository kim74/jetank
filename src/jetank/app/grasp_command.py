"""
``jetank grasp``: face the nearest toy, drive up to it, grasp it and check that it came off the
floor (M4); then put it back down. Every attempt is saved in the animal's folder.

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
from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter, ValidationError

from jetank.app.approach_command import face_and_approach
from jetank.app.behaviour_runner import run_until_done
from jetank.app.grasp_rig import open_grasping_rig
from jetank.app.standing_rig import POSE_SETTLE_S, arm_pose, target_label
from jetank.control.grasp import GraspPhase, GraspPoses, GraspSequence, GraspStatus
from jetank.domain.approach import ApproachOutcome
from jetank.domain.facing import choose_target
from jetank.domain.grasp import GraspAttempt, GraspOutcome
from jetank.domain.records import LabelName, record_id_for
from jetank.drivers.grasp_memory_directory import GraspMemoryDirectory
from jetank.drivers.system_clock import SystemClock
from jetank.errors import JetankError

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.app.grasp_rig import GraspingRig
    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.grasp_memory import GraspMemory

logger = logging.getLogger(__name__)

#: Approach outcomes close enough to try a grasp (off centre was still between the jaws).
GRASPABLE: Final = frozenset({ApproachOutcome.REACHED, ApproachOutcome.OFF_CENTRE})
_ANIMAL: Final[TypeAdapter[str]] = TypeAdapter(LabelName)


def animal_name(text: str) -> str:
    """``text`` as an animal name (lower case, trimmed).

    Raises:
        JetankError: Not a valid name (letters, digits, spaces, ``-`` and ``_``).
    """
    try:
        return _ANIMAL.validate_python(text)
    except ValidationError as exc:
        raise JetankError(f"invalid --animal {text!r}: letters, digits, spaces, - and _") from exc


def cmd_grasp(settings: JetankSettings, animal: str, label: str | None, repeat: bool) -> int:
    """Approach and grasp the nearest toy once, or again after every Enter with ``repeat``.

    Returns:
        0 if the last attempt lifted the toy, 2 otherwise.

    Raises:
        JetankError: The animal name, label, a pose, the camera, model, servo bus or motors
            are not available.
    """
    name = animal_name(animal)
    target = target_label(settings, label)
    poses = grasp_poses(settings)
    memory = GraspMemoryDirectory(settings.grasp.memory_directory)
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        rig = open_grasping_rig(settings, poses.search, clock, stack)
        outcome: GraspOutcome | None = None
        try:
            while True:
                attempt = grasp_once(
                    rig, settings, poses, target, name, clock, time.sleep, memory, _now
                )
                outcome = None if attempt is None else attempt.outcome
                if not repeat or not _again():
                    break
        except KeyboardInterrupt as exc:
            rig.drive.stop()
            logger.info("grasp stopped: %s", exc or "Ctrl-C")
            return 2
    return 0 if outcome is not None and outcome.lifted else 2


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
    )


def grasp_once(
    rig: GraspingRig,
    settings: JetankSettings,
    poses: GraspPoses,
    label: str,
    animal: str,
    clock: Clock,
    sleep: Callable[[float], None],
    memory: GraspMemory,
    now: Callable[[], datetime],
    show: Callable[[str], None] = print,
) -> GraspAttempt | None:
    """Face, approach and grasp the nearest toy; save the attempt in ``animal``'s folder.

    Returns:
        The saved attempt, or ``None`` if the approach did not reach the toy (nothing is
        grasped or saved then).

    Raises:
        StorageError: The attempt could not be saved.
    """
    sleep(rig.arm.move_pose(poses.search) + POSE_SETTLE_S)  # after a failure it may be anywhere
    approached = face_and_approach(rig.turning, settings, label, clock, sleep, show)
    if approached not in GRASPABLE:
        show(f"not grasping: approach ended {'-' if approached is None else approached.value}")
        return None
    assert approached is not None  # GRASPABLE holds no None
    snapshot = rig.perception.snapshot()
    toy = choose_target(snapshot.targets, label, None)
    before = rig.jpeg()
    sequence = GraspSequence(
        rig.arm,
        rig.gripper,
        rig.perception,
        clock,
        settings.grasp,
        poses,
        label,
        settings.gripper.holding_margin,
    )
    period_s = settings.teleop.tick_period_s
    status = run_until_done(sequence, rig.drive, sleep, period_s, lambda s: show(describe(s)))
    assert status.outcome is not None  # run_until_done returns only once done
    moment = now()
    attempt = GraspAttempt(
        record_id=record_id_for(moment),
        recorded_at=moment,
        animal=animal,
        toy_box=None if toy is None else toy.box,
        approach=approached.value,
        closed_jaws=status.closed_jaws,
        lifted_jaws=status.lifted_jaws,
        toy_left_on_floor=status.toy_left_on_floor,
        outcome=status.outcome,
        detail=status.detail,
    )
    saved = memory.save(attempt, before)
    show(f"saved attempt {saved.record_id} for '{animal}'")
    return saved


def describe(status: GraspStatus) -> str:
    """One line about a new phase, e.g. ``held (jaws 798, holding; toy off the floor)``."""
    if status.phase is not GraspPhase.DONE:
        return f"{status.phase.value}".replace("_", " ")
    outcome = "?" if status.outcome is None else status.outcome.value
    facts = []
    if status.lifted_jaws is not None:
        held = "holding" if status.lifted_jaws.holding else "closed"
        facts.append(f"jaws {status.lifted_jaws.position}, {held}")
    if status.toy_left_on_floor is not None:
        facts.append("toy still on the floor" if status.toy_left_on_floor else "toy off the floor")
    if status.detail:
        facts.append(status.detail)
    return f"{outcome} ({'; '.join(facts)})" if facts else outcome


def _now() -> datetime:
    return datetime.now().astimezone()


def _again() -> bool:
    try:
        answer = input("Enter = grasp again, q = quit: ")
    except EOFError:
        return False
    return answer.strip().lower() not in {"q", "quit", "exit"}
