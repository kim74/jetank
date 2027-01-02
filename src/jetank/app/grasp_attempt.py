"""
One grasp attempt from facing the toy to the saved record, and trying again after a miss (M4).

Layer: app

DRIVES THE ROBOT AND MOVES THE ARM; see :mod:`jetank.app.grasp_command` for the command and
how everything is brought to a safe state.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from jetank.app.approach_command import face_and_approach
from jetank.app.behaviour_runner import run_until_done
from jetank.app.find_toy import find_toy
from jetank.app.line_up import LineUpOutcome, line_up, near_toy
from jetank.app.standing_rig import POSE_SETTLE_S
from jetank.control.back_off import BackOff, BackOffOutcome
from jetank.control.grasp import GraspPhase, GraspPoses, GraspSequence, GraspStatus
from jetank.domain.approach import ApproachOutcome
from jetank.domain.facing import choose_target
from jetank.domain.grasp import GraspAttempt, GraspSubject, worth_retrying
from jetank.domain.hidden_end import HiddenEnd
from jetank.domain.records import record_id_for

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from jetank.app.grasp_rig import GraspingRig
    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.grasp_memory import GraspMemory

#: Approach outcomes close enough to try a grasp (off centre was still between the jaws).
GRASPABLE: Final = frozenset({ApproachOutcome.REACHED, ApproachOutcome.OFF_CENTRE})


def grasp_with_retries(
    rig: GraspingRig,
    settings: JetankSettings,
    poses: GraspPoses,
    label: str,
    subject: GraspSubject,
    clock: Clock,
    sleep: Callable[[float], None],
    memory: GraspMemory,
    now: Callable[[], datetime],
    show: Callable[[str], None] = print,
) -> GraspAttempt | None:
    """:func:`grasp_once`, then back off and try again while the toy is seen on the floor.

    At most ``grasp.max_tries`` grasps; every one is saved.

    Returns:
        The last attempt, or ``None`` if the last approach did not reach the toy.

    Raises:
        StorageError: An attempt could not be saved.
    """
    config = settings.grasp
    attempt: GraspAttempt | None = None
    for number in range(1, config.max_tries + 1):
        if number > 1:
            show(f"backing off for try {number} of {config.max_tries}")
            back_off = BackOff(
                rig.drive, rig.perception, clock, config.retry_back_speed, config.retry_back_s
            )
            period_s = settings.teleop.tick_period_s
            backed = run_until_done(back_off, rig.drive, sleep, period_s, lambda _: None)
            if backed.outcome is not BackOffOutcome.BACKED_OFF:
                show("not trying again: the camera or the model failed")
                return attempt
        attempt = grasp_once(
            rig, settings, poses, label, subject, clock, sleep, memory, now, show, number
        )
        if attempt is None or not worth_retrying(attempt.outcome, attempt.toy_left_on_floor):
            return attempt
    show(f"giving up on '{subject.animal}' after {config.max_tries} missed")
    return attempt


def grasp_once(
    rig: GraspingRig,
    settings: JetankSettings,
    poses: GraspPoses,
    label: str,
    subject: GraspSubject,
    clock: Clock,
    sleep: Callable[[float], None],
    memory: GraspMemory,
    now: Callable[[], datetime],
    show: Callable[[str], None] = print,
    try_number: int = 1,
) -> GraspAttempt | None:
    """Face, approach and grasp the nearest toy; save the attempt in the animal's folder.

    If no toy is in view, the robot looks around for one (``look_around``).
    With ``reposition.enabled`` the robot first drives round to the end of a toy lying across.

    Returns:
        The saved attempt, or ``None`` if the robot did not get into position for the toy
        (nothing is grasped or saved then).

    Raises:
        StorageError: The attempt could not be saved.
    """
    sleep(rig.arm.move_pose(poses.search) + POSE_SETTLE_S)  # after a failure it may be anywhere
    if not find_toy(rig.turning, settings, label, clock, sleep, show):
        show("not grasping: no toy found")
        return None
    hidden_end = HiddenEnd(settings.reposition.view)
    if settings.reposition.enabled:
        lined_up = line_up(rig.turning, settings, label, clock, sleep, show, hidden_end)
        if lined_up is not LineUpOutcome.READY:
            show(f"not grasping: lining up ended {lined_up.value}")
            return None
        settings = near_toy(settings)
    approached = face_and_approach(rig.turning, settings, label, clock, sleep, show, hidden_end)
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
    lifted: bytes | None = None

    def on_phase(status: GraspStatus) -> None:
        nonlocal lifted
        if status.phase is GraspPhase.CHECKING:  # the arm rests in the carry pose
            lifted = rig.jpeg()
        show(describe(status))

    status = run_until_done(sequence, rig.drive, sleep, period_s, on_phase)
    assert status.outcome is not None  # run_until_done returns only once done
    moment = now()
    attempt = GraspAttempt(
        record_id=record_id_for(moment),
        recorded_at=moment,
        animal=subject.animal,
        toy_box=None if toy is None else toy.box,
        toy_aim=None if toy is None else toy.aim,
        approach=approached.value,
        closed_jaws=status.closed_jaws,
        lifted_jaws=status.lifted_jaws,
        toy_left_on_floor=status.toy_left_on_floor,
        outcome=status.outcome,
        detail=status.detail,
        try_number=try_number,
        floor=subject.floor,
        grasp_pose=poses.grasp,
    )
    saved = memory.save(attempt, before, lifted)
    show(f"saved attempt {saved.record_id} for '{subject.animal}'")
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
