"""
``jetank approach``: face the nearest toy, then drive up to it until it is in the grasp zone
(M3), then stop.

Layer: app

Holds the arm in the ``search`` pose, waits until the camera model delivers results, turns
toward the nearest confirmed toy (:mod:`jetank.control.facing`), then drives to it
(:mod:`jetank.control.approach`). With ``--repeat`` it waits for Enter and tries again, so a
toy can be put back and tried from other distances and angles.

DRIVES THE ROBOT FORWARD, with no obstacle check yet: clear the area and keep the stair
blocked off. On exit, and on Ctrl-C or SIGTERM/SIGHUP, the motors stop first, then the arm
parks, then perception and the camera stop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING

from jetank.app.behaviour_runner import run_until_done
from jetank.app.face_command import run_facing
from jetank.app.standing_rig import arm_pose, open_turning_rig, target_label
from jetank.control.approach import ApproachPhase, ApproachStatus, ApproachToy
from jetank.control.facing import FaceTarget
from jetank.domain.approach import ApproachOutcome
from jetank.domain.facing import FacingOutcome
from jetank.domain.hidden_end import HiddenEnd
from jetank.drivers.system_clock import SystemClock

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.app.standing_rig import TurningRig
    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock

logger = logging.getLogger(__name__)


def cmd_approach(
    settings: JetankSettings, label: str | None, pose_name: str | None, repeat: bool
) -> int:
    """Face and approach the nearest toy once, or again after every Enter with ``repeat``.

    Returns:
        0 if the last attempt reached the grasp zone, 2 otherwise.

    Raises:
        JetankError: The label, pose, camera, model, servo bus or motors are not available.
    """
    target = target_label(settings, label)
    pose = None if pose_name is None else arm_pose(settings, pose_name)
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        rig = open_turning_rig(settings, pose_name, pose, clock, stack)
        outcome: ApproachOutcome | None = None
        try:
            while True:
                outcome = face_and_approach(rig, settings, target, clock, time.sleep)
                if not repeat or not _again():
                    break
        except KeyboardInterrupt as exc:
            rig.drive.stop()
            logger.info("approach stopped: %s", exc or "Ctrl-C")
            return 2
    return 0 if outcome is ApproachOutcome.REACHED else 2


def face_and_approach(
    rig: TurningRig,
    settings: JetankSettings,
    label: str,
    clock: Clock,
    sleep: Callable[[float], None],
    show: Callable[[str], None] = print,
    hidden_end: HiddenEnd | None = None,
) -> ApproachOutcome | None:
    """Turn toward the nearest toy, then drive up to it.

    Args:
        hidden_end: What is known of the toy from driving up to it before; default: nothing.

    Returns:
        How the approach ended, or ``None`` if facing did not centre a toy (it is not
        started then).
    """
    period_s = settings.teleop.tick_period_s
    facing = FaceTarget(rig.drive, rig.perception, clock, settings.facing, label)
    faced = run_facing(facing, rig.drive, sleep, period_s, show)
    if faced is not FacingOutcome.CENTRED:
        show(f"not approaching: facing ended {faced.value}")
        return None
    approach = ApproachToy(
        rig.drive,
        rig.perception,
        clock,
        settings.approach,
        label,
        hidden_end or HiddenEnd(settings.reposition.view),
    )
    status = run_until_done(approach, rig.drive, sleep, period_s, lambda s: show(describe(s)))
    return status.outcome


def describe(status: ApproachStatus) -> str:
    """One line about a new phase, e.g. ``driving (toy top 0.52, at +0.03)``."""
    where = ""
    if status.top is not None and status.offset is not None:
        where = f" (toy top {status.top:.2f}, at {status.offset:+.2f})"
    if status.phase is ApproachPhase.DONE:
        outcome = "?" if status.outcome is None else status.outcome.value
        return f"{outcome}{where}"
    return f"{status.phase.value}{where}"


def _again() -> bool:
    try:
        answer = input("Enter = approach again, q = quit: ")
    except EOFError:
        return False
    return answer.strip().lower() not in {"q", "quit", "exit"}
