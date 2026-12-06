"""
``jetank face``: turn in place until a toy is straight ahead (M2), then stop.

Layer: app

Holds the arm in the ``search`` pose, waits until the camera model delivers results, then
turns toward the nearest confirmed toy in short pulses (see
:mod:`jetank.control.facing`). With ``--repeat`` it waits for Enter and faces again, so a toy
can be moved and tried from several sides.

Moves the tracks: turning in place, or with ``facing.turn_forward`` (``--forward``) on a
forward arc, which moves the robot. First test with the tracks lifted; clear the area.
On exit, and on Ctrl-C or SIGTERM/SIGHUP, the motors stop first, then the arm parks, then
perception and the camera stop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING

from pydantic import ValidationError

from jetank.app.behaviour_runner import run_until_done
from jetank.app.standing_rig import arm_pose, open_turning_rig, target_label
from jetank.config.facing import FacingConfig
from jetank.control.facing import FaceTarget, FacingPhase, FacingStatus
from jetank.domain.facing import FacingOutcome
from jetank.drivers.system_clock import SystemClock
from jetank.errors import JetankError

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.config.settings import JetankSettings
    from jetank.control.drive import DriveController

logger = logging.getLogger(__name__)


def cmd_face(
    settings: JetankSettings, label: str | None, pose_name: str | None, repeat: bool
) -> int:
    """Face the nearest toy once, or again after every Enter with ``repeat``.

    Returns:
        0 if the last attempt ended centred, 2 otherwise.

    Raises:
        JetankError: The label, pose, camera, model, servo bus or motors are not available.
    """
    target = target_label(settings, label)
    pose = None if pose_name is None else arm_pose(settings, pose_name)
    clock = SystemClock()
    with contextlib.ExitStack() as stack:
        rig = open_turning_rig(settings, pose_name, pose, clock, stack)
        drive = rig.drive
        outcome: FacingOutcome | None = None
        try:
            while True:
                facing = FaceTarget(drive, rig.perception, clock, settings.facing, target)
                outcome = run_facing(facing, drive, time.sleep, settings.teleop.tick_period_s)
                if not repeat or not _again():
                    break
        except KeyboardInterrupt as exc:
            drive.stop()
            logger.info("face stopped: %s", exc or "Ctrl-C")
            return 2
    return 0 if outcome is FacingOutcome.CENTRED else 2


def with_turn(
    settings: JetankSettings, turn_speed: float | None, forward: float | None
) -> JetankSettings:
    """``settings`` with ``facing.turn_speed`` and ``facing.turn_forward`` replaced where given.

    Raises:
        JetankError: A value is outside ``0..1``.
    """
    changes = {
        key: value
        for key, value in (("turn_speed", turn_speed), ("turn_forward", forward))
        if value is not None
    }
    if not changes:
        return settings
    try:
        facing = FacingConfig.model_validate({**settings.facing.model_dump(), **changes})
    except ValidationError as exc:
        raise JetankError(f"invalid --speed/--forward: {exc}") from exc
    return settings.model_copy(update={"facing": facing})


def run_facing(
    facing: FaceTarget,
    drive: DriveController,
    sleep: Callable[[float], None],
    period_s: float,
    show: Callable[[str], None] = print,
) -> FacingOutcome:
    """Step ``facing`` and tick the drive watchdog every ``period_s`` until it is done.

    Every change of phase is shown as one line. The robot is stopped when this returns or
    raises (also on Ctrl-C).

    Returns:
        How the attempt ended.
    """
    status = run_until_done(facing, drive, sleep, period_s, lambda s: show(describe(s)))
    assert status.outcome is not None  # run_until_done returns only once done
    return status.outcome


def describe(status: FacingStatus) -> str:
    """One line about a new phase, e.g. ``turn left (toy at +0.21), pulse 3``."""
    where = "" if status.offset is None else f" (toy at {status.offset:+.2f})"
    if status.phase is FacingPhase.TURNING:
        side = "left" if (status.offset or 0.0) > 0 else "right"
        return f"turn {side}{where}, pulse {status.pulses}"
    if status.phase is FacingPhase.LOOKING:
        return "look"
    outcome = "?" if status.outcome is None else status.outcome.value
    return f"{outcome}{where} after {status.pulses} pulses"


def _again() -> bool:
    try:
        answer = input("Enter = face again, q = quit: ")
    except EOFError:
        return False
    return answer.strip().lower() not in {"q", "quit", "exit"}
