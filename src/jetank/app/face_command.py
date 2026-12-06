"""
``jetank face``: turn in place until a toy is straight ahead (M2), then stop.

Layer: app

Holds the arm in the ``search`` pose, waits until the camera model delivers results, then
turns toward the nearest confirmed toy in short pulses (see
:mod:`jetank.control.facing`). With ``--repeat`` it waits for Enter and faces again, so a toy
can be moved and tried from several sides.

Moves the tracks (turning in place only, never forward): first test with the tracks lifted.
On exit, and on Ctrl-C or SIGTERM/SIGHUP, the motors stop first, then the arm parks, then
perception and the camera stop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from typing import TYPE_CHECKING, Final

from jetank.app.signals import raise_on_termination_signals
from jetank.app.standing_rig import (
    arm_pose,
    hold_pose,
    new_perception_loop,
    open_analyzer,
    open_frames,
    start_perception,
    target_label,
)
from jetank.app.wiring import build_motor_driver
from jetank.control.drive import DriveController
from jetank.control.facing import FaceTarget, FacingPhase, FacingStatus
from jetank.domain.facing import FacingOutcome
from jetank.drivers.system_clock import SystemClock
from jetank.errors import JetankError

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)

#: Longest wait for the first usable perception result (the engine loads before this).
READY_TIMEOUT_S: Final = 10.0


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
    if settings.motors.backend == "fake":
        logger.warning("face uses FAKE motors: the robot will not turn")
    # Entered in this order so that on exit the motors stop first, then the arm parks, then
    # perception, the model and the camera stop.
    with contextlib.ExitStack() as stack:
        frames = open_frames(settings, clock, stack)
        analyzer = open_analyzer(settings, stack)
        loop = new_perception_loop(settings, frames, analyzer, clock)
        start_perception(settings, loop, stack)
        if pose is not None:
            print(f"moving the arm to the '{pose_name}' pose")
            hold_pose(settings, pose, stack)
        motors = stack.enter_context(contextlib.closing(build_motor_driver(settings.motors)))
        drive = stack.enter_context(DriveController(motors, clock, settings.drive))
        stack.enter_context(raise_on_termination_signals())
        wait_until_ready(loop, clock, time.sleep, READY_TIMEOUT_S)
        outcome: FacingOutcome | None = None
        try:
            while True:
                facing = FaceTarget(drive, loop, clock, settings.facing, target)
                outcome = run_facing(facing, drive, time.sleep, settings.teleop.tick_period_s)
                if not repeat or not _again():
                    break
        except KeyboardInterrupt as exc:
            drive.stop()
            logger.info("face stopped: %s", exc or "Ctrl-C")
            return 2
    return 0 if outcome is FacingOutcome.CENTRED else 2


def wait_until_ready(
    feed: PerceptionFeed, clock: Clock, sleep: Callable[[float], None], timeout_s: float
) -> None:
    """Wait until perception delivers a usable result.

    Raises:
        JetankError: Nothing usable within ``timeout_s`` (the fault, if any, is named).
    """
    end_s = clock.monotonic() + timeout_s
    while True:
        snapshot = feed.snapshot()
        if snapshot.usable:
            return
        if clock.monotonic() >= end_s:
            reason = "no fresh result" if snapshot.fault is None else snapshot.fault.value
            raise JetankError(f"perception not ready after {timeout_s:g} s: {reason}")
        sleep(0.05)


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
    previous = facing.status
    try:
        while True:
            drive.tick()
            status = facing.step()
            if status.phase is not previous.phase:
                show(describe(status))
            previous = status
            if status.outcome is not None:
                return status.outcome
            sleep(period_s)
    finally:
        facing.cancel()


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
