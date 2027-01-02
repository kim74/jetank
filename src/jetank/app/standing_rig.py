"""
Shared set-up for commands that work with the camera model on the robot: the target label,
the arm held in a named pose, perception running on its own thread and, for commands that
turn, the drive controller.

Layer: app
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from jetank.app.perception_worker import PerceptionWorker
from jetank.app.signals import raise_on_termination_signals
from jetank.app.wiring import (
    build_camera,
    build_frame_analyzer,
    build_motor_driver,
    build_servo_bus,
)
from jetank.control.arm import ArmController
from jetank.control.drive import DriveController
from jetank.control.perception_loop import PerceptionLoop
from jetank.drivers.frame_grabber import FrameGrabber
from jetank.errors import ConfigurationError, JetankError
from jetank.perception.tracker import IouTracker

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.config.settings import JetankSettings
    from jetank.domain.servo import ArmPose
    from jetank.interfaces.analyzer import FrameAnalyzer
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)

#: Extra wait after the arm's move to a pose before relying on the camera.
POSE_SETTLE_S: Final = 0.5
#: Extra time :meth:`PerceptionWorker.close` grants a step beyond the frame timeout.
_ANALYSIS_ALLOWANCE_S: Final = 0.5
#: Longest wait for the first usable perception result (the engine loads before this).
READY_TIMEOUT_S: Final = 10.0


def target_label(settings: JetankSettings, label: str | None = None) -> str:
    """``label`` if given, else the toy model's first class that is not the floor.

    Only a model with a floor class (the toy model) has an obvious target; for any other
    (e.g. COCO, whose first class is ``person``) the label must be given.

    Raises:
        ConfigurationError: No label given and the detector has no floor class.
    """
    if label:
        return label
    floor = settings.detector.floor_label
    names = [n for n in settings.detector.class_names if n != floor]
    if floor is None or not names:
        raise ConfigurationError("not the toy model (no floor class): give --label")
    return names[0]


def arm_pose(settings: JetankSettings, name: str) -> ArmPose:
    """The taught arm pose called ``name``.

    Raises:
        ConfigurationError: There is no such pose in ``arm.poses``.
    """
    pose = settings.arm.poses.get(name)
    if pose is None:
        known = ", ".join(sorted(settings.arm.poses)) or "none"
        raise ConfigurationError(f"no arm pose '{name}' in the config (known: {known})")
    return pose


def hold_pose(settings: JetankSettings, pose: ArmPose, stack: contextlib.ExitStack) -> None:
    """Move the arm to ``pose``, wait for it, and keep holding it until ``stack`` closes.

    On close the arm moves home and goes limp, then the servo bus is closed.

    Raises:
        HardwareError: The servo bus cannot be opened or a servo does not answer.
    """
    bus = build_servo_bus(settings.servos)
    stack.callback(bus.close)
    arm = ArmController(bus, settings.arm.joints, settings.arm.speed_cps)
    stack.callback(arm.park, time.sleep)
    time.sleep(arm.move_pose(pose) + POSE_SETTLE_S)


def open_frames(
    settings: JetankSettings, clock: Clock, stack: contextlib.ExitStack
) -> FrameGrabber:
    """The camera with its capture thread; on close the thread stops, then the camera.

    Raises:
        HardwareError: The camera cannot be opened.
        JetankError: The camera delivers no frame.
    """
    camera = build_camera(settings.camera, clock)
    stack.callback(camera.close)
    frames = FrameGrabber(camera, min_period_s=1.0 / settings.camera.fps)
    stack.callback(frames.close)
    frames.start()
    if frames.next_frame(None, settings.camera.stall_timeout_s) is None:
        raise JetankError("the camera delivers no frames")
    return frames


def open_analyzer(settings: JetankSettings, stack: contextlib.ExitStack) -> FrameAnalyzer:
    """The camera model, released when ``stack`` closes; with ``deliver.enabled`` also the marker.

    Raises:
        HardwareError: The model cannot be loaded.
    """
    analyzer = build_frame_analyzer(settings.detector)
    stack.callback(analyzer.close)
    if settings.deliver.enabled:
        from jetank.perception.markers import ArucoFinder, MarkerAnalyzer

        return MarkerAnalyzer(analyzer, ArucoFinder(settings.deliver.marker_id))
    return analyzer


def new_perception_loop(
    settings: JetankSettings, frames: FrameGrabber, analyzer: FrameAnalyzer, clock: Clock
) -> PerceptionLoop:
    """A perception loop with a fresh tracker, so no track carries over from before."""
    return PerceptionLoop(
        frames,
        analyzer,
        IouTracker(settings.tracker),
        clock,
        settings.perception,
        frame_timeout_s=settings.camera.stall_timeout_s,
    )


def start_perception(
    settings: JetankSettings, loop: PerceptionLoop, stack: contextlib.ExitStack
) -> PerceptionWorker:
    """Run ``loop`` on its own thread at ``perception.max_fps`` until ``stack`` closes."""
    worker = PerceptionWorker(
        loop,
        settings.perception.max_fps,
        join_timeout_s=settings.camera.stall_timeout_s + _ANALYSIS_ALLOWANCE_S,
    )
    stack.callback(worker.close)
    return worker.start()


@dataclass(frozen=True)
class TurningRig:
    """What a command that turns the robot works with; both close with the exit stack.

    Attributes:
        perception: Newest tracks from the camera model.
        drive: Turns the robot; the caller keeps ticking its watchdog.
    """

    perception: PerceptionFeed
    drive: DriveController


def open_turning_rig(
    settings: JetankSettings,
    pose_name: str | None,
    pose: ArmPose | None,
    clock: Clock,
    stack: contextlib.ExitStack,
) -> TurningRig:
    """Camera, model and perception thread, the arm in ``pose``, then the motors.

    Entered in this order so that when ``stack`` closes (also on Ctrl-C or SIGTERM/SIGHUP)
    the motors stop first, then the arm parks, then perception, the model and the camera
    stop. Returns once perception delivers usable results.

    Raises:
        HardwareError: The camera, model, servo bus or motors cannot be opened.
        JetankError: Perception delivers nothing usable within :data:`READY_TIMEOUT_S`.
    """
    frames = open_frames(settings, clock, stack)
    analyzer = open_analyzer(settings, stack)
    loop = new_perception_loop(settings, frames, analyzer, clock)
    start_perception(settings, loop, stack)
    if pose is not None:
        print(f"moving the arm to the '{pose_name}' pose")
        hold_pose(settings, pose, stack)
    if settings.motors.backend == "fake":
        logger.warning("FAKE motors: the robot will not turn")
    motors = stack.enter_context(contextlib.closing(build_motor_driver(settings.motors)))
    drive = stack.enter_context(DriveController(motors, clock, settings.drive))
    stack.enter_context(raise_on_termination_signals())
    wait_until_ready(loop, clock, time.sleep, READY_TIMEOUT_S)
    return TurningRig(perception=loop, drive=drive)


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
