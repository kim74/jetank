"""
Shared set-up for commands that work with the camera model on the robot: the target label,
the arm held in a named pose, and perception running on its own thread.

Layer: app
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Final

from jetank.app.perception_worker import PerceptionWorker
from jetank.app.wiring import build_camera, build_frame_analyzer, build_servo_bus
from jetank.control.arm import ArmController
from jetank.control.perception_loop import PerceptionLoop
from jetank.drivers.frame_grabber import FrameGrabber
from jetank.errors import ConfigurationError, JetankError
from jetank.perception.tracker import IouTracker

if TYPE_CHECKING:
    import contextlib

    from jetank.config.settings import JetankSettings
    from jetank.domain.servo import ArmPose
    from jetank.interfaces.analyzer import FrameAnalyzer
    from jetank.interfaces.clock import Clock

#: Extra wait after the arm's move to a pose before relying on the camera.
POSE_SETTLE_S: Final = 0.5
#: Extra time :meth:`PerceptionWorker.close` grants a step beyond the frame timeout.
_ANALYSIS_ALLOWANCE_S: Final = 0.5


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
    """The camera model, released when ``stack`` closes.

    Raises:
        HardwareError: The model cannot be loaded.
    """
    analyzer = build_frame_analyzer(settings.detector)
    stack.callback(analyzer.close)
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
