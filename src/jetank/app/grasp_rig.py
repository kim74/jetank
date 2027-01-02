"""
Set-up for commands that drive up to a toy and grasp it: perception, the drive, and the arm
and gripper on the servo bus, with the newest camera frame as a JPEG for the records.

Layer: app
"""

from __future__ import annotations

import contextlib
import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from jetank.app.signals import raise_on_termination_signals
from jetank.app.standing_rig import (
    POSE_SETTLE_S,
    READY_TIMEOUT_S,
    TurningRig,
    new_perception_loop,
    open_analyzer,
    open_frames,
    start_perception,
    wait_until_ready,
)
from jetank.app.video_stream import encode_jpeg
from jetank.app.wiring import build_motor_driver, build_servo_bus
from jetank.control.arm import ArmController
from jetank.control.drive import DriveController
from jetank.control.gripper import GripperController

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.config.settings import JetankSettings
    from jetank.domain.servo import ArmPose, ServoState
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GraspingRig:
    """What a command that drives to a toy and grasps it works with; all close with the stack.

    Attributes:
        perception: Newest tracks from the camera model.
        drive: Moves the robot; the caller keeps ticking its watchdog.
        arm: Holds and moves the arm.
        gripper: Opens and closes the jaws, with the torque cap.
        jpeg: The newest camera frame as a JPEG, or ``None`` if there is none.
        servos: Reads all servos of the arm and the gripper.
    """

    perception: PerceptionFeed
    drive: DriveController
    arm: ArmController
    gripper: GripperController
    jpeg: Callable[[], bytes | None]
    servos: Callable[[], tuple[ServoState, ...]] = tuple

    @property
    def turning(self) -> TurningRig:
        """The perception and drive part, for facing and approaching."""
        return TurningRig(perception=self.perception, drive=self.drive)


def open_grasping_rig(
    settings: JetankSettings, search: ArmPose, clock: Clock, stack: contextlib.ExitStack
) -> GraspingRig:
    """Camera, model and perception thread, the arm in ``search``, the gripper, then the motors.

    Entered in this order so that when ``stack`` closes (also on Ctrl-C or SIGTERM/SIGHUP)
    the motors stop first, then the arm parks, then the jaws go limp, then perception, the
    model and the camera stop. Returns once perception delivers usable results.

    Raises:
        HardwareError: The camera, model, servo bus or motors cannot be opened.
        JetankError: Perception delivers nothing usable within :data:`READY_TIMEOUT_S`.
    """
    frames = open_frames(settings, clock, stack)
    analyzer = open_analyzer(settings, stack)
    loop = new_perception_loop(settings, frames, analyzer, clock)
    start_perception(settings, loop, stack)
    bus = build_servo_bus(settings.servos)
    stack.callback(bus.close)
    config = settings.gripper
    gripper = GripperController(
        bus, config.calibration, config.move_time_s, config.max_torque, config.hold_torque
    )
    stack.callback(gripper.close)
    arm = ArmController(bus, settings.arm.joints, settings.arm.speed_cps)
    stack.callback(arm.park, time.sleep)
    if settings.servos.backend == "fake":
        logger.warning("FAKE servo bus: the arm and gripper will not move")
    print("moving the arm to the 'search' pose")
    time.sleep(arm.move_pose(search) + POSE_SETTLE_S)
    if settings.motors.backend == "fake":
        logger.warning("FAKE motors: the robot will not move")
    motors = stack.enter_context(contextlib.closing(build_motor_driver(settings.motors)))
    drive = stack.enter_context(DriveController(motors, clock, settings.drive))
    stack.enter_context(raise_on_termination_signals())
    wait_until_ready(loop, clock, time.sleep, READY_TIMEOUT_S)
    quality = settings.scenes.jpeg_quality

    def jpeg() -> bytes | None:
        frame = frames.latest()
        return None if frame is None else encode_jpeg(frame, quality)

    ids = sorted({j.servo_id for j in settings.arm.joints.values()} | {config.calibration.servo_id})

    def servos() -> tuple[ServoState, ...]:
        return tuple(bus.read_state(servo_id) for servo_id in ids)

    return GraspingRig(
        perception=loop, drive=drive, arm=arm, gripper=gripper, jpeg=jpeg, servos=servos
    )
