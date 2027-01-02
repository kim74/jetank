"""
Configuration of the serial servo bus and the gripper on it.

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION, Backend
from jetank.domain.servo import (
    MAX_POSITION,
    ArmPose,
    GripperCalibration,
    JointCalibration,
    JointName,
)


class ServosConfig(BaseModel):
    """Feetech SCS serial bus (UART on header pins 8/10).

    Attributes:
        port: Serial device; the user must be in the ``dialout`` group.
        baud_rate: Bus speed; the JETANK servos ship at 1 Mbaud.
        response_timeout_s: How long to wait for one status reply.
        retries: Extra attempts after a missing or corrupt reply.
        min_voltage_v: The servos themselves warn below 4.5 V but go on working; only below this
            is it a fault. Holding a cow pulled the supply from 5.3 to 4.4 V (2027-01-02).
    """

    model_config = SECTION

    backend: Backend = "fake"
    port: str = "/dev/ttyTHS1"
    baud_rate: int = Field(default=1_000_000, gt=0)
    response_timeout_s: float = Field(default=0.02, gt=0.0, le=1.0)
    retries: int = Field(default=2, ge=0, le=5)
    min_voltage_v: float = Field(default=4.0, ge=3.5, le=8.0)


class GripperConfig(BaseModel):
    """Gripper servo and its software limits.

    Defaults were measured on 2026-10-31 by moving the unpowered gripper by hand
    (jaws touching ~730, fully open ~965; opening raises the number) and keeping ~10 counts
    away from both mechanical ends.

    Attributes:
        servo_id: Bus ID of the gripper servo.
        open_position / closed_position: Raw positions of the open and closed limits.
        move_time_s: Time for a full open-to-closed stroke; shorter moves are scaled down.
        max_torque: Torque cap as a fraction of the servo's maximum, applied before torque
            is switched on. Bounds the squeeze on a held object and the stall current.
        hold_torque: Torque cap once something is held. Keeping hold takes less than closing, and
            the full cap together with a raised arm pulls the supply voltage down.
        grip_overshoot: Counts past ``closed_position`` that closing aims at, to take up the
            play in the jaw mechanics; see :class:`~jetank.domain.servo.GripperCalibration`.
        holding_margin: Counts short of the grip position, towards open, at which a closed
            gripper counts as holding something. Closing empty stops ~45 counts short
            (jaws press from ~655, the grip position is 610), so this must stay above that.
    """

    model_config = SECTION

    servo_id: int = Field(default=4, ge=0, le=253)
    open_position: int = Field(default=955, ge=0, le=MAX_POSITION)
    closed_position: int = Field(default=740, ge=0, le=MAX_POSITION)
    move_time_s: float = Field(default=0.8, ge=0.2, le=5.0)
    max_torque: float = Field(default=0.5, ge=0.1, le=1.0)
    hold_torque: float = Field(default=0.35, ge=0.05, le=1.0)
    # Under power the jaws touch at ~670 and press only from ~655 (play); 610 squeezes at the cap.
    grip_overshoot: int = Field(default=130, ge=0, le=200)
    holding_margin: int = Field(default=80, ge=1, le=400)

    @model_validator(mode="after")
    def _valid_calibration(self) -> GripperConfig:
        self.calibration  # noqa: B018 - raises if the limits are unusable
        if self.hold_torque > self.max_torque:
            raise ValueError("gripper.hold_torque must not exceed gripper.max_torque")
        return self

    @property
    def calibration(self) -> GripperCalibration:
        return GripperCalibration(
            servo_id=self.servo_id,
            open_position=self.open_position,
            closed_position=self.closed_position,
            grip_overshoot=self.grip_overshoot,
        )


def _default_joints() -> dict[JointName, JointCalibration]:
    # Measured 2026-10-31 by moving each limp joint by hand; limits are 20 counts inside the
    # comfortable ends and never beyond the servos' stored angle limits (20..1003).
    return {
        # horn re-fitted: left 90 deg 144, right 90 deg 960 (monotonic); straight
        # ahead 551, measured along a line on the floor 2026-12-28 (575 pointed ~5 deg right)
        JointName.BASE: JointCalibration(
            servo_id=1, min_position=164, max_position=940, home_position=551
        ),
        # raised ~203 (lower number = up), lowered ~968, rest ~870
        JointName.SHOULDER: JointCalibration(
            servo_id=2, min_position=223, max_position=948, home_position=870
        ),
        # folded ~70, in line with the upper arm ~479, straight up ~862, extended ~1005
        # (higher number = up/back); the reading is blind just beyond both ends
        JointName.ELBOW: JointCalibration(
            servo_id=3, min_position=90, max_position=985, home_position=479
        ),
        # up ~224 (lower number = up), down ~803, level ~535
        JointName.CAMERA_TILT: JointCalibration(
            servo_id=5, min_position=244, max_position=783, home_position=535
        ),
    }


class ArmConfig(BaseModel):
    """Calibration of the arm joints. Joints not listed here can never be commanded.

    Attributes:
        joints: Calibration per joint.
        speed_cps: Joint speed in servo counts per second (~0.2 degrees per count).
        jog_step: Counts a joint moves per jog message while a teleop key is held. The page
            sends one every 100 ms, so 15 jogs at about 150 counts (~29 degrees) per second.
        poses: Named arm poses (e.g. ``search``, ``grasp``), taught with the teleop page and
            summarised by ``jetank poses``. Every position must lie within its joint's limits.
    """

    model_config = SECTION

    joints: dict[JointName, JointCalibration] = Field(default_factory=_default_joints)
    speed_cps: float = Field(default=150.0, gt=0.0, le=1000.0)
    jog_step: int = Field(default=15, ge=1, le=50)
    poses: dict[str, ArmPose] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_servo_per_joint(self) -> ArmConfig:
        ids = [joint.servo_id for joint in self.joints.values()]
        if len(ids) != len(set(ids)):
            raise ValueError("two joints use the same servo ID")
        return self

    @model_validator(mode="after")
    def _poses_within_limits(self) -> ArmConfig:
        for name, pose in self.poses.items():
            for joint, position in pose.positions.items():
                cal = self.joints.get(joint)
                if cal is None:
                    raise ValueError(f"pose {name!r} moves {joint.value}, which is not calibrated")
                if cal.clamp(position) != position:
                    raise ValueError(
                        f"pose {name!r}: {joint.value} {position} is outside its limits "
                        f"{cal.min_position}..{cal.max_position}"
                    )
        return self
