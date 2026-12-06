"""
Configuration of "face the toy": turning in place until a toy is straight ahead (M2).

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION


class TurnCalibrationConfig(BaseModel):
    """How ``jetank face --calibrate`` measures the turn rate: spin until the toy comes round.

    It turns with ``facing.turn_speed`` and ``facing.turn_forward``, so it measures the rate
    facing uses (``facing.turn_rate_dps``).

    Attributes:
        spin_up_s: Crossings of the target position this soon after starting are ignored;
            the tracks may not be at full speed yet.
        min_away_s: After the first crossing, the toy must be out of view this long before a
            crossing counts as the full turn; jitter while the robot stalls does not.
        max_gap_s: Two sightings of the toy further apart than this are not interpolated.
        stall_s: Stop as stalled if the toy stays in view and moves less than ``stall_move``
            for this long after the spin-up (the robot is told to turn but does not).
        stall_move: Image movement, as a fraction of the width, that counts as turning;
            above the detection's jitter (~0.01).
        time_limit_s: Give up per direction after this long (bounds how far the cable winds).
            Must allow about two turns: the first pass can fall in the spin-up. Measured
            2026-12-06: 31 s per turn on hard floor at track power 0.3.
    """

    model_config = SECTION

    spin_up_s: float = Field(default=0.5, ge=0.0, le=5.0)
    min_away_s: float = Field(default=0.5, gt=0.0, le=10.0)
    max_gap_s: float = Field(default=0.3, gt=0.0, le=2.0)
    stall_s: float = Field(default=2.0, gt=0.0, le=30.0)
    stall_move: float = Field(default=0.03, gt=0.0, le=0.5)
    time_limit_s: float = Field(default=90.0, gt=0.0, le=300.0)

    @model_validator(mode="after")
    def _room_for_a_turn(self) -> TurnCalibrationConfig:
        if self.spin_up_s + self.min_away_s >= self.time_limit_s:
            raise ValueError("time_limit_s must exceed spin_up_s + min_away_s")
        return self


class FacingConfig(BaseModel):
    """How the robot turns toward a toy: short pulses, then stop and look again.

    Horizontal positions are normalised to the frame (0 = left edge, 1 = right edge).

    Attributes:
        target_x: Where a toy that is straight ahead of the gripper appears. Measured
            2026-12-06: 0.41-0.49 with the arm in the search pose.
        dead_band: The toy counts as centred within ``target_x +- dead_band``. Must stay
            above half of what the shortest pulse turns (``min_pulse_s``), or the robot hops
            from side to side; the approach steers out what is left.
        turn_speed: Turn command during a pulse and in the calibration, before the drive
            limit scales it (``drive.max_turn_speed`` on the spot, else ``max_speed``).
        turn_forward: Forward command added to every turn (facing and calibration), ``0..1``:
            0 turns in place; equal to the turn command pivots on the inner track; more
            drives a gentle arc. On carpet the robot cannot turn in place (stalled at track
            power 0.3 and 0.5, 2026-12-06), and an arc scrubs the tracks less. Forward only:
            the camera cannot see behind the robot. An arc moves the robot, so clear the area.
        fov_deg: Horizontal field of view of the camera, in degrees. Measured 2026-12-06:
            ~117 (one second at 11.7 deg/s moved the toy 0.10 of the image width).
        turn_rate_dps: How fast the robot turns with ``turn_speed`` and ``turn_forward``, in
            degrees per second; ``jetank face --calibrate`` measures it. Measured 2026-12-06
            on the spot at track power 0.7: 25.3 on carpet, hard floor predicted ~32. With
            the slower floor's value, a faster floor only corrects a bit more per pulse.
        correction: Share of the offset one pulse aims to remove, ``0..1``; below 1 so that a
            floor turning faster than ``turn_rate_dps`` does not overshoot at once.
        min_pulse_s / max_pulse_s: Pulse length limits; the maximum bounds how far one pulse
            can overshoot. On carpet pulses of 0.2-0.26 s at track power 0.7 often did not
            move the robot at all (static friction, 2026-12-06); 0.3 s turns ~7.5 deg, so a
            toy just outside the dead band ends at most ~0.02 past the target.
        settle_s: After a pulse, frames captured earlier than this are ignored (the robot may
            still be moving, the image blurred).
        centred_frames: Consecutive fresh frames with the toy centred before it counts.
        lost_timeout_s: Give up if no confirmed toy is seen this long after settling.
        time_limit_s: Give up after this long in total.
        max_pulses: Give up after this many pulses (oscillation guard).
        stall_fraction: A pulse that moves the toy slower than this share of the expected
            rate (``turn_rate_dps``) made no progress. 0 turns the check off.
        stall_pulses: Stop as stalled after this many pulses in a row without progress.
        calibration: Turn-rate measurement (``jetank face --calibrate``).
    """

    model_config = SECTION

    target_x: float = Field(default=0.5, ge=0.1, le=0.9)
    dead_band: float = Field(default=0.05, gt=0.0, le=0.2)
    turn_speed: float = Field(default=1.0, gt=0.0, le=1.0)
    turn_forward: float = Field(default=0.0, ge=0.0, le=1.0)
    fov_deg: float = Field(default=117.0, ge=30.0, le=200.0)
    turn_rate_dps: float = Field(default=25.0, gt=0.0, le=360.0)
    correction: float = Field(default=0.7, gt=0.0, le=1.0)
    min_pulse_s: float = Field(default=0.3, gt=0.0, le=1.0)
    max_pulse_s: float = Field(default=1.5, gt=0.0, le=3.0)
    settle_s: float = Field(default=0.15, ge=0.0, le=2.0)
    centred_frames: int = Field(default=2, ge=1, le=30)
    lost_timeout_s: float = Field(default=1.5, gt=0.0, le=30.0)
    time_limit_s: float = Field(default=20.0, gt=0.0, le=300.0)
    max_pulses: int = Field(default=40, ge=1, le=1000)
    stall_fraction: float = Field(default=0.2, ge=0.0, lt=1.0)
    stall_pulses: int = Field(default=2, ge=1, le=20)
    calibration: TurnCalibrationConfig = TurnCalibrationConfig()

    @property
    def image_rate(self) -> float:
        """Expected movement of the toy while turning, in image widths per second."""
        return self.turn_rate_dps / self.fov_deg

    @property
    def pulse_s_per_offset(self) -> float:
        """Pulse length per unit of offset that removes ``correction`` of it, in seconds."""
        return self.correction / self.image_rate

    @property
    def stall_rate(self) -> float:
        """Image widths per second of turning below which a pulse made no progress."""
        return self.stall_fraction * self.image_rate

    @model_validator(mode="after")
    def _pulse_limits_ordered(self) -> FacingConfig:
        if self.min_pulse_s > self.max_pulse_s:
            raise ValueError("min_pulse_s must not exceed max_pulse_s")
        return self
