"""
Configuration of "face the toy": turning in place until a toy is straight ahead (M2).

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION


class TurnCalibrationConfig(BaseModel):
    """How ``jetank face --calibrate`` measures the turn rate: spin until the toy comes round.

    Attributes:
        turn_speed: Turn command while measuring, before ``drive.max_speed`` scales it.
        spin_up_s: Crossings of the target position this soon after starting are ignored;
            the tracks may not be at full speed yet.
        min_away_s: After the first crossing, the toy must be out of view this long before a
            crossing counts as the full turn; jitter while the robot stalls does not.
        max_gap_s: Two sightings of the toy further apart than this are not interpolated.
        time_limit_s: Give up per direction after this long (bounds how far the cable winds).
            Must allow about two turns: the first pass can fall in the spin-up. Measured
            2026-12-06: 31 s per turn on hard floor at track power 0.3.
    """

    model_config = SECTION

    turn_speed: float = Field(default=0.6, gt=0.0, le=1.0)
    spin_up_s: float = Field(default=0.5, ge=0.0, le=5.0)
    min_away_s: float = Field(default=0.5, gt=0.0, le=10.0)
    max_gap_s: float = Field(default=0.3, gt=0.0, le=2.0)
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
        dead_band: The toy counts as centred within ``target_x +- dead_band``.
        turn_speed: Turn command during a pulse, before ``drive.max_speed`` scales it; high
            enough that the tracks actually start turning on carpet.
        pulse_s_per_offset: Pulse length per unit of horizontal offset, in seconds: a toy at
            the frame's edge (offset ~0.5) gives about half of this.
        min_pulse_s / max_pulse_s: Pulse length limits; the maximum bounds how far one pulse
            can overshoot.
        settle_s: After a pulse, frames captured earlier than this are ignored (the robot may
            still be moving, the image blurred).
        centred_frames: Consecutive fresh frames with the toy centred before it counts.
        lost_timeout_s: Give up if no confirmed toy is seen this long after settling.
        time_limit_s: Give up after this long in total.
        max_pulses: Give up after this many pulses (oscillation guard).
        calibration: Turn-rate measurement (``jetank face --calibrate``).
    """

    model_config = SECTION

    target_x: float = Field(default=0.5, ge=0.1, le=0.9)
    dead_band: float = Field(default=0.04, gt=0.0, le=0.2)
    turn_speed: float = Field(default=0.6, gt=0.0, le=1.0)
    pulse_s_per_offset: float = Field(default=1.0, gt=0.0, le=5.0)
    min_pulse_s: float = Field(default=0.05, gt=0.0, le=1.0)
    max_pulse_s: float = Field(default=0.3, gt=0.0, le=2.0)
    settle_s: float = Field(default=0.15, ge=0.0, le=2.0)
    centred_frames: int = Field(default=2, ge=1, le=30)
    lost_timeout_s: float = Field(default=1.5, gt=0.0, le=30.0)
    time_limit_s: float = Field(default=20.0, gt=0.0, le=300.0)
    max_pulses: int = Field(default=40, ge=1, le=1000)
    calibration: TurnCalibrationConfig = TurnCalibrationConfig()

    @model_validator(mode="after")
    def _pulse_limits_ordered(self) -> FacingConfig:
        if self.min_pulse_s > self.max_pulse_s:
            raise ValueError("min_pulse_s must not exceed max_pulse_s")
        return self
