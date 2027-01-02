"""
Configuration of "approach the toy": driving up to a toy until it sits in the grasp zone (M3).

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION


class ApproachConfig(BaseModel):
    """How the robot drives up to a toy, with the arm in the search pose.

    Positions are normalised to the frame (0 = left/top edge, 1 = right/bottom edge). The
    distance cue is the **top edge** of the toy's box: close up the bottom edge leaves the
    image (from ~15 cm, 2026-12-06), while the top edge keeps moving down steadily.

    Measured 2026-12-06 (`jetank measure`, search pose, carpet): top edge 0.51 at 30 cm, 0.55
    at 25, 0.59 at 20, 0.67 at 15, 0.73 at 10; box centre x 0.42-0.47. The top edge fits
    ``0.35 + 4.8 / distance_cm`` from 15 to 30 cm: ~0.028 per cm at 13 cm, but only ~0.0005
    per cm at 1 m. Grasp checks by hand (2026-12-06): 15 cm (0.67) is the right distance;
    0.6875 and 0.705 brought the robot too close. Whether a grasp holds depends more on how the
    toy lies than on the last centimetre.
    Where the jaws close, measured 2026-12-27 with a small toy put between them in the grasp pose:
    box centre x 0.49 and 0.51, y 0.88-0.90 in the search view. Aimed at 0.43 before, they
    closed on the legs to the right of the body in six lifts out of six.

    Attributes:
        target_x: Where the toy's thickest part (its body; without an outline the middle of
            its box) is steered to, and must be at the end: where the jaws close.
        x_tolerance: The toy is aligned within ``target_x +- x_tolerance``; beside it the robot
            backs off and steers in again. Missed 0.06 to the left, lifted within 0.01
            (2026-12-26, three grasps).
        stop_top: Top edge of the box with the toy in the grasp position (15 cm).
        top_tolerance: The toy is in the grasp zone within ``stop_top +- top_tolerance``
            (~0.02 per cm near the grasp position: +-0.025 is ~+-1.2 cm). The robot stops
            as soon as the top edge reaches ``stop_top - top_tolerance``; it coasts and the
            camera lags a little.
        coast: How far the toy still moves in the image after the decision to stop, because the
            frame is old by then and the robot rolls on. It stops that much earlier, forwards
            and backwards; short of the zone it drives on again.
        reach_aim: How far down the image the toy's thickest part (its body) must be for the
            jaws to reach it. It was at 0.86-0.93 in 12 of 13 lifts; with the giraffe lying across,
            stopped at ``stop_top``, at 0.76, and the jaws closed in front of it (2026-12-26).
            Not used without an outline.
        reach_extra: How far past ``stop_top`` the top edge may go for that (0.1 is ~4 cm);
            0 stops every toy at ``stop_top``.
        cruise_speed: Forward command far from the toy, before the drive limit scales it.
            The robot is slow (2026-12-06, carpet: ~1.5 cm/s at track power 0.4, near the
            carpet's dead zone of ~0.2), so overshooting is no concern.
        slow_speed: Forward command for the last part; must still move the robot on carpet.
            The robot coasts 1-2 cm after the stop decision at 0.8 (2026-12-06, carpet,
            ``drive.max_speed`` 1.0), so it is lower.
        slow_from: Top-edge distance from ``stop_top`` at which slowing down starts; the
            speed falls linearly from cruise to slow over it.
        steer_gain: Turn command per unit of horizontal offset (positive offset = toy left).
            With ``drive.max_speed`` 0.5, ~51 deg/s per unit of track power (measured on hard
            floor) and a 117 deg field of view, 5 turns at ~1.1 deg/s per degree of offset:
            an 8 deg offset (0.07 of the width) is corrected at ~9 deg/s.
        max_steer: Largest turn command while driving.
        back_speed: Reverse command when the robot stopped too close.
        back_off_s: Longest reverse per back-off; the robot only reverses over the 1-2 cm it
            has just driven (the camera cannot see behind it).
        reaim_back: Beside the toy the robot backs off until the top edge is this far short of
            the grasp position (0.06 is ~3 cm), to have room to steer; at most ``back_off_s``.
        max_back_offs: Back-offs per approach, for both reasons; after these, too close ends
            as overshot and beside it as off centre. 0 never reverses.
        blind_s: Stop the tracks when no fresh sighting of the toy is this old (keep driving
            through a missed frame or two, never blind for long).
        lost_timeout_s: Give up if no confirmed toy is seen this long.
        settle_s: After stopping, frames captured earlier than this are ignored.
        time_limit_s: Give up after this long in total (bounds the distance driven).
        stall_s / stall_move / stall_windows: While driving, the top edge's readings are
            fitted with a straight line over windows of ``stall_s``; a window in which the
            line moves down less than ``stall_move`` made no progress, and ``stall_windows``
            of them in a row stop the robot as stalled (told to drive, but it does not). The
            fit and the second window keep the detection's jitter (~0.01 per frame) from
            stopping a slow robot (2026-12-06: a false stall on carpet at ~1.8 cm/s, 60 cm).
            Far away the top edge moves slowly (see above): ~0.005 in 3 s at 1.5 m and
            5 cm/s. 0 for ``stall_move`` turns the check off.
    """

    model_config = SECTION

    target_x: float = Field(default=0.50, ge=0.1, le=0.9)
    x_tolerance: float = Field(default=0.04, gt=0.0, le=0.3)
    stop_top: float = Field(default=0.67, ge=0.2, le=0.95)
    top_tolerance: float = Field(default=0.025, gt=0.0, le=0.2)
    coast: float = Field(default=0.0, ge=0.0, le=0.2)
    reach_aim: float = Field(default=0.88, ge=0.5, le=1.0)
    reach_extra: float = Field(default=0.1, ge=0.0, le=0.2)
    cruise_speed: float = Field(default=1.0, gt=0.0, le=1.0)
    slow_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    slow_from: float = Field(default=0.15, ge=0.0, le=0.8)
    steer_gain: float = Field(default=5.0, ge=0.0, le=10.0)
    max_steer: float = Field(default=0.4, ge=0.0, le=1.0)
    back_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    back_off_s: float = Field(default=1.0, gt=0.0, le=3.0)
    reaim_back: float = Field(default=0.06, ge=0.0, le=0.2)
    max_back_offs: int = Field(default=2, ge=0, le=5)
    blind_s: float = Field(default=0.3, gt=0.0, le=2.0)
    lost_timeout_s: float = Field(default=1.5, gt=0.0, le=30.0)
    settle_s: float = Field(default=0.3, ge=0.0, le=2.0)
    time_limit_s: float = Field(default=60.0, gt=0.0, le=300.0)
    stall_s: float = Field(default=3.0, gt=0.0, le=30.0)
    stall_move: float = Field(default=0.005, ge=0.0, le=0.3)
    stall_windows: int = Field(default=2, ge=1, le=10)

    @model_validator(mode="after")
    def _consistent(self) -> ApproachConfig:
        if self.slow_speed > self.cruise_speed:
            raise ValueError("slow_speed must not exceed cruise_speed")
        if self.blind_s > self.lost_timeout_s:
            raise ValueError("blind_s must not exceed lost_timeout_s")
        return self
