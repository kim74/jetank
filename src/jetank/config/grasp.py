"""
Configuration of "grasp and check": picking up the toy in front of the robot (M4).

Layer: config
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from jetank.config.base import SECTION


class GraspConfig(BaseModel):
    """How the robot grasps a toy that the approach brought into the grasp zone.

    The arm moves through taught poses (``arm.poses``): jaws open, ``pre_grasp``, ``grasp``,
    close, ``carry``. Then the camera checks the spot where the toy lay: a toy still there was
    missed; gone means lifted. The jaws back that up (stopped short of closed = holding), but
    thin legs stop them where empty jaws stop (2026-11-21), so the camera decides.

    Positions are normalised to the frame (0 = left/top edge, 1 = right/bottom edge).

    Attributes:
        pre_grasp_pose / grasp_pose / carry_pose / search_pose: Names in ``arm.poses``.
        closed_pose: Name of the pose in which empty, fully closed jaws just clear the floor.
            The tips swing down while closing (by ~15 mm, 2026-12-28), so the arm rises from
            ``grasp_pose`` towards this one as far as the jaws really close. ``None``: the arm
            stays in ``grasp_pose``.
        closing_lead: Counts the rising arm aims further than the pose it needs: lifting its
            own weight, the shoulder stops 10-18 counts short of the target.
        open_s: Wait after opening the jaws (a full stroke takes ``gripper.move_time_s``).
        close_s: Wait after closing before reading where the jaws stopped.
        settle_s: Extra wait after every arm move.
        lift_hold_s: Wait in the carry pose before reading the jaws again (a toy that
            slips out lets them close further).
        check_x / check_top: Where the toy's box (centre x, top edge) appears in the carry
            pose's camera view if it is still on the floor at the grasp position. Measured
            with `jetank measure --pose carry` on 2026-12-06: x 0.43, top 0.66 at 15 cm
            (0.47 / 0.71 at 10 cm, still within the tolerance). ``check_x`` moved to 0.50
            with ``approach.target_x`` (2026-12-27).
        check_tolerance: A toy within this of ``check_x`` is still at the spot; wide, so that a
            toy pushed a little counts as missed. The middle of the giraffe's box was up to
            0.10 beside its body, the point the robot aims at. With empty jaws any part of the
            toy's box within it counts.
        check_rise: ...unless its top edge is higher than this above ``check_top``: lifted. In
            photos of 2026-12-26 it was at 0.61-0.68 on the floor and at 0.43-0.56 in the jaws.
        check_confidence: A toy at the spot counts only from this detection confidence. The
            shadow of a held toy falls on the spot and is sometimes taken for a toy: 0.20 and
            0.37 in saved photos, against 0.60-0.89 for a giraffe on the floor (2026-12-26).
        check_frames: Frames analysed after the lift to judge the spot; the majority decides.
        check_timeout_s: Give up judging with the camera after this long; the jaws decide.
        put_back: After a successful grasp put the toy back down where it was (testing M4
            without a drop-off).
        time_limit_s: Give up on one grasp after this long in total.
        max_tries: Grasps per run, the first included. Only a miss the camera confirmed (toy
            still on the floor) is tried again; 1 never retries.
        retry_back_speed: Reverse command before trying again, before the drive limit scales it.
        retry_back_s: How long to reverse, over ground just driven (the camera cannot see
            behind the robot, so keep it short).
        memory_directory: Every attempt is saved here, one folder per animal (photos: keep
            them out of git).
    """

    model_config = SECTION

    pre_grasp_pose: str = "pre_grasp"
    grasp_pose: str = "grasp"
    closed_pose: str | None = None
    closing_lead: int = Field(default=14, ge=0, le=40)
    carry_pose: str = "carry"
    search_pose: str = "search"
    open_s: float = Field(default=0.9, ge=0.0, le=5.0)
    close_s: float = Field(default=1.2, ge=0.1, le=5.0)
    settle_s: float = Field(default=0.3, ge=0.0, le=3.0)
    lift_hold_s: float = Field(default=0.5, ge=0.0, le=5.0)
    check_x: float = Field(default=0.50, ge=0.0, le=1.0)
    check_top: float = Field(default=0.66, ge=0.0, le=1.0)
    check_tolerance: float = Field(default=0.15, gt=0.0, le=0.5)
    check_rise: float = Field(default=0.07, gt=0.0, le=0.5)
    check_confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    check_frames: int = Field(default=5, ge=1, le=30)
    check_timeout_s: float = Field(default=2.0, gt=0.0, le=10.0)
    put_back: bool = True
    time_limit_s: float = Field(default=40.0, gt=0.0, le=300.0)
    max_tries: int = Field(default=3, ge=1, le=10)
    retry_back_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    retry_back_s: float = Field(default=1.0, gt=0.0, le=3.0)
    memory_directory: Path = Path("data/grasp_memory")
