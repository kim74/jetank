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
        open_s: Wait after opening the jaws (a full stroke takes ``gripper.move_time_s``).
        close_s: Wait after closing before reading where the jaws stopped.
        settle_s: Extra wait after every arm move.
        lift_hold_s: Wait in the carry pose before reading the jaws again (a toy that
            slips out lets them close further).
        check_x / check_top: Where the toy's box (centre x, top edge) appears in the carry
            pose's camera view if it is still on the floor at the grasp position. To be
            measured (`jetank measure --pose carry`, toy at 15 cm); the defaults are those of
            the search pose, which is close to the carry pose.
        check_tolerance: A toy within this of ``check_x`` and of ``check_top`` is still at
            the spot; wide, so that a toy pushed a little counts as missed.
        check_frames: Frames analysed after the lift to judge the spot; the majority decides.
        check_timeout_s: Give up judging with the camera after this long; the jaws decide.
        put_back: After a successful grasp put the toy back down where it was (testing M4
            without a drop-off).
        time_limit_s: Give up after this long in total.
        memory_directory: Every attempt is saved here, one folder per animal (photos: keep
            them out of git).
    """

    model_config = SECTION

    pre_grasp_pose: str = "pre_grasp"
    grasp_pose: str = "grasp"
    carry_pose: str = "carry"
    search_pose: str = "search"
    open_s: float = Field(default=0.9, ge=0.0, le=5.0)
    close_s: float = Field(default=1.2, ge=0.1, le=5.0)
    settle_s: float = Field(default=0.3, ge=0.0, le=3.0)
    lift_hold_s: float = Field(default=0.5, ge=0.0, le=5.0)
    check_x: float = Field(default=0.43, ge=0.0, le=1.0)
    check_top: float = Field(default=0.67, ge=0.0, le=1.0)
    check_tolerance: float = Field(default=0.12, gt=0.0, le=0.5)
    check_frames: int = Field(default=5, ge=1, le=30)
    check_timeout_s: float = Field(default=2.0, gt=0.0, le=10.0)
    put_back: bool = True
    time_limit_s: float = Field(default=40.0, gt=0.0, le=300.0)
    memory_directory: Path = Path("data/grasp_memory")
