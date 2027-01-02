"""
Repositioning configuration: how the robot sees the way a toy lies, and drives round it.

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION


class FloorViewConfig(BaseModel):
    """Where the camera is and how it looks at the floor in the ``search`` pose.

    Fitted on 2027-01-02 to a toy photographed at 10, 15, 20 and 30 cm with the camera tilt at
    684 (within 0.5 cm); square tile joints came out straight, with corners of 94 and 88 deg.
    Another search pose needs other values.

    Attributes:
        height_cm: Camera above the floor.
        pitch_deg: How far the camera looks down.
        fov_deg: Horizontal field of view; the lens spreads angles evenly over the image.
        body_height_cm: Middle of a lying toy's body above the floor.
        ahead_of_front_cm: Camera in front of the robot's front edge (the arm holds it out).
        aspect: Width of the frame divided by its height.
    """

    model_config = SECTION

    height_cm: float = Field(default=9.2, gt=0.0, le=50.0)
    body_height_cm: float = Field(default=1.5, ge=0.0, le=10.0)
    pitch_deg: float = Field(default=32.0, ge=0.0, lt=90.0)
    fov_deg: float = Field(default=121.5, ge=30.0, le=170.0)
    ahead_of_front_cm: float = Field(default=5.5, ge=-20.0, le=30.0)
    aspect: float = Field(default=4 / 3, gt=0.5, lt=3.0)

    @model_validator(mode="after")
    def _camera_above_the_toys(self) -> FloorViewConfig:
        if self.body_height_cm >= self.height_cm:
            raise ValueError("body_height_cm must be less than height_cm")
        return self


class RepositionConfig(BaseModel):
    """Before grasping: look how the toy lies, and if it lies across, drive round to its end.

    The gripper cannot turn, and the jaws do not fit round a thick body lying across
    (2027-01-02, cow). DRIVES ROUND THE TOY WITHOUT SEEING IT, and without an obstacle check:
    needs free floor all round.

    Attributes:
        enabled: Whether ``jetank grasp`` does this at all.
        view: The camera geometry in the search pose.
        look_aim: How far down the image the toy's body is when the robot stops to look (0.45
            is ~20 cm). Farther away the camera looks too flat to tell the direction.
        near_dead_band / near_correction: Replace ``facing.dead_band`` and ``facing.correction``
            close to the toy. The camera is well ahead of the point the robot turns around, so
            there a turn moves the toy about twice as far in the image (the shortest pulse by
            ~0.12), and the robot would swing from side to side (simulation, 2027-01-02). The
            approach steers out the rest.
        look_frames: Frames the direction is averaged over.
        look_timeout_s: Give up looking after this long.
        max_off_deg: The toy may be turned this far from end-on and still be grasped.
        min_elongation: Below this length/width the body counts as round: no direction.
        min_agreement: How well the frames must agree on the direction (1 = all the same).
        max_detours: Detours per toy; still across after these, it is left alone.
        standoff_cm: Where the detour ends: this far from the toy to the robot's middle.
        clearance_cm: The robot's middle keeps at least this far from the toy's middle.
        turn_centre_cm: The middle it turns around, behind its front edge (measured
            on tile with a tape on the floor, 2027-01-02; the same turning left and right).
        drive_command: Forward command during the detour, before the drive limit scales it.
        drive_speed_cps: Speed at that command, cm/s (measured on tile, 2027-01-02, with
            ``drive.max_speed`` 1.0; the robot also veers ~1 degree to the left per 10 cm).
        max_drive_cm: Longest straight drive of a detour.
        probe_turn_deg: First part of the turn away from the toy, small enough to keep it in view:
            how far the robot really turned gives the turn rate on this floor.
        min_turn_share: Less than this share of the probe turn made: give up, the robot is stuck.
        pause_s: Standing still between turning and driving.
        first_turn_share: Share of the turn back to the toy made before looking for it: the
            turn rate differs between floors, and the toy comes into view early.
        search_step_deg: Then the robot turns on in steps of this size...
        search_extra_deg: ...up to this far past the planned turn, until it sees the toy.
        time_limit_s: Give up on one detour after this long.
    """

    model_config = SECTION

    enabled: bool = False
    view: FloorViewConfig = FloorViewConfig()
    look_aim: float = Field(default=0.45, ge=0.3, le=0.7)
    near_dead_band: float = Field(default=0.12, gt=0.0, le=0.2)
    near_correction: float = Field(default=0.35, gt=0.0, le=1.0)
    look_frames: int = Field(default=7, ge=1, le=60)
    look_timeout_s: float = Field(default=2.0, gt=0.0, le=10.0)
    max_off_deg: float = Field(default=50.0, ge=10.0, le=90.0)
    min_elongation: float = Field(default=1.3, ge=1.0, le=5.0)
    min_agreement: float = Field(default=0.8, ge=0.0, le=1.0)
    max_detours: int = Field(default=2, ge=0, le=5)
    standoff_cm: float = Field(default=30.0, gt=0.0, le=80.0)
    clearance_cm: float = Field(default=18.0, ge=0.0, le=60.0)
    turn_centre_cm: float = Field(default=3.5, ge=0.0, le=30.0)
    drive_command: float = Field(default=1.0, gt=0.0, le=1.0)
    drive_speed_cps: float = Field(default=8.4, gt=0.0, le=100.0)
    max_drive_cm: float = Field(default=60.0, gt=0.0, le=150.0)
    probe_turn_deg: float = Field(default=20.0, ge=5.0, le=45.0)
    min_turn_share: float = Field(default=0.4, gt=0.0, lt=1.0)
    pause_s: float = Field(default=0.3, ge=0.0, le=3.0)
    first_turn_share: float = Field(default=0.7, gt=0.0, le=1.0)
    search_step_deg: float = Field(default=20.0, gt=0.0, le=60.0)
    search_extra_deg: float = Field(default=90.0, ge=0.0, le=270.0)
    time_limit_s: float = Field(default=40.0, gt=0.0, le=180.0)

    @model_validator(mode="after")
    def _standoff_outside_clearance(self) -> RepositionConfig:
        if self.standoff_cm < self.clearance_cm:
            raise ValueError("standoff_cm must not be less than clearance_cm")
        return self
