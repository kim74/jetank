"""
Configuration of carrying a toy to the drop-off (M5).

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator

from jetank.config.base import SECTION


class DeliverConfig(BaseModel):
    """The drop-off is a flat mat with a printed marker standing upright behind it.

    While carrying, the arm is in the search pose: in the carry pose the gripper hides the middle
    of the view. Distances are from the robot's front edge, as in ``reposition.view``.

    Attributes:
        enabled: Look for the marker in every frame (``--deliver`` switches it on).
        marker_id: Which marker of the ArUco dictionary 4x4_50.
        marker_cm: Side of its black square as printed; the distance is worked out from it.
        stop_cm: The robot stops this far from the marker. The jaws put the toy down ~21 cm
            ahead, so ~20 cm in front of the marker. Much closer, its top leaves the view.
        speed / slow_speed: Forward commands far from it and over the last ``slow_from_cm``.
        steer_per_deg: Turn command per degree the marker is off to the side.
        max_steer: Largest turn command while driving.
        blind_s: The tracks stop when the last sighting is older than this.
        lost_timeout_s: The drive ends when it is older than this.
        time_limit_s: Longest drive.
        stall_s / stall_cm: Less progress than this in that time: the robot is stuck.
        max_tries: Searches and drives before the toy is put down where the robot is.
        back_speed / back_s: Reverse after putting the toy down, over ground just driven.
        max_temperature_c: A servo hotter than this ends the carrying.
    """

    model_config = SECTION

    enabled: bool = False
    marker_id: int = Field(default=0, ge=0, le=49)
    marker_cm: float = Field(default=12.0, ge=2.0, le=40.0)
    stop_cm: float = Field(default=43.0, ge=30.0, le=100.0)
    speed: float = Field(default=0.8, gt=0.0, le=1.0)
    slow_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    slow_from_cm: float = Field(default=15.0, gt=0.0, le=100.0)
    steer_per_deg: float = Field(default=0.04, ge=0.0, le=0.2)
    max_steer: float = Field(default=0.4, ge=0.0, le=1.0)
    blind_s: float = Field(default=0.3, gt=0.0, le=2.0)
    lost_timeout_s: float = Field(default=1.5, gt=0.0, le=30.0)
    time_limit_s: float = Field(default=60.0, gt=0.0, le=300.0)
    stall_s: float = Field(default=4.0, gt=0.0, le=30.0)
    stall_cm: float = Field(default=3.0, gt=0.0, le=20.0)
    max_tries: int = Field(default=3, ge=1, le=10)
    back_speed: float = Field(default=0.5, gt=0.0, le=1.0)
    back_s: float = Field(default=2.0, gt=0.0, le=5.0)
    max_temperature_c: int = Field(default=55, ge=30, le=70)

    @model_validator(mode="after")
    def _consistent(self) -> DeliverConfig:
        if self.slow_speed > self.speed:
            raise ValueError("slow_speed must not exceed speed")
        if self.blind_s > self.lost_timeout_s:
            raise ValueError("blind_s must not exceed lost_timeout_s")
        return self
