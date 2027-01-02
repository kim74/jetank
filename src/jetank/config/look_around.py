"""
Configuration of looking around for a toy when none is in view.

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from jetank.config.base import SECTION


class LookAroundConfig(BaseModel):
    """Turning on the spot in steps, with a look after each (``facing`` tells how it turns).

    The angles are as accurate as ``facing.turn_rate_dps``: on a smoother floor the robot turns
    farther, by the same share each way.

    Attributes:
        max_deg: How far to turn to each side; 0 = only look ahead, 180 = all the way round, in
            one direction. Keep it small while the robot hangs on a cable.
        step_deg: Between two looks. The detector may miss a toy in one view that it sees well
            10-20 degrees further round (2027-01-02).
        look_s: How long to look each time; a toy must be seen in several frames to count.
        settle_s: Standing still before a frame counts.
    """

    model_config = SECTION

    max_deg: float = Field(default=40.0, ge=0.0, le=180.0)
    step_deg: float = Field(default=20.0, ge=5.0, le=90.0)
    look_s: float = Field(default=1.0, gt=0.0, le=10.0)
    settle_s: float = Field(default=0.3, ge=0.0, le=5.0)
