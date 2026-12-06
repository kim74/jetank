"""
Configuration of the perception loop: camera frames turned into tracks and floor.

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from jetank.config.base import SECTION


class PerceptionConfig(BaseModel):
    """Whether and how fast the camera model runs, and how fresh its results must be.

    Attributes:
        enabled: Run the camera model in teleop. Off saves the GPU, ~1 GB of memory and the
            seconds it takes to load the engine.
        max_age_s: A result whose frame was captured longer ago than this is stale and offers
            no target. At 30 fps and ~25 ms per analysis a fresh result is under 0.1 s old.
        max_fps: Upper limit on frames analysed per second, to leave CPU for the rest.
        page_period_s: Seconds between two perception messages to the teleop page.
    """

    model_config = SECTION

    enabled: bool = True
    max_age_s: float = Field(default=0.5, gt=0.0, le=5.0)
    max_fps: float = Field(default=15.0, gt=0.0, le=60.0)
    page_period_s: float = Field(default=0.1, ge=0.02, le=5.0)
