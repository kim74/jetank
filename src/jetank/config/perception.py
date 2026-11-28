"""
Configuration of the perception loop: camera frames turned into tracks and floor.

Layer: config
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from jetank.config.base import SECTION


class PerceptionConfig(BaseModel):
    """How fresh perception results must be to be acted on.

    Attributes:
        max_age_s: A result whose frame was captured longer ago than this is stale and offers
            no target. At 30 fps and ~25 ms per analysis a fresh result is under 0.1 s old.
    """

    model_config = SECTION

    max_age_s: float = Field(default=0.5, gt=0.0, le=5.0)
