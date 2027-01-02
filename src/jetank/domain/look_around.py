"""
Where to look for a toy.

Layer: domain
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jetank.config.look_around import LookAroundConfig


def look_headings(config: LookAroundConfig) -> tuple[float, ...]:
    """The headings to look in, one after the other, from the one at the start; left positive.

    Straight ahead first, then step by step to the right, then to the left. All the way round it
    is one direction only, so that nothing is looked at twice.
    """
    count = math.floor(config.max_deg / config.step_deg + 1e-9)
    if config.max_deg == 180.0:
        return tuple(-config.step_deg * i for i in range(math.ceil(360.0 / config.step_deg)))
    right = tuple(-config.step_deg * i for i in range(1, count + 1))
    return (0.0, *right, *(-heading for heading in right))
