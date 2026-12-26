"""
Where to aim at an object: the middle of its thickest part, from its mask.

Layer: perception

The middle of a box is a poor place to grasp a lying giraffe: its legs stick out to one side
and pull the middle off the body (2026-12-26). Peeling the mask layer by layer removes legs,
neck and tail first; what is left after most of the layers is the core of the body.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np

from jetank.domain.detection import ImagePoint

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: Share of all layers peeled off before taking the middle: 1 would leave only the innermost
#: cells, which jump about from frame to frame.
CORE_DEPTH: Final = 0.7


def thickest_point(mask: NDArray[np.bool_]) -> ImagePoint | None:
    """The middle of the thickest part of ``mask``, normalised to the mask's size.

    An object cut off by the border counts as going on beyond it.

    Args:
        mask: ``(height, width)`` cells of the whole frame, ``True`` on the object.

    Returns:
        The point, or ``None`` for an empty mask.
    """
    if not mask.any():
        return None
    height, width = mask.shape
    layers = [mask]
    while len(layers) <= max(height, width):  # a mask that fills the frame never peels away
        # Alternating the two neighbourhoods peels roughly round instead of square layers.
        peeled = _peel(layers[-1], diagonals=len(layers) % 2 == 0)
        if not peeled.any():
            break
        layers.append(peeled)
    core = layers[math.floor(CORE_DEPTH * (len(layers) - 1))]
    rows, cols = np.nonzero(core)
    return ImagePoint(
        x=(float(cols.mean()) + 0.5) / width,
        y=(float(rows.mean()) + 0.5) / height,
    )


def _peel(mask: NDArray[np.bool_], diagonals: bool) -> NDArray[np.bool_]:
    """``mask`` without the cells that touch a cell outside it."""
    padded = np.pad(mask, 1, mode="edge")
    middle = slice(1, -1)
    before, after = slice(None, -2), slice(2, None)
    kept: NDArray[np.bool_] = (
        mask
        & padded[before, middle]
        & padded[after, middle]
        & padded[middle, before]
        & padded[middle, after]
    )
    if diagonals:
        kept = (
            kept
            & padded[before, before]
            & padded[before, after]
            & padded[after, before]
            & padded[after, after]
        )
    return kept
