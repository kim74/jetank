"""
Where to aim at an object, and the shape of its body, from its mask.

Layer: perception

The middle of a box is a poor place to grasp a lying giraffe: its legs stick out to one side
and pull the middle off the body (2026-12-26). Peeling the mask layer by layer removes legs,
neck and tail first; what is left after most of the layers is the core of the body.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

import numpy as np

from jetank.domain.detection import BodyShape, ImagePoint

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

#: Share of all layers peeled off before taking the middle: 1 would leave only the innermost
#: cells, which jump about from frame to frame.
CORE_DEPTH: Final = 0.7
#: Share of the layers peeled off to see which way the body points: enough to lose the legs, not
#: so much that only a round middle is left. Of 0.3 to 0.7 on 38 toys (2027-01-02), 0.3 to 0.5 were
#: best: typically 8 deg off.
BODY_DEPTH: Final = 0.4
#: Fewest cells a direction can be told from.
MIN_BODY_CELLS: Final = 12
#: A mask that fills this much of its bounding box is a box, not an outline (an ellipse: 0.79).
RECTANGLE_FILL: Final = 0.95


def peel(mask: NDArray[np.bool_]) -> list[NDArray[np.bool_]]:
    """``mask`` and what is left of it after peeling off its rim again and again.

    An object cut off by the border counts as going on beyond it.

    Returns:
        The non-empty layers, the whole mask first; an empty list for an empty mask.
    """
    if not mask.any():
        return []
    layers = [mask]
    while len(layers) <= max(mask.shape):  # a mask that fills the frame never peels away
        # Alternating the two neighbourhoods peels roughly round instead of square layers.
        peeled = _peel(layers[-1], diagonals=len(layers) % 2 == 0)
        if not peeled.any():
            break
        layers.append(peeled)
    return layers


def thickest_point(mask: NDArray[np.bool_]) -> ImagePoint | None:
    """The middle of the thickest part of ``mask``, normalised to the mask's size.

    Args:
        mask: ``(height, width)`` cells of the whole frame, ``True`` on the object.

    Returns:
        The point, or ``None`` for an empty mask.
    """
    return aim_of(peel(mask))


def aim_of(layers: Sequence[NDArray[np.bool_]]) -> ImagePoint | None:
    """:func:`thickest_point` of a mask already peeled."""
    if not layers:
        return None
    core = layers[math.floor(CORE_DEPTH * (len(layers) - 1))]
    height, width = core.shape
    rows, cols = np.nonzero(core)
    return ImagePoint(
        x=(float(cols.mean()) + 0.5) / width,
        y=(float(rows.mean()) + 0.5) / height,
    )


def body_of(layers: Sequence[NDArray[np.bool_]]) -> BodyShape | None:
    """The shape of the body, from the layers of an object's mask (:func:`peel`).

    Returns:
        The shape, or ``None`` if too little is left to tell.
    """
    if not layers:
        return None
    core = layers[round(BODY_DEPTH * (len(layers) - 1))]
    height, width = core.shape
    rows, cols = np.nonzero(core)
    if len(rows) < MIN_BODY_CELLS:
        return None
    x, y = (cols + 0.5) / width, (rows + 0.5) / height
    rim_rows, rim_cols = np.nonzero(layers[0])
    box_cells = (np.ptp(rim_rows) + 1) * (np.ptp(rim_cols) + 1)
    return BodyShape(
        center=ImagePoint(x=float(x.mean()), y=float(y.mean())),
        var_x=float(x.var()),
        var_y=float(y.var()),
        cov_xy=float(((x - x.mean()) * (y - y.mean())).mean()),
        rectangle=bool(len(rim_rows) >= RECTANGLE_FILL * box_cells),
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
