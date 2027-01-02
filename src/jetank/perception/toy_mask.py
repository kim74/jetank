"""
Cutting the floor and shadows out of an object's mask, by their tint.

Layer: perception

The model's masks are coarse: they fill the gaps between a lying giraffe's legs and take in
shadows, so their thickest part can lie between the legs (2026-12-26). A shadow makes the
floor darker but hardly changes its tint, while a toy usually has another tint than the floor.
So the tint of the floor just around the mask is compared with that of each cell inside it.

This only ever refines a mask. Without a clear difference in tint (a white toy on white tiles,
a grey infrared image) the mask is returned as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

#: The floor is sampled in a ring around the mask, between these distances in cells.
RING_FROM: Final = 1
RING_TO: Final = 6
#: Fewest floor cells to judge the floor's tint by.
MIN_FLOOR_CELLS: Final = 30
#: The floor's tint is fitted this often, each time to the best-fitting share of its cells.
FIT_ROUNDS: Final = 3
FIT_SHARE: Final = 0.85
#: Smallest tint difference (in log colour ratios) that tells toy from floor. The giraffe
#: gave 0.15-0.22, on tiles and carpet.
MIN_CONTRAST: Final = 0.08
#: The toy must differ more than this share of the floor's own cells do.
FLOOR_QUANTILE: Final = 0.8
#: Less of the mask than this left: the split is not to be trusted. A white cow's belly on pale
#: tiles was cut away as floor, 0.16-0.19 was left (2027-01-02); 0.25 loses good splits.
MIN_SHARE: Final = 0.2
#: Gaps up to twice this many cells are filled: the pale lines of a giraffe's coat.
FILL_CELLS: Final = 2
#: Added to colour values (0..255) so that dark cells do not give wild ratios.
DARK_OFFSET: Final = 4.0


def without_floor(mask: NDArray[np.bool_], image: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """The cells of ``mask`` that differ in tint from the floor around it.

    Args:
        mask: ``(height, width)`` cells over the whole frame, ``True`` on the object.
        image: The frame, ``(rows, columns, 3)``; the order of the colours does not matter.

    Returns:
        A part of ``mask``, or ``mask`` itself if toy and floor cannot be told apart.
    """
    height, width = mask.shape
    block_h, block_w = image.shape[0] // height, image.shape[1] // width
    if not mask.any() or block_h == 0 or block_w == 0:
        return mask
    rows, cols = np.nonzero(mask)
    margin = RING_TO + 1
    top, bottom = max(0, int(rows.min()) - margin), min(height, int(rows.max()) + margin + 1)
    left, right = max(0, int(cols.min()) - margin), min(width, int(cols.max()) + margin + 1)
    window = (slice(top, bottom), slice(left, right))
    pixels = image[top * block_h : bottom * block_h, left * block_w : right * block_w]
    inside = mask[window]
    ring = _grow(inside, RING_TO) & ~_grow(inside, RING_FROM)
    if int(ring.sum()) < MIN_FLOOR_CELLS:
        return mask

    surface = _cast_terms(height, width)[window]
    difference = _difference_from_floor(_tint(pixels, inside.shape), ring, surface)
    threshold = _split(difference[inside])
    if threshold < max(MIN_CONTRAST, float(np.quantile(difference[ring], FLOOR_QUANTILE))):
        return mask
    toy = _fill(inside & (difference > threshold), FILL_CELLS) & inside
    if toy.sum() < MIN_SHARE * inside.sum():
        return mask
    result = np.zeros_like(mask)
    result[window] = toy
    return result


def _tint(pixels: NDArray[np.uint8], shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Two log colour ratios per cell; the same for a surface in light and in shadow."""
    height, width = shape
    blocks = pixels.reshape(height, pixels.shape[0] // height, width, -1, 3)
    logs = np.log(blocks.mean(axis=(1, 3)) + DARK_OFFSET)
    tint: NDArray[np.float64] = np.stack(
        [logs[..., 0] - logs[..., 1], logs[..., 2] - logs[..., 1]], axis=-1
    )
    return tint


def _cast_terms(height: int, width: int) -> NDArray[np.float64]:
    """The terms of the surface that describes the camera's colour cast, per cell of the frame.

    The cast is green in the middle of the frame and pink towards its edges (2026-12-29, tiles
    and carpet), so it bends around the frame's middle: besides a second-degree surface there
    are terms with the squared distance from there.
    """
    rows, cols = np.mgrid[:height, :width]
    y = ((rows + 0.5) / height - 0.5) * height / width
    x = (cols + 0.5) / width - 0.5
    distance2 = y * y + x * x
    terms: NDArray[np.float64] = np.stack(
        [
            *(np.ones_like(x), y, x, y * y, y * x, x * x),
            *(distance2 * distance2, distance2 * y, distance2 * x),
        ],
        axis=-1,
    )
    return terms


def _difference_from_floor(
    tint: NDArray[np.float64], ring: NDArray[np.bool_], surface: NDArray[np.float64]
) -> NDArray[np.float64]:
    """How far each cell's tint is from the floor's there.

    The camera's colour cast varies over the image, so the floor's tint is a surface fitted to
    the ring rather than one value. The ring also holds other things (tile joints, other
    toys): the cells that fit worst are left out and the surface is fitted again.
    """
    floor = ring
    for _ in range(FIT_ROUNDS):
        fit, *_ = np.linalg.lstsq(surface[floor], tint[floor], rcond=None)
        difference: NDArray[np.float64] = np.linalg.norm(tint - surface @ fit, axis=-1)
        floor = ring & (difference <= np.quantile(difference[ring], FIT_SHARE))
    return difference


def _split(values: NDArray[np.float64]) -> float:
    """The threshold that best parts ``values`` into a low and a high group (Otsu)."""
    ordered = np.sort(values)
    count = len(ordered)
    if count < 2:
        return 0.0
    sums = np.cumsum(ordered)
    low = np.arange(1, count)
    low_mean = sums[:-1] / low
    high_mean = (sums[-1] - sums[:-1]) / (count - low)
    best = int(np.argmax(low * (count - low) * (high_mean - low_mean) ** 2))
    return float((ordered[best] + ordered[best + 1]) / 2)


def _grow(mask: NDArray[np.bool_], cells: int) -> NDArray[np.bool_]:
    """``mask`` plus everything within ``cells`` steps of it."""
    grown = mask
    for _ in range(cells):
        wider = grown.copy()
        wider[1:] |= grown[:-1]
        wider[:-1] |= grown[1:]
        wider[:, 1:] |= grown[:, :-1]
        wider[:, :-1] |= grown[:, 1:]
        grown = wider
    return grown


def _fill(mask: NDArray[np.bool_], cells: int) -> NDArray[np.bool_]:
    """``mask`` with narrow gaps and small holes filled."""
    padded = np.pad(mask, cells + 1)
    filled = ~_grow(~_grow(padded, cells), cells)
    inner = slice(cells + 1, -(cells + 1))
    return filled[inner, inner]
