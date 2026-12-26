from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from jetank.perception.aim import thickest_point
from jetank.perception.toy_mask import without_floor

if TYPE_CHECKING:
    from numpy.typing import NDArray

CELL = 4
FLOOR = (190, 170, 200)
BROWN = (60, 80, 130)


def scene(floor: tuple[int, int, int] = FLOOR) -> NDArray[np.uint8]:
    """A 160 x 120 cell frame of plain floor with a little noise."""
    noise = np.random.default_rng(1).integers(-4, 5, (120 * CELL, 160 * CELL, 3))
    return np.clip(np.array(floor) + noise, 0, 255).astype(np.uint8)


def paint(image: NDArray[np.uint8], rows: slice, cols: slice, colour: tuple[int, int, int]) -> None:
    image[rows.start * CELL : rows.stop * CELL, cols.start * CELL : cols.stop * CELL] = colour


def box_mask(rows: slice, cols: slice) -> NDArray[np.bool_]:
    mask = np.zeros((120, 160), np.bool_)
    mask[rows, cols] = True
    return mask


def test_floor_and_shadow_between_the_legs_are_cut_out() -> None:
    image = scene()
    paint(image, slice(82, 100), slice(40, 90), (95, 85, 100))  # shadow: same tint, half as light
    paint(image, slice(70, 82), slice(40, 90), BROWN)  # body
    paint(image, slice(82, 105), slice(42, 46), BROWN)  # legs
    paint(image, slice(82, 105), slice(80, 84), BROWN)
    mask = box_mask(slice(68, 106), slice(38, 92))
    toy = without_floor(mask, image)
    assert toy[72:80, 42:88].all()
    assert not toy[86:98, 52:74].any()
    before, after = thickest_point(mask), thickest_point(toy)
    assert before is not None
    assert after is not None
    assert before.y * 120 > 84  # between the legs
    assert after.y * 120 == pytest.approx(76, abs=1.5)  # on the body


def test_pale_lines_in_a_coat_are_filled() -> None:
    image = scene()
    paint(image, slice(60, 80), slice(50, 80), BROWN)
    paint(image, slice(60, 80), slice(64, 66), FLOOR)
    toy = without_floor(box_mask(slice(58, 82), slice(48, 82)), image)
    assert toy[62:78, 52:78].all()


@pytest.mark.parametrize("colour", [(200, 180, 210), (120, 107, 126)])
def test_a_toy_with_the_floors_tint_keeps_its_mask(colour: tuple[int, int, int]) -> None:
    image = scene()
    paint(image, slice(60, 80), slice(50, 80), colour)
    mask = box_mask(slice(58, 82), slice(48, 82))
    assert np.array_equal(without_floor(mask, image), mask)


def test_a_grey_image_keeps_the_mask() -> None:
    image = np.repeat(scene()[:, :, :1], 3, axis=2)
    paint(image, slice(60, 80), slice(50, 80), (40, 40, 40))
    mask = box_mask(slice(58, 82), slice(48, 82))
    assert np.array_equal(without_floor(mask, image), mask)


def test_masks_without_floor_around_them_are_kept() -> None:
    everything = np.ones((120, 160), np.bool_)
    nothing = np.zeros((120, 160), np.bool_)
    assert np.array_equal(without_floor(everything, scene()), everything)
    assert np.array_equal(without_floor(nothing, scene()), nothing)


def test_an_image_smaller_than_the_mask_keeps_the_mask() -> None:
    mask = box_mask(slice(58, 82), slice(48, 82))
    assert np.array_equal(without_floor(mask, scene()[:100, :100]), mask)
