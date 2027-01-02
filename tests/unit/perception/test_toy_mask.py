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


def with_colour_cast(image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The camera's cast: green in the middle of the frame, pink towards its edges."""
    height, width = image.shape[:2]
    rows, cols = np.mgrid[:height, :width]
    distance = np.hypot((rows / height - 0.5) * height / width, cols / width - 0.5)
    green = 1 + 0.35 * np.exp(-((distance / 0.25) ** 2))
    cast = np.stack([np.ones_like(green), green, np.ones_like(green)], axis=-1)
    return np.clip(image * cast * 0.75, 0, 255).astype(np.uint8)


def test_floor_in_the_green_middle_of_the_frame_is_not_taken_for_toy() -> None:
    # 2027-01-02: a capricorn below the middle of the frame; the green floor beyond it stayed in
    # its mask, parts of its body were cut out, and the jaws closed on its neck.
    image = scene()
    paint(image, slice(75, 105), slice(50, 90), (62, 68, 84))
    mask = box_mask(slice(52, 107), slice(44, 104))
    toy = without_floor(mask, with_colour_cast(image))
    assert toy[77:103, 52:88].mean() > 0.95
    assert toy[54:72].sum() < 0.05 * mask[54:72].sum()
    aim = thickest_point(toy)
    assert aim is not None
    assert aim.y * 120 == pytest.approx(90, abs=2)
    assert aim.x * 160 == pytest.approx(70, abs=2)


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


def test_a_patch_on_a_body_with_the_floors_tint_does_not_stand_for_the_toy() -> None:
    # 2027-01-02: a cow lying across with its white belly to the camera; only the patch around
    # the udder was left of it, which pointed at the robot.
    image = scene()
    paint(image, slice(60, 90), slice(40, 100), (200, 180, 210))  # belly: as the floor
    paint(image, slice(61, 89), slice(70, 81), BROWN)  # udder: 17 % of the body
    mask = box_mask(slice(60, 90), slice(40, 100))
    assert (without_floor(mask, image) == mask).all()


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
