from __future__ import annotations

import numpy as np
import pytest

from jetank.perception.aim import body_of, peel, thickest_point


def test_an_empty_mask_has_no_aim_point() -> None:
    assert thickest_point(np.zeros((20, 30), np.bool_)) is None


def test_legs_and_neck_do_not_pull_the_aim_off_the_body() -> None:
    mask = np.zeros((120, 160), np.bool_)
    mask[70:110, 40:64] = True  # body, middle at x 52, y 90
    mask[30:70, 50:56] = True  # neck
    mask[95:101, 64:110] = True  # legs to the right: the box spans 40..110, middle 75
    aim = thickest_point(mask)
    assert aim is not None
    assert aim.x * 160 == pytest.approx(52, abs=2)
    assert aim.y * 120 == pytest.approx(90, abs=4)


def test_a_body_cut_off_by_the_image_still_counts_as_thick() -> None:
    mask = np.zeros((120, 160), np.bool_)
    mask[110:, 40:70] = True  # only the top of the body is in the image
    mask[80:90, 90:140] = True  # a longer, thinner part
    aim = thickest_point(mask)
    assert aim is not None
    assert aim.x * 160 == pytest.approx(55, abs=1)


@pytest.mark.parametrize("cells", [1, 2])
def test_tiny_masks_are_aimed_at_their_middle(cells: int) -> None:
    mask = np.zeros((20, 20), np.bool_)
    mask[5 : 5 + cells, 8 : 8 + cells] = True
    aim = thickest_point(mask)
    assert aim is not None
    assert aim.x * 20 == pytest.approx(8 + cells / 2)


def test_a_mask_filling_the_frame_ends() -> None:
    aim = thickest_point(np.ones((30, 40), np.bool_))
    assert aim is not None
    assert (aim.x, aim.y) == pytest.approx((0.5, 0.5))


def test_the_body_shape_follows_the_body_and_not_the_legs() -> None:
    mask = np.zeros((120, 160), np.bool_)
    mask[50:70, 40:100] = True  # body: lies from left to right
    mask[70:110, 45:50] = True  # legs towards the robot
    mask[70:110, 90:95] = True
    body = body_of(peel(mask))
    assert body is not None
    assert body.center.y * 120 == pytest.approx(60, abs=3)
    assert body.var_x * 160**2 > 5 * body.var_y * 120**2


def test_a_slanted_body_has_a_covariance_of_the_right_sign() -> None:
    rows, cols = np.mgrid[:120, :160]
    down_right = (np.abs(rows - cols + 20) < 10) & (cols > 40) & (cols < 100)
    body = body_of(peel(down_right))
    assert body is not None
    assert body.cov_xy > 0


def test_nothing_or_a_speck_has_no_body_shape() -> None:
    mask = np.zeros((120, 160), np.bool_)
    assert body_of(peel(mask)) is None
    mask[5:7, 5:7] = True
    assert body_of(peel(mask)) is None


def test_a_filled_box_is_marked_as_a_rectangle_and_an_ellipse_is_not() -> None:
    box = np.zeros((120, 160), np.bool_)
    box[50:80, 40:100] = True
    rows, cols = np.mgrid[:120, :160]
    ellipse = ((rows - 60) / 15) ** 2 + ((cols - 80) / 30) ** 2 < 1
    from_box, from_ellipse = body_of(peel(box)), body_of(peel(ellipse))
    assert from_box is not None
    assert from_ellipse is not None
    assert from_box.rectangle
    assert not from_ellipse.rectangle
