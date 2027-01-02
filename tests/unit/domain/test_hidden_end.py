from __future__ import annotations

import pytest

from jetank.domain.detection import BoundingBox, ImagePoint, Track
from jetank.domain.hidden_end import HiddenEnd
from tests.unit.control.lying_toy_helpers import VIEW, project, raised_head, toy_points

LENGTH_CM = 13.0


def seen(ahead_cm: float, track_id: int = 1, aim: bool = True) -> tuple[Track, float]:
    """A toy with a raised head, end-on, as far as it is in view, and its whole middle."""
    points = raised_head(toy_points(0.0, 0.0, 0.0, (LENGTH_CM, 5.0))[:, [1, 0, 2]], 4.0)
    x, y = project(points[:, [1, 0, 2]] + [0.0, ahead_cm, 0.0])
    inside = y <= 1.0
    track = Track(
        track_id=track_id,
        label="toy_animal",
        box=BoundingBox(x1=x.min(), y1=y.min(), x2=x.max(), y2=min(1.0, y.max())),
        confidence=0.8,
        hits=3,
        first_seen_s=0.0,
        last_seen_s=0.0,
        confirmed=True,
        aim=ImagePoint(x=0.5, y=float(y[inside].mean())) if aim else None,
    )
    return track, float(y.mean())


def driven_up(first_cm: float = 30.0, last_cm: float = 19.0, steps: int = 10) -> HiddenEnd:
    hidden = HiddenEnd(VIEW)
    for i in range(steps):
        track, _ = seen(first_cm + (last_cm - first_cm) * i / (steps - 1))
        assert hidden.complete(track) == track  # all in view: nothing to correct
    return hidden


@pytest.mark.parametrize("ahead_cm", [11.0, 9.5, 8.0])
def test_the_middle_of_a_toy_cut_off_by_the_picture_is_found(ahead_cm: float) -> None:
    track, whole_y = seen(ahead_cm)
    assert track.aim is not None
    assert track.aim.y < whole_y - 0.02
    found = driven_up().complete(track).aim
    assert found is not None
    assert found.y == pytest.approx(whole_y, abs=0.04)
    assert found.x == track.aim.x


def test_without_whole_views_from_different_distances_nothing_is_guessed() -> None:
    track, _ = seen(9.0)
    assert HiddenEnd(VIEW).complete(track) == track
    assert driven_up(steps=3).complete(track) == track
    assert driven_up(first_cm=20.0, last_cm=19.5).complete(track) == track


def test_another_toy_is_learned_anew() -> None:
    track, _ = seen(9.0, track_id=2)
    assert driven_up().complete(track) == track


def test_the_aim_never_moves_up() -> None:
    track, _ = seen(9.0)
    assert track.aim is not None
    low = track.model_copy(update={"aim": track.aim.model_copy(update={"y": 0.99})})
    assert driven_up().complete(low) == low


def test_a_toy_without_an_aim_or_above_the_horizon_is_left_as_it_is() -> None:
    track, _ = seen(9.0, aim=False)
    assert driven_up().complete(track) == track
    near, _ = seen(9.0)
    high = near.model_copy(update={"box": near.box.model_copy(update={"y1": 0.0})})
    assert driven_up().complete(high) == high


def test_readings_no_toy_on_the_floor_can_give_are_not_used() -> None:
    hidden = HiddenEnd(VIEW)
    for i in range(10):  # the far end stays put while the middle comes closer
        track, _ = seen(30.0 - 1.1 * i)
        hidden.complete(track.model_copy(update={"box": track.box.model_copy(update={"y1": 0.3})}))
    cut, _ = seen(9.0)
    assert hidden.complete(cut) == cut


def test_after_forgetting_nothing_is_guessed() -> None:
    hidden = driven_up()
    hidden.forget()
    track, _ = seen(9.0)
    assert hidden.complete(track) == track


def test_a_part_that_ends_above_the_bottom_is_not_taken_for_the_whole_toy() -> None:
    """2027-01-02: close up, a cow's rump was missing from its outline."""
    track, whole_y = seen(10.0)
    part = track.model_copy(
        update={
            "box": track.box.model_copy(update={"y2": 0.86}),
            "aim": ImagePoint(x=0.5, y=0.58),
        }
    )
    found = driven_up().complete(part).aim
    assert found is not None
    assert found.y == pytest.approx(whole_y, abs=0.04)
