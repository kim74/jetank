from __future__ import annotations

from datetime import datetime, timezone

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from jetank.config.approach import ApproachConfig
from jetank.config.grasp import GraspConfig
from jetank.domain.detection import BoundingBox, Track
from jetank.domain.grasp import (
    UNKNOWN_ANIMAL,
    GraspAttempt,
    GraspOutcome,
    JawReading,
    judge_grasp,
    pose_for_jaws,
    toy_at_spot,
    worth_retrying,
)
from jetank.domain.servo import ArmPose, JointName

CONFIG = GraspConfig(check_x=0.43, check_top=0.67, check_tolerance=0.1, check_rise=0.08)
HOLDING = JawReading(position=798, holding=True)
EMPTY = JawReading(position=655, holding=False)


def toy(center_x: float = 0.43, top: float = 0.67, label: str = "toy_animal") -> Track:
    box = BoundingBox(x1=center_x - 0.05, y1=top, x2=center_x + 0.05, y2=min(1.0, top + 0.25))
    return Track(
        track_id=1,
        label=label,
        box=box,
        confidence=0.8,
        hits=1,
        first_seen_s=0.0,
        last_seen_s=0.0,
    )


def test_a_toy_at_the_grasp_spot_is_still_there() -> None:
    assert toy_at_spot([toy()], "toy_animal", CONFIG)
    assert toy_at_spot([toy(center_x=0.52, top=0.6)], "toy_animal", CONFIG)


@pytest.mark.parametrize(("center_x", "top"), [(0.2, 0.67), (0.43, 0.45), (0.7, 0.9)])
def test_a_toy_elsewhere_is_not_at_the_spot(center_x: float, top: float) -> None:
    assert not toy_at_spot([toy(center_x=center_x, top=top)], "toy_animal", CONFIG)


def test_a_toy_seen_in_the_jaws_is_not_on_the_floor() -> None:
    """2026-12-26: the lifted giraffe was seen at top 0.56, almost above the spot."""
    config = GraspConfig()
    assert not toy_at_spot([toy(center_x=0.50, top=0.56)], "toy_animal", config)
    assert toy_at_spot([toy(center_x=0.45, top=0.61)], "toy_animal", config)


@pytest.mark.parametrize("beside_body", [-0.07, 0.10])
def test_a_missed_toy_is_found_although_its_box_is_not_centred_on_its_body(
    beside_body: float,
) -> None:
    """Legs and neck move the box's middle off the body, which the robot aims at."""
    missed = toy(center_x=ApproachConfig().target_x + beside_body, top=0.67)
    assert toy_at_spot([missed], "toy_animal", GraspConfig())


def wide(x1: float, x2: float, top: float) -> Track:
    return toy().model_copy(update={"box": BoundingBox(x1=x1, y1=top, x2=x2, y2=1.0)})


def test_with_empty_jaws_any_part_of_a_toy_at_the_spot_is_a_toy_left_there() -> None:
    """2027-01-02: a cow lying across; only its front half was boxed, its middle at x 0.70."""
    cow = wide(0.50, 0.90, top=0.75)
    assert toy_at_spot([cow], "toy_animal", GraspConfig(), jaws_empty=True)
    assert not toy_at_spot([cow], "toy_animal", GraspConfig())  # firm grip: another toy


def test_with_empty_jaws_toys_well_beside_the_spot_or_lifted_do_not_count() -> None:
    config = GraspConfig()
    assert not toy_at_spot([wide(0.70, 0.95, top=0.75)], "toy_animal", config, jaws_empty=True)
    assert not toy_at_spot([wide(0.05, 0.30, top=0.75)], "toy_animal", config, jaws_empty=True)
    # a giraffe held by its legs, 2026-12-27
    assert not toy_at_spot([wide(0.23, 0.67, top=0.28)], "toy_animal", config, jaws_empty=True)


def test_other_labels_and_no_tracks_are_not_at_the_spot() -> None:
    assert not toy_at_spot([toy(label="floor")], "toy_animal", CONFIG)
    assert not toy_at_spot([], "toy_animal", CONFIG)


@pytest.mark.parametrize(
    ("left_on_floor", "jaws", "expected"),
    [
        (True, HOLDING, GraspOutcome.MISSED),
        (True, EMPTY, GraspOutcome.MISSED),
        (False, HOLDING, GraspOutcome.HELD),
        (False, EMPTY, GraspOutcome.HELD_THIN),
        (False, None, GraspOutcome.HELD_THIN),
        (None, HOLDING, GraspOutcome.HELD),  # the camera could not judge: the jaws decide
        (None, EMPTY, GraspOutcome.MISSED),
        (None, None, GraspOutcome.MISSED),
    ],
)
def test_judging_the_grasp(
    left_on_floor: bool | None, jaws: JawReading | None, expected: GraspOutcome
) -> None:
    assert judge_grasp(left_on_floor, jaws) is expected


def test_only_held_outcomes_count_as_lifted() -> None:
    assert {o for o in GraspOutcome if o.lifted} == {GraspOutcome.HELD, GraspOutcome.HELD_THIN}


def test_an_attempt_round_trips_through_json() -> None:
    attempt = GraspAttempt(
        record_id="20261206-162108-000000",
        recorded_at=datetime(2026, 12, 6, 16, 21, 8, tzinfo=timezone.utc),
        animal="  Cow ",
        toy_box=toy().box,
        approach="reached",
        closed_jaws=HOLDING,
        lifted_jaws=HOLDING,
        toy_left_on_floor=False,
        outcome=GraspOutcome.HELD,
    )
    assert attempt.animal == "cow"
    assert GraspAttempt.model_validate_json(attempt.model_dump_json()) == attempt


def test_attempts_default_to_an_unknown_animal_and_refuse_odd_names() -> None:
    moment = datetime(2026, 12, 6, tzinfo=timezone.utc)
    attempt = GraspAttempt(
        record_id="20261206-000000-000000", recorded_at=moment, outcome=GraspOutcome.MISSED
    )
    assert attempt.animal == UNKNOWN_ANIMAL
    with pytest.raises(ValidationError):
        GraspAttempt(
            record_id="20261206-000000-000000",
            recorded_at=moment,
            animal="../cow",
            outcome=GraspOutcome.MISSED,
        )


@pytest.mark.parametrize(
    ("outcome", "toy_left", "retry"),
    [
        (GraspOutcome.MISSED, True, True),
        (GraspOutcome.MISSED, None, False),  # only the jaws said so
        (GraspOutcome.HELD_THIN, False, False),
        (GraspOutcome.HELD, False, False),
        (GraspOutcome.FAILED, None, False),
        (GraspOutcome.TIMED_OUT, True, False),
        (GraspOutcome.CANCELLED, True, False),
    ],
)
def test_only_a_miss_the_camera_confirmed_is_tried_again(
    outcome: GraspOutcome, toy_left: bool | None, retry: bool
) -> None:
    assert worth_retrying(outcome, toy_left) is retry


OPENED = ArmPose(positions={JointName.SHOULDER: 900, JointName.ELBOW: 147})
CLOSED = ArmPose(positions={JointName.SHOULDER: 874})


def shoulder_at(jaw_gap: float, lead: int = 0) -> int:
    return pose_for_jaws(OPENED, CLOSED, jaw_gap, lead).positions[JointName.SHOULDER]


def test_the_pose_matches_the_heights_measured_on_the_robot() -> None:
    """2026-12-28: the tips cleared the tile at 900 while 90 % open, and at 874 closed."""
    assert shoulder_at(1.0) == 900
    assert shoulder_at(0.0) == 874
    ninety_percent_open = (933 - 610) / (955 - 610)
    assert 874 < shoulder_at(ninety_percent_open) < 900


def test_only_joints_in_both_poses_move() -> None:
    assert set(pose_for_jaws(OPENED, CLOSED, 0.5).positions) == {JointName.SHOULDER}


def test_the_lead_goes_in_the_direction_of_the_move_and_only_once_it_moves() -> None:
    assert shoulder_at(1.0, lead=14) == 900
    assert shoulder_at(0.0, lead=14) == 860
    assert pose_for_jaws(CLOSED, OPENED, 0.0, 14).positions == {JointName.SHOULDER: 914}


def test_poses_without_a_common_joint_are_rejected() -> None:
    with pytest.raises(ValueError, match="no joint in common"):
        pose_for_jaws(ArmPose(positions={JointName.ELBOW: 147}), CLOSED, 0.5)


@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.integers(0, 40))
def test_the_arm_never_comes_down_while_the_jaws_close(a: float, b: float, lead: int) -> None:
    narrow, wide = sorted((a, b))
    assert shoulder_at(narrow, lead) <= shoulder_at(wide, lead) <= 900
