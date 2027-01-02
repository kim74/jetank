from __future__ import annotations

from jetank.control.place import PlaceOutcome, PlacePhase, PlaceToy
from jetank.errors import ServoError
from tests.unit.control.test_grasp import CONFIG, GRIPPER, POSES, TICK_S, Rig


def place_toy(rig: Rig, fail_in: PlacePhase | None = None) -> tuple[PlaceToy, list[PlacePhase]]:
    place = PlaceToy(rig.arm, rig.gripper, rig.clock, CONFIG, POSES)
    phases: list[PlacePhase] = []
    for _ in range(2000):
        status = place.step()
        if not phases or phases[-1] is not status.phase:
            phases.append(status.phase)
        if status.phase is fail_in:
            rig.bus.fail_with = ServoError("servo 2 reported fault 0x20")
        if status.outcome is not None:
            return place, phases
        rig.clock.advance(TICK_S)
    raise AssertionError("placing did not end")


def test_the_toy_is_lowered_released_and_the_arm_raised() -> None:
    rig = Rig()
    rig.gripper.shut()
    place, phases = place_toy(rig)
    assert place.status.outcome is PlaceOutcome.PLACED
    assert phases == [
        PlacePhase.LOWERING,
        PlacePhase.PUTTING_DOWN,
        PlacePhase.RELEASING,
        PlacePhase.RETURNING,
        PlacePhase.DONE,
    ]
    assert rig.jaws() == GRIPPER.open_position
    assert rig.shoulder() == 724
    opened = max(i for i, m in enumerate(rig.bus.moves) if m.position == GRIPPER.open_position)
    lowest = POSES.grasp.positions
    assert any(m.position in lowest.values() for m in rig.bus.moves[:opened])  # down first


def test_a_servo_fault_ends_it() -> None:
    place, _ = place_toy(Rig(), fail_in=PlacePhase.LOWERING)
    assert place.status.outcome is PlaceOutcome.FAILED
    assert "0x20" in place.status.detail


def test_cancel_moves_nothing_further() -> None:
    rig = Rig()
    place = PlaceToy(rig.arm, rig.gripper, rig.clock, CONFIG, POSES)
    place.step()
    moves = len(rig.bus.moves)
    assert place.cancel().outcome is PlaceOutcome.CANCELLED
    assert place.cancel() is place.step()
    assert len(rig.bus.moves) == moves
