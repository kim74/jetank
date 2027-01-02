"""
Carry the toy in the jaws to the drop-off and put it down there (M5).

Layer: app

DRIVES THE ROBOT AND MOVES THE ARM, with no obstacle check. Whatever goes wrong on the way, the
toy is put down where the robot is, unless the servos fail: it must not stay in the jaws.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jetank.app.behaviour_runner import run_until_done
from jetank.app.find_toy import describe as describe_look
from jetank.app.standing_rig import POSE_SETTLE_S
from jetank.control.back_off import BackOff
from jetank.control.drive_to_drop_off import DriveToDropOff, DropOffOutcome, DropOffPhase
from jetank.control.facing import FaceTarget
from jetank.control.look_around import LookAround, LookAroundOutcome
from jetank.control.place import PlaceOutcome, PlaceToy
from jetank.domain.drop_off import DROP_OFF_LABEL, DeliveryOutcome
from jetank.domain.facing import FacingOutcome

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.app.grasp_rig import GraspingRig
    from jetank.config.settings import JetankSettings
    from jetank.control.drive_to_drop_off import DropOffStatus
    from jetank.control.grasp import GraspPoses
    from jetank.interfaces.clock import Clock


def deliver(
    rig: GraspingRig,
    settings: JetankSettings,
    poses: GraspPoses,
    clock: Clock,
    sleep: Callable[[float], None],
    show: Callable[[str], None] = print,
    holding: bool = True,
) -> DeliveryOutcome:
    """Find the marker, drive there, put the toy down and back away.

    Args:
        rig: Perception must look for the marker (``deliver.enabled``).
        settings: Uses ``deliver``, ``look_around``, ``facing``, ``grasp`` and the camera view.
        poses: The taught poses; the robot drives with the arm in ``search``.
        clock: Same time base as the perception snapshots.
        sleep: Blocks for the given number of seconds.
        show: Gets a line for every step.
        holding: There is a toy in the jaws; ``False`` tries the way out with empty jaws.

    Raises:
        ServoError: The arm could not be moved to ``search``, or a servo did not answer.
    """
    show("raising the arm to carry the toy")
    sleep(rig.arm.move_pose(poses.search) + POSE_SETTLE_S)
    reached = _go_there(rig, settings, clock, sleep, show)
    period_s = settings.teleop.tick_period_s
    lost = holding and not _still_held(rig, settings)
    if lost:
        show("the jaws are empty: the toy was lost on the way")
    place = PlaceToy(rig.arm, rig.gripper, clock, settings.grasp, poses)
    placed = run_until_done(
        place, rig.drive, sleep, period_s, lambda s: show(s.phase.value.replace("_", " "))
    )
    if placed.outcome is not PlaceOutcome.PLACED:
        show(f"putting down failed: {placed.detail}")
        return DeliveryOutcome.FAILED
    if not reached:
        show("the toy was put down here, not at the drop-off")
        return DeliveryOutcome.TOY_LOST if lost else DeliveryOutcome.NOT_REACHED
    config = settings.deliver
    show("backing away")
    back_off = BackOff(rig.drive, rig.perception, clock, config.back_speed, config.back_s)
    run_until_done(back_off, rig.drive, sleep, period_s, lambda _: None)
    outcome = DeliveryOutcome.TOY_LOST if lost else DeliveryOutcome.DELIVERED
    show(outcome.value.replace("_", " "))
    return outcome


def _go_there(
    rig: GraspingRig,
    settings: JetankSettings,
    clock: Clock,
    sleep: Callable[[float], None],
    show: Callable[[str], None],
) -> bool:
    """Look for the marker, face it and drive up to it; again if it gets out of sight."""
    config = settings.deliver
    period_s = settings.teleop.tick_period_s
    for _ in range(config.max_tries):
        hottest = max((servo.temperature_c for servo in rig.servos()), default=0)
        if hottest > config.max_temperature_c:
            show(f"a servo is too hot to go on carrying ({hottest} C)")
            return False
        look = LookAround(
            rig.drive,
            rig.perception,
            clock,
            settings.look_around,
            settings.facing,
            DROP_OFF_LABEL,
        )
        looked = run_until_done(
            look,
            rig.drive,
            sleep,
            period_s,
            lambda s: show(describe_look(s, "drop-off")),
        )
        if looked.outcome is not LookAroundOutcome.FOUND:
            return False
        face = FaceTarget(rig.drive, rig.perception, clock, settings.facing, DROP_OFF_LABEL)
        faced = run_until_done(face, rig.drive, sleep, period_s, lambda _: None)
        show(f"facing the drop-off: {'-' if faced.outcome is None else faced.outcome.value}")
        if faced.outcome is FacingOutcome.PERCEPTION_FAILED:
            return False
        if faced.outcome is not FacingOutcome.CENTRED:
            continue
        way = DriveToDropOff(rig.drive, rig.perception, clock, config, settings.reposition.view)
        arrived = run_until_done(way, rig.drive, sleep, period_s, lambda s: show(describe(s)))
        if arrived.outcome is DropOffOutcome.REACHED:
            return True
        if arrived.outcome is not DropOffOutcome.LOST:
            return False  # stuck, out of time or blind: trying again would not help
    return False


def _still_held(rig: GraspingRig, settings: JetankSettings) -> bool:
    gripper = rig.gripper
    return gripper.calibration.is_holding(
        gripper.status().servo.position, gripper.target, settings.gripper.holding_margin
    )


def describe(status: DropOffStatus) -> str:
    """One line about a new phase, e.g. ``driving to the drop-off (marker at 92 cm)``."""
    away = "" if status.distance_cm is None else f" (marker at {status.distance_cm:.0f} cm)"
    if status.phase is DropOffPhase.DONE:
        outcome = "?" if status.outcome is None else status.outcome.value.replace("_", " ")
        return f"drop-off {outcome}{away}"
    if status.phase is DropOffPhase.DRIVING:
        return f"driving to the drop-off{away}"
    return f"waiting to see the marker again{away}"
