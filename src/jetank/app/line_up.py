"""
Line up with a toy before grasping it: look how it lies and, if across, drive round to its end.

Layer: app

DRIVES THE ROBOT, partly without seeing the toy and with no obstacle check: clear the floor all
round the toy and keep the stair blocked off.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, Final

from jetank.app.approach_command import face_and_approach
from jetank.app.behaviour_runner import run_until_done
from jetank.control.detour import DetourOutcome, DriveDetour
from jetank.control.look_at_lie import LookAtLie
from jetank.domain.approach import ApproachOutcome
from jetank.domain.detour import LieVerdict, judge_lie, plan_detour
from jetank.domain.hidden_end import HiddenEnd
from jetank.domain.lie import Look, bearing_of, merge_looks

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.app.standing_rig import TurningRig
    from jetank.config.settings import JetankSettings
    from jetank.domain.lie import ToyLie
    from jetank.interfaces.clock import Clock

#: Near enough to look: for that, neither the distance nor the side has to be exact.
_NEAR_ENOUGH: Final = frozenset(
    {ApproachOutcome.REACHED, ApproachOutcome.OFF_CENTRE, ApproachOutcome.OVERSHOT}
)


#: Of ``approach.coast``, where the robot looks: an image width covers more floor there. With all
#: of it, the robot crept up in 10 tiny steps (2027-01-02).
_LOOK_COAST_SHARE: Final = 0.4


class LineUpOutcome(str, Enum):
    """Whether the toy can be grasped from where the robot stands now."""

    READY = "ready"
    STILL_ACROSS = "still_across"
    """It lies across, and the detours are used up or there is no room for one."""
    FAILED = "failed"
    """The toy was not reached or not found again."""


def line_up(
    rig: TurningRig,
    settings: JetankSettings,
    label: str,
    clock: Clock,
    sleep: Callable[[float], None],
    show: Callable[[str], None] = print,
    hidden_end: HiddenEnd | None = None,
) -> LineUpOutcome:
    """Drive near the nearest toy, look how it lies, and go round to its end if needed.

    A toy whose direction cannot be told is ready too: grasping it from here is as good as from
    anywhere else.

    Args:
        hidden_end: Learns the toy on the way, from where the robot ends up; for the next approach.
    """
    hidden_end = hidden_end or HiddenEnd(settings.reposition.view)
    config = settings.reposition
    period_s = settings.teleop.tick_period_s
    near = near_toy(looking_distance(settings))
    looks: list[Look] = []
    heading_deg = 0.0  # from the first look
    toy_bearing_deg: float | None = None
    for detours in range(config.max_detours + 1):
        reached = face_and_approach(rig, near, label, clock, sleep, show, hidden_end)
        if reached not in _NEAR_ENOUGH:
            return LineUpOutcome.FAILED
        look = LookAtLie(rig.drive, rig.perception, clock, config, label)
        lie = run_until_done(look, rig.drive, sleep, period_s, lambda _: None).lie
        if lie is None:
            show("cannot tell how the toy lies")
            return LineUpOutcome.FAILED
        if toy_bearing_deg is None:
            looks.clear()  # the headings of earlier looks cannot be compared with this one
        else:
            # Since the toy was found again, the robot turned on the spot and drove at it: seen
            # from above, the line of sight still points the same way.
            heading_deg += toy_bearing_deg - bearing_of(lie, config.turn_centre_cm)
        looks.append(Look(lie=lie, heading_deg=heading_deg))
        if len(looks) > 1:
            show(f"this look alone: {lie.off_deg:.0f} deg from end-on; together with the others:")
            lie = merge_looks(looks)
        verdict = judge_lie(lie, config)
        show(describe(lie, verdict))
        if verdict is not LieVerdict.ACROSS:
            return LineUpOutcome.READY
        if detours == config.max_detours:
            break
        detour = plan_detour(lie, config)
        if detour is None:
            show("no way round the toy with enough clearance")
            break
        show(
            f"driving round: turn {detour.turn_out_deg:+.0f} deg, {detour.drive_cm:.0f} cm, "
            f"turn back {detour.turn_back_deg:+.0f} deg"
        )
        hidden_end.forget()
        behaviour = DriveDetour(
            rig.drive, rig.perception, clock, config, settings.facing, detour, label
        )
        status = run_until_done(
            behaviour, rig.drive, sleep, period_s, lambda s: show(s.phase.value.replace("_", " "))
        )
        toy_bearing_deg = status.toy_bearing_deg
        if status.outcome is not DetourOutcome.TOY_IN_VIEW:
            show(f"detour ended {'-' if status.outcome is None else status.outcome.value}")
            return LineUpOutcome.FAILED
    return LineUpOutcome.STILL_ACROSS


def looking_distance(settings: JetankSettings) -> JetankSettings:
    """``settings`` with an approach that stops where the robot looks how the toy lies."""
    approach = settings.approach.model_copy(
        # The whole toy is in view there, so the body alone decides where to stop.
        # Farther off, rolling on moves the toy less in the image than at the jaws.
        update={
            "reach_aim": settings.reposition.look_aim,
            "stop_top": 0.2,
            "reach_extra": 0.2,
            "coast": settings.approach.coast * _LOOK_COAST_SHARE,
        }
    )
    return settings.model_copy(update={"approach": approach})


def near_toy(settings: JetankSettings) -> JetankSettings:
    """``settings`` for facing a toy the robot is already close to."""
    config = settings.reposition
    facing = settings.facing.model_copy(
        update={"dead_band": config.near_dead_band, "correction": config.near_correction}
    )
    return settings.model_copy(update={"facing": facing})


def describe(lie: ToyLie, verdict: LieVerdict) -> str:
    """One line, e.g. ``toy lies across (75 deg from end-on, 1.9 x as long as wide, 17 cm)``."""
    return (
        f"toy lies {verdict.value.replace('_', ' ')} ({lie.off_deg:.0f} deg from end-on, "
        f"{lie.elongation:.1f} x as long as wide, {lie.ahead_cm:.0f} cm)"
    )
