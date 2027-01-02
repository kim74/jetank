"""
Look around for a toy until one is in view.

Layer: app

TURNS THE ROBOT on the spot, with no obstacle check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jetank.app.behaviour_runner import run_until_done
from jetank.control.look_around import (
    LookAround,
    LookAroundOutcome,
    LookAroundPhase,
    LookAroundStatus,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.app.standing_rig import TurningRig
    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock


def find_toy(
    rig: TurningRig,
    settings: JetankSettings,
    label: str,
    clock: Clock,
    sleep: Callable[[float], None],
    show: Callable[[str], None] = print,
) -> bool:
    """Turn in steps until a confirmed toy is in view; the robot does not turn if one is already.

    Returns:
        Whether there is a toy in view now.
    """
    behaviour = LookAround(
        rig.drive, rig.perception, clock, settings.look_around, settings.facing, label
    )
    status = run_until_done(
        behaviour, rig.drive, sleep, settings.teleop.tick_period_s, lambda s: show(describe(s))
    )
    return status.outcome is LookAroundOutcome.FOUND


def describe(status: LookAroundStatus, what: str = "toy") -> str:
    """One line about a new phase, e.g. ``no toy in view: turning to 20 deg right``."""
    side = "left" if status.heading_deg > 0 else "right"
    where = (
        "straight ahead" if status.heading_deg == 0 else f"{abs(status.heading_deg):.0f} deg {side}"
    )
    if status.phase is LookAroundPhase.DONE:
        outcome = "?" if status.outcome is None else status.outcome.value.replace("_", " ")
        return f"{what} {outcome} ({where})"
    if status.phase is LookAroundPhase.TURNING:
        return f"no {what} in view: turning to {where}"
    return f"looking {where}"
