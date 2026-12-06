"""
``jetank face --calibrate``: measure how fast the robot turns in place, left and right (M2).

Layer: app

Holds the arm in the ``search`` pose and needs one toy in view. The robot turns left until
the toy has come round once, then right the same way, which also unwinds a power cable.
Each measured turn is printed and appended to ``<directory>/turn_rate.jsonl``.

Moves the tracks: a full turn or two each way, in place or, with ``facing.turn_forward``
(``--forward``), on a forward circle that ends back near the start. Keep the area around the
robot clear. On exit, and on Ctrl-C or SIGTERM/SIGHUP, the motors stop first.
"""

from __future__ import annotations

import contextlib
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from jetank.app.behaviour_runner import run_until_done
from jetank.app.standing_rig import arm_pose, open_turning_rig, target_label
from jetank.control.turn_rate import (
    CalibrationOutcome,
    CalibrationPhase,
    CalibrationStatus,
    TurnRateCalibration,
)
from jetank.domain.kinematics import mix
from jetank.domain.models import DriveCommand
from jetank.domain.turn_rate import TurnDirection, TurnRateResult
from jetank.drivers.json_lines_log import JsonLinesLog
from jetank.drivers.system_clock import SystemClock
from jetank.errors import JetankError

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.config.settings import JetankSettings
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed

logger = logging.getLogger(__name__)

#: Name of the results file inside the measurement directory.
TURN_RATE_FILE: Final = "turn_rate.jsonl"
#: Longest wait for a toy in view before the robot starts turning.
TOY_TIMEOUT_S: Final = 3.0
#: Pause between the two directions, so the robot is standing still when it reverses.
REVERSE_PAUSE_S: Final = 0.5


class TurnRateOptions(BaseModel):
    """What the operator chose on the command line.

    Attributes:
        label: Detection label of the toy; ``None`` = the toy model's first non-floor class.
        pose: Arm pose to hold; ``None`` leaves the arm alone (limp).
        note: Stored with every result, e.g. ``carpet, on cable``.
        directory: Where the results file is.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str | None = None
    pose: str | None = "search"
    note: str = ""
    directory: Path


def turn_rate_log(directory: Path) -> JsonLinesLog[TurnRateResult]:
    """The turn-rate results file in ``directory``."""
    return JsonLinesLog(directory / TURN_RATE_FILE, TurnRateResult, "turn-rate result")


def cmd_calibrate_turn(settings: JetankSettings, options: TurnRateOptions) -> int:
    """Measure one full turn left, then one right. Returns the exit code.

    Returns:
        0 if both directions were measured, 2 otherwise.

    Raises:
        JetankError: The label, pose, camera, model, servo bus or motors are not available,
            or no toy is in view.
    """
    label = target_label(settings, options.label)
    pose = None if options.pose is None else arm_pose(settings, options.pose)
    facing = settings.facing
    log = turn_rate_log(options.directory)
    clock = SystemClock()
    results: list[TurnRateResult] = []
    with contextlib.ExitStack() as stack:
        rig = open_turning_rig(settings, options.pose, pose, clock, stack)
        wait_for_toy(rig.perception, label, clock, time.sleep, TOY_TIMEOUT_S)
        print(f"results are appended to {log.path}")
        try:
            for direction in TurnDirection:
                calibration = TurnRateCalibration(
                    rig.drive,
                    rig.perception,
                    clock,
                    facing.calibration,
                    facing.target_x,
                    label,
                    direction,
                    turn_speed=facing.turn_speed,
                    forward=facing.turn_forward,
                )
                print(f"turning {direction.value} until the toy comes round ...")
                status = run_until_done(
                    calibration,
                    rig.drive,
                    time.sleep,
                    settings.teleop.tick_period_s,
                    lambda s: print(describe(s)),
                )
                if status.outcome is CalibrationOutcome.PERCEPTION_FAILED:
                    break
                if status.period_s is not None:
                    result = TurnRateResult(
                        recorded_at=datetime.now().astimezone(),
                        note=options.note,
                        direction=direction,
                        turn_command=facing.turn_speed,
                        forward=facing.turn_forward,
                        max_speed=power_limit(settings, facing.turn_speed),
                        period_s=status.period_s,
                    )
                    log.append(result)
                    results.append(result)
                time.sleep(REVERSE_PAUSE_S)
        except KeyboardInterrupt as exc:
            rig.drive.stop()
            logger.info("calibration stopped: %s", exc or "Ctrl-C")
    for line in format_results(results):
        print(line)
    if len(results) < len(TurnDirection):
        return 2
    print(rate_hint(results, facing.turn_rate_dps))
    return 0


def power_limit(settings: JetankSettings, turn_speed: float) -> float:
    """The drive limit the calibration's turn runs under: ``max_turn_speed`` on the spot."""
    command = DriveCommand(linear=settings.facing.turn_forward, angular=turn_speed)
    return settings.drive.limit_for(mix(command))


def rate_hint(results: list[TurnRateResult], configured_dps: float) -> str:
    """The line telling which ``facing.turn_rate_dps`` these results call for."""
    mean_dps = sum(r.rate_dps for r in results) / len(results)
    return (
        f"facing.turn_rate_dps for this floor and command: {mean_dps:.1f} "
        f"(configured: {configured_dps:g})"
    )


def wait_for_toy(
    feed: PerceptionFeed,
    label: str,
    clock: Clock,
    sleep: Callable[[float], None],
    timeout_s: float,
) -> None:
    """Wait until a confirmed toy with ``label`` is in view.

    Raises:
        JetankError: None within ``timeout_s``; the robot would turn until the time limit.
    """
    end_s = clock.monotonic() + timeout_s
    while not any(t.label == label for t in feed.snapshot().targets):
        if clock.monotonic() >= end_s:
            raise JetankError(
                f"no '{label}' in view after {timeout_s:g} s: put one 0.3-1 m in front of the robot"
            )
        sleep(0.05)


def describe(status: CalibrationStatus) -> str:
    """One line about a new phase."""
    if status.phase is CalibrationPhase.TIMING:
        return "toy passed the centre: timing one full turn"
    if status.phase is CalibrationPhase.SEARCHING:
        return "searching"
    if status.period_s is not None:
        return f"one full turn in {status.period_s:.2f} s"
    return "?" if status.outcome is None else status.outcome.value


def format_results(results: list[TurnRateResult]) -> list[str]:
    """A table of the measured turns, or a single line if there are none."""
    if not results:
        return ["no turn measured"]
    lines = ["direction  command  forward  track power  s/turn   deg/s"]
    for result in results:
        lines.append(
            f"{result.direction.value:<9}  {result.turn_command:7.2f}  {result.forward:7.2f}  "
            f"{result.track_power:11.2f}  {result.period_s:6.2f}  {result.rate_dps:6.1f}"
        )
    return lines
