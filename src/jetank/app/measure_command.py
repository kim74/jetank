"""
``jetank measure``: perception speed, delay and detection range, robot standing still.

Layer: app

Holds the arm in the ``search`` pose (moving it there first) and asks for the distance to the
toy again and again: put the toy there, type the distance, and the camera model runs for a
few seconds. Each run is printed as a table row and appended to the results file; at the end
the table is printed again with the farthest distance at which the toy was reliably
confirmed. ``--report`` prints the table of the results file without touching the robot.

Never drives. On exit (Enter on an empty line, Ctrl-D, Ctrl-C or SIGTERM/SIGHUP) the arm moves
home and goes limp, then perception and the camera stop.
"""

from __future__ import annotations

import contextlib
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, Field

from jetank.app.signals import raise_on_termination_signals
from jetank.app.wiring import build_camera, build_frame_analyzer, build_servo_bus
from jetank.control.arm import ArmController
from jetank.control.measurement import measure_run
from jetank.control.perception_loop import PerceptionLoop
from jetank.domain.measurement import DEFAULT_RELIABLE_RATE, farthest_reliable, summarize
from jetank.drivers.frame_grabber import FrameGrabber
from jetank.drivers.measurement_log import MeasurementLog
from jetank.drivers.system_clock import SystemClock
from jetank.drivers.system_memory import read_memory_usage
from jetank.errors import ConfigurationError, JetankError
from jetank.perception.tracker import IouTracker

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from jetank.config.settings import JetankSettings
    from jetank.domain.measurement import MeasurementResult
    from jetank.interfaces.frame_source import FrameSource

logger = logging.getLogger(__name__)

#: Seconds of analysis thrown away before the first run: the GPU's first frames are slow.
WARMUP_S: Final = 2.0
#: Extra wait after the arm's move to the search pose before measuring.
POSE_SETTLE_S: Final = 0.5
#: Words that end the session, besides an empty line.
_QUIT: Final = frozenset({"q", "quit", "exit"})


class MeasureOptions(BaseModel):
    """What the operator chose on the command line.

    Attributes:
        duration_s: Length of one run in seconds.
        label: Detection label to measure; ``None`` = the toy model's first non-floor class.
        note: Free text stored with every run (floor, light, which toy...).
        pose: Arm pose to hold while measuring; ``None`` leaves the arm alone (limp).
        directory: Where the results file is.
        min_rate: Share of confirmed frames for a distance to count as reliable.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    duration_s: float = Field(gt=0.0, le=600.0)
    label: str | None = None
    note: str = ""
    pose: str | None = "search"
    directory: Path
    min_rate: float = Field(default=DEFAULT_RELIABLE_RATE, gt=0.0, le=1.0)


def cmd_measure_report(directory: Path, min_rate: float) -> int:
    """Print the table of every result in the results file. Opens no hardware."""
    log = MeasurementLog(directory)
    results = log.load_all()
    if not results:
        print(f"no measurements in {log.path}")
        return 0
    print(f"{len(results)} runs in {log.path}\n")
    for line in format_table(results, min_rate):
        print(line)
    return 0


def cmd_measure(settings: JetankSettings, options: MeasureOptions) -> int:
    """Run the interactive measurement session on the robot. Returns the exit code.

    Raises:
        JetankError: The label, pose, camera, model or servo bus is not available.
    """
    label = options.label or default_label(settings)
    pose = None if options.pose is None else settings.arm.poses.get(options.pose)
    if options.pose is not None and pose is None:
        known = ", ".join(sorted(settings.arm.poses)) or "none"
        raise ConfigurationError(f"no arm pose '{options.pose}' in the config (known: {known})")
    clock = SystemClock()
    log = MeasurementLog(options.directory)
    # Entered in this order so that on exit the arm parks first, then the model is released,
    # then the capture thread and the camera stop.
    with contextlib.ExitStack() as stack:
        camera = build_camera(settings.camera, clock)
        stack.callback(camera.close)
        frames = FrameGrabber(camera, min_period_s=1.0 / settings.camera.fps)
        stack.callback(frames.close)
        frames.start()
        analyzer = build_frame_analyzer(settings.detector)
        stack.callback(analyzer.close)
        if pose is not None:
            bus = build_servo_bus(settings.servos)
            stack.callback(bus.close)
            arm = ArmController(bus, settings.arm.joints, settings.arm.speed_cps)
            stack.callback(arm.park, time.sleep)
            print(f"moving the arm to the '{options.pose}' pose")
            time.sleep(arm.move_pose(pose) + POSE_SETTLE_S)
        stack.enter_context(raise_on_termination_signals())

        def run(distance_cm: float, duration_s: float) -> MeasurementResult:
            loop = PerceptionLoop(
                frames,
                analyzer,
                IouTracker(settings.tracker),  # fresh: no track carries over from before
                clock,
                settings.perception,
                frame_timeout_s=settings.camera.stall_timeout_s,
            )
            samples = measure_run(
                loop.step,
                clock,
                time.sleep,
                label=label,
                duration_s=duration_s,
                max_fps=settings.perception.max_fps,
            )
            return summarize(
                samples,
                distance_cm=distance_cm,
                label=label,
                recorded_at=datetime.now().astimezone(),
                note=options.note,
                memory=read_memory_usage(),
            )

        def measure(distance_cm: float) -> MeasurementResult:
            print(f"measuring '{label}' at {distance_cm:g} cm for {options.duration_s:g} s ...")
            result = run(distance_cm, options.duration_s)
            log.append(result)
            return result

        _warm_up(frames, settings, run)
        print(f"results are appended to {log.path}")
        try:
            results = run_session(input, measure, print, options.min_rate)
        except KeyboardInterrupt as exc:
            logger.info("measurement stopped: %s", exc or "Ctrl-C")
            return 0
    if results:
        print()
        for line in format_table(results, options.min_rate):
            print(line)
    return 0


def default_label(settings: JetankSettings) -> str:
    """The toy model's first class that is not the floor, e.g. ``toy_animal``.

    Only a model with a floor class (the toy model) has an obvious target; for any other
    (e.g. COCO, whose first class is ``person``) the label must be given.

    Raises:
        ConfigurationError: The detector has no floor class: give ``--label``.
    """
    floor = settings.detector.floor_label
    names = [n for n in settings.detector.class_names if n != floor]
    if floor is None or not names:
        raise ConfigurationError("not the toy model (no floor class): give --label")
    return names[0]


def run_session(
    ask: Callable[[str], str],
    measure: Callable[[float], MeasurementResult],
    show: Callable[[str], None],
    min_rate: float,
) -> list[MeasurementResult]:
    """Ask for distances and measure each until the operator is done.

    Args:
        ask: Reads one line after showing a prompt (``input``); ``EOFError`` ends the session.
        measure: Runs one measurement at the given distance in cm.
        show: Prints one line.
        min_rate: Share of confirmed frames for a distance to count as reliable.

    Returns:
        The results, in the order they were measured.
    """
    results: list[MeasurementResult] = []
    show(format_header())
    while True:
        try:
            text = ask("distance to the toy in cm (Enter = done): ").strip()
        except EOFError:
            break
        if not text or text.lower() in _QUIT:
            break
        try:
            distance_cm = parse_distance(text)
        except ValueError as exc:
            show(str(exc))
            continue
        result = measure(distance_cm)
        results.append(result)
        show(format_row(result, min_rate))
    return results


def parse_distance(text: str) -> float:
    """A distance in cm as typed, e.g. ``75`` or ``75cm``.

    Raises:
        ValueError: Not a number, or negative.
    """
    cleaned = text.lower().removesuffix("cm").strip().replace(",", ".")
    try:
        distance = float(cleaned)
    except ValueError:
        raise ValueError(f"'{text}' is not a distance in cm") from None
    if not 0.0 <= distance <= 10_000.0:
        raise ValueError(f"{text}: the distance must be between 0 and 10000 cm")
    return distance


def format_header() -> str:
    """Column titles for :func:`format_row`."""
    return (
        "distance  frames   fps  delay ms p50/p95/max  seen  confirmed  conf  box x  bottom  height"
    )


def format_row(result: MeasurementResult, min_rate: float) -> str:
    """One table line: speed, delay, how often the toy was seen and confirmed, where."""
    delay = "/".join(
        "-" if value is None else f"{value:.0f}"
        for value in (result.latency_ms_median, result.latency_ms_p95, result.latency_ms_max)
    )
    conf = "-" if result.confidence_median is None else f"{result.confidence_median:.2f}"
    box = result.box
    where = (
        "    -       -       -"
        if box is None
        else (f"{box.center_x:5.2f}  {box.bottom_y:6.2f}  {box.height:6.2f}")
    )
    verdict = "reliable" if result.reliable(min_rate) else ""
    faults = f"  {result.faults} faults" if result.faults else ""
    return (
        f"{result.distance_cm:5g} cm  {result.frames:6d}  {result.fps:4.1f}  {delay:>20}  "
        f"{result.seen_rate:4.0%}  {result.confirmed_rate:9.0%}  {conf:>4}  {where}  "
        f"{verdict}{faults}"
    ).rstrip()


def format_table(results: Sequence[MeasurementResult], min_rate: float) -> list[str]:
    """All runs sorted by distance, then the farthest reliable distance."""
    lines = [format_header()]
    lines.extend(format_row(r, min_rate) for r in sorted(results, key=lambda r: r.distance_cm))
    memory = format_memory(results)
    if memory:
        lines.append(memory)
    farthest = farthest_reliable(results, min_rate)
    rule = f"confirmed in >= {min_rate:.0%} of the frames"
    if farthest is None:
        lines.append(f"no distance was reliable ({rule})")
    else:
        lines.append(
            f"farthest reliable distance: {farthest:g} cm ({rule} at every distance up to it)"
        )
    return lines


def format_memory(results: Sequence[MeasurementResult]) -> str:
    """The highest process peak and the lowest available system RAM over the runs, or ``""``."""
    recorded = [r.memory for r in results if r.memory is not None]
    if not recorded:
        return ""
    peak = max(m.process_peak_mb for m in recorded)
    available = [m.system_available_mb for m in recorded if m.system_available_mb is not None]
    line = f"memory: process peak {peak:.0f} MiB"
    if available:
        line += f", system RAM available at least {min(available):.0f} MiB"
    return line


def _warm_up(
    frames: FrameSource,
    settings: JetankSettings,
    run: Callable[[float, float], MeasurementResult],
) -> None:
    """Run the model for a moment and throw the result away, so the first run is not slow.

    Raises:
        JetankError: The camera delivers no frame.
    """
    if frames.next_frame(None, settings.camera.stall_timeout_s) is None:
        raise JetankError("the camera delivers no frames")
    print("warming up the camera model ...")
    run(0.0, WARMUP_S)
