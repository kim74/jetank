"""
One timed measurement run: step the perception loop for a while and keep a sample per step.

Layer: control

Moves nothing. The caller owns the perception loop (normally a fresh one per run, so tracks
from the previous distance do not carry over) and calls this from one thread; each step
blocks at most for the loop's frame timeout, so a run ends at the latest one timeout after
``duration_s``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from jetank.domain.measurement import MeasurementSample

if TYPE_CHECKING:
    from collections.abc import Callable

    from jetank.domain.perception import PerceptionSnapshot
    from jetank.interfaces.clock import Clock


def measure_run(
    step: Callable[[], PerceptionSnapshot],
    clock: Clock,
    sleep: Callable[[float], None],
    *,
    label: str,
    duration_s: float,
    max_fps: float,
) -> list[MeasurementSample]:
    """Step perception for ``duration_s`` at no more than ``max_fps`` steps per second.

    Pacing like the perception worker in teleop keeps the numbers close to what the
    behaviour will get.

    Args:
        step: Analyses the next frame and returns the published snapshot (e.g.
            :meth:`~jetank.control.perception_loop.PerceptionLoop.step`).
        clock: Same time base as the frames.
        sleep: Blocks for the given number of seconds.
        label: Detection label to measure, e.g. ``toy_animal``.
        duration_s: Length of the run in seconds.
        max_fps: Upper limit on steps per second.

    Returns:
        One sample per step, in order.

    Raises:
        ValueError: ``duration_s`` or ``max_fps`` is not positive.
    """
    if duration_s <= 0 or max_fps <= 0:
        raise ValueError("duration_s and max_fps must be positive")
    period_s = 1.0 / max_fps
    samples: list[MeasurementSample] = []
    end_s = clock.monotonic() + duration_s
    while (started_s := clock.monotonic()) < end_s:
        samples.append(MeasurementSample.of(step(), label))
        remaining_s = period_s - (clock.monotonic() - started_s)
        if remaining_s > 0:
            sleep(remaining_s)
    return samples
