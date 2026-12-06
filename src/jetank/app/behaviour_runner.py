"""
Runs a stepped behaviour (facing, turn calibration) to its end on the calling thread.

Layer: app
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable
    from enum import Enum

    from jetank.control.drive import DriveController


class BehaviourStatus(Protocol):
    """What every behaviour status offers."""

    @property
    def phase(self) -> Enum: ...

    @property
    def outcome(self) -> Enum | None: ...


S = TypeVar("S", bound=BehaviourStatus)
S_co = TypeVar("S_co", bound=BehaviourStatus, covariant=True)


class SteppedBehaviour(Protocol[S_co]):
    """A behaviour that :meth:`step` advances without blocking, until ``outcome`` is set."""

    @property
    def status(self) -> S_co: ...

    def step(self) -> S_co: ...

    def cancel(self) -> S_co: ...


def run_until_done(
    behaviour: SteppedBehaviour[S],
    drive: DriveController,
    sleep: Callable[[float], None],
    period_s: float,
    on_phase: Callable[[S], None],
) -> S:
    """Tick the drive watchdog and step ``behaviour`` every ``period_s`` until it is done.

    ``on_phase`` gets every status whose phase differs from the one before. The behaviour is
    cancelled (robot stopped) when this returns or raises, also on Ctrl-C.

    Returns:
        The final status, with its outcome set.
    """
    previous = behaviour.status
    try:
        while True:
            drive.tick()
            status = behaviour.step()
            if status.phase is not previous.phase:
                on_phase(status)
            previous = status
            if status.outcome is not None:
                return status
            sleep(period_s)
    finally:
        behaviour.cancel()
