"""
Perception measurements with the robot standing still: speed, delay and detection range.

Layer: domain

A measurement run places one toy at a known distance in front of the robot (arm in the search
pose) and analyses frames for a few seconds. Each analysed frame becomes a
:class:`MeasurementSample`; :func:`summarize` turns the samples of one run into a
:class:`MeasurementResult`. Runs at several distances give the farthest distance at which the
toy is still reliably confirmed (:func:`farthest_reliable`), which sets the search pattern,
and the toy's box position per distance, a first map from image rows to floor distance.

The delay is measured from when the capture thread received the frame to the end of the
analysis. The time the frame spent in the sensor and the GStreamer pipeline before that is
not included (OpenCV does not expose the buffer timestamps).
"""

from __future__ import annotations

import math
import statistics
from datetime import datetime  # noqa: TC003 - pydantic needs it at runtime
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from jetank.domain.detection import Track
from jetank.domain.perception import PerceptionFault

if TYPE_CHECKING:
    from collections.abc import Sequence

    from jetank.domain.perception import PerceptionSnapshot

_VALUE_OBJECT: Final = ConfigDict(frozen=True, extra="forbid")

Rate = Annotated[float, Field(ge=0.0, le=1.0)]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]

#: Default share of frames in which the toy must be confirmed for a distance to count as reliable.
DEFAULT_RELIABLE_RATE: Final = 0.9


class MeasurementSample(BaseModel):
    """What perception reported for one analysed frame of a run.

    Attributes:
        frame_s: Capture time of the frame (monotonic seconds); for a faulted step, when the
            fault was published.
        latency_s: Capture to end of analysis in seconds; ``None`` for a faulted step.
        fault: Why perception had no valid result, or ``None``.
        target: The best track with the measured label (confirmed first, then the most
            confident); ``None`` if there was none.
    """

    model_config = _VALUE_OBJECT

    frame_s: float = Field(ge=0.0)
    latency_s: float | None = Field(default=None, ge=0.0)
    fault: PerceptionFault | None = None
    target: Track | None = None

    @classmethod
    def of(cls, snapshot: PerceptionSnapshot, label: str) -> MeasurementSample:
        """The sample for one published snapshot, looking only at tracks labelled ``label``."""
        if snapshot.fault is not None or snapshot.frame_s is None:
            return cls(frame_s=snapshot.taken_s, fault=snapshot.fault)
        tracks = [track for track in snapshot.tracks if track.label == label]
        target = max(tracks, key=lambda t: (t.confirmed, t.confidence), default=None)
        return cls(frame_s=snapshot.frame_s, latency_s=snapshot.latency_s, target=target)

    @property
    def seen(self) -> bool:
        """A track with the label was there (confirmed or not)."""
        return self.target is not None

    @property
    def confirmed(self) -> bool:
        """A confirmed track with the label was there: what the behaviour would act on."""
        return self.target is not None and self.target.confirmed


class BoxPlacement(BaseModel):
    """Where the toy's box sat in the image, as medians over the frames it was seen in.

    Coordinates are normalised to the frame (0..1, origin top-left).

    Attributes:
        center_x: Horizontal centre; 0.5 is straight ahead if the camera looks straight.
        bottom_y: Lower edge, where the toy touches the floor: grows as the toy comes closer.
        height: Box height.
    """

    model_config = _VALUE_OBJECT

    center_x: Unit
    bottom_y: Unit
    height: Unit


class MemoryUsage(BaseModel):
    """How much memory the measuring process and the whole system used.

    On the Jetson the GPU shares the system RAM, and memory the model allocates through CUDA
    does not necessarily count in the process's resident set, so ``system_available_mb`` is
    the number that shows how close the robot is to running out.

    Attributes:
        process_peak_mb: Peak resident set size of the process so far, in MiB.
        system_available_mb: RAM still available to new allocations (``MemAvailable``), in
            MiB; ``None`` if it could not be read.
    """

    model_config = _VALUE_OBJECT

    process_peak_mb: float = Field(ge=0.0)
    system_available_mb: float | None = Field(default=None, ge=0.0)


class MeasurementResult(BaseModel):
    """Summary of one run: one toy at one distance.

    Attributes:
        recorded_at: When the run ended (local time with offset).
        distance_cm: Distance from the robot's front edge to the toy, as measured by hand.
        label: Detection label that was measured, e.g. ``toy_animal``.
        note: Free text from the operator (floor, light, which toy...).
        duration_s: Time from the first to the last sample.
        frames: Steps of the perception loop in the run, faulted ones included.
        faults: Steps that had no valid result (camera or model failed or stalled).
        fps: Analysed frames per second.
        latency_ms_median / latency_ms_p95 / latency_ms_max: Capture to end of analysis
            (see the module docstring); ``None`` without an analysed frame.
        seen_rate: Share of the frames with a track of ``label``.
        confirmed_rate: Share of the frames with a confirmed track of ``label``.
        first_confirmed_s: Seconds from the start of the run to the first confirmed frame.
        confidence_median: Median confidence of the toy over the frames it was seen in.
        box: Where the toy's box sat in the image; ``None`` if it was never seen.
        memory: Memory use at the end of the run; ``None`` if not recorded.
    """

    model_config = _VALUE_OBJECT

    recorded_at: AwareDatetime
    distance_cm: float = Field(ge=0.0, le=10_000.0)
    label: str = Field(min_length=1)
    note: str = ""
    duration_s: float = Field(ge=0.0)
    frames: int = Field(ge=0)
    faults: int = Field(ge=0)
    fps: float = Field(ge=0.0)
    latency_ms_median: float | None = Field(default=None, ge=0.0)
    latency_ms_p95: float | None = Field(default=None, ge=0.0)
    latency_ms_max: float | None = Field(default=None, ge=0.0)
    seen_rate: Rate
    confirmed_rate: Rate
    first_confirmed_s: float | None = Field(default=None, ge=0.0)
    confidence_median: Unit | None = None
    box: BoxPlacement | None = None
    memory: MemoryUsage | None = None

    def reliable(self, min_rate: float = DEFAULT_RELIABLE_RATE) -> bool:
        """Whether the toy was confirmed in at least ``min_rate`` of the frames."""
        return self.frames > 0 and self.confirmed_rate >= min_rate


def summarize(
    samples: Sequence[MeasurementSample],
    *,
    distance_cm: float,
    label: str,
    recorded_at: datetime,
    note: str = "",
    memory: MemoryUsage | None = None,
) -> MeasurementResult:
    """Summarise the samples of one run (in the order they were taken).

    Args:
        samples: One per step of the perception loop.
        distance_cm: Distance to the toy, measured by hand.
        label: The label the samples were taken for.
        recorded_at: When the run ended; must carry a UTC offset.
        note: Free text from the operator.
        memory: Memory use at the end of the run, if recorded.

    Raises:
        pydantic.ValidationError: A value is out of range, e.g. a negative distance.
    """
    analysed = [s for s in samples if s.fault is None]
    latencies_ms = sorted(s.latency_s * 1000 for s in analysed if s.latency_s is not None)
    seen = [s.target for s in samples if s.target is not None]
    first_confirmed = next((s for s in samples if s.confirmed), None)
    start_s = samples[0].frame_s if samples else 0.0
    duration_s = samples[-1].frame_s - start_s if samples else 0.0
    return MeasurementResult(
        recorded_at=recorded_at,
        distance_cm=distance_cm,
        label=label,
        note=note,
        duration_s=max(0.0, duration_s),
        frames=len(samples),
        faults=len(samples) - len(analysed),
        fps=_rate(analysed),
        latency_ms_median=statistics.median(latencies_ms) if latencies_ms else None,
        latency_ms_p95=nearest_rank(latencies_ms, 0.95) if latencies_ms else None,
        latency_ms_max=latencies_ms[-1] if latencies_ms else None,
        seen_rate=_share(len(seen), len(samples)),
        confirmed_rate=_share(sum(s.confirmed for s in samples), len(samples)),
        first_confirmed_s=(
            None if first_confirmed is None else max(0.0, first_confirmed.frame_s - start_s)
        ),
        confidence_median=statistics.median(t.confidence for t in seen) if seen else None,
        box=_placement(seen),
        memory=memory,
    )


def farthest_reliable(
    results: Sequence[MeasurementResult], min_rate: float = DEFAULT_RELIABLE_RATE
) -> float | None:
    """The farthest distance up to which every measured distance was reliable.

    A distance measured more than once counts as reliable only if every run there was. A gap
    (an unreliable shorter distance) ends the range, even if a farther distance happened to
    work: the search pattern must not rely on luck.

    Returns:
        The distance in cm, or ``None`` if even the nearest distance was not reliable.
    """
    by_distance: dict[float, bool] = {}
    for result in results:
        ok = result.reliable(min_rate)
        by_distance[result.distance_cm] = by_distance.get(result.distance_cm, True) and ok
    farthest: float | None = None
    for distance in sorted(by_distance):
        if not by_distance[distance]:
            break
        farthest = distance
    return farthest


def nearest_rank(sorted_values: Sequence[float], fraction: float) -> float:
    """The nearest-rank percentile of already sorted values (e.g. ``0.95`` for p95).

    Raises:
        ValueError: No values, or ``fraction`` outside ``(0, 1]``.
    """
    if not sorted_values:
        raise ValueError("no values")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    return sorted_values[math.ceil(fraction * len(sorted_values)) - 1]


def _rate(analysed: Sequence[MeasurementSample]) -> float:
    if len(analysed) < 2:
        return 0.0
    span_s = analysed[-1].frame_s - analysed[0].frame_s
    return (len(analysed) - 1) / span_s if span_s > 0 else 0.0


def _share(count: int, total: int) -> float:
    return count / total if total else 0.0


def _placement(seen: Sequence[Track]) -> BoxPlacement | None:
    if not seen:
        return None
    return BoxPlacement(
        center_x=statistics.median(t.box.center[0] for t in seen),
        bottom_y=statistics.median(t.box.y2 for t in seen),
        height=statistics.median(t.box.height for t in seen),
    )
