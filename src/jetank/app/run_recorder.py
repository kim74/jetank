"""
Records a run alongside it: steps, log lines, the toys in view, the servos and photos.

Layer: app

Everything is written by a thread of its own, so the disk never holds up the control loop, and a
failure to write only ends the recording, never the run.
"""

from __future__ import annotations

import logging
import queue
import threading
from typing import TYPE_CHECKING, Final

from jetank.domain.run_log import RunEvent, RunEventKind, RunRecord, RunResult, sighting_of
from jetank.errors import JetankError, StorageError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from jetank.config.recording import RunsConfig
    from jetank.domain.drop_off import DeliveryOutcome
    from jetank.domain.grasp import GraspAttempt
    from jetank.domain.servo import ServoState
    from jetank.interfaces.clock import Clock
    from jetank.interfaces.perception_feed import PerceptionFeed
    from jetank.interfaces.run_store import RunStore

logger = logging.getLogger(__name__)

_CLOSE_TIMEOUT_S: Final = 5.0


class RunRecorder(logging.Handler):
    """Context manager around one run.

    Args:
        store: Where the run is kept; not owned.
        run: The run's record at its start.
        settings_json: The settings the run uses.
        config: How often to look and to take a photo.
        clock: Times the events.
        perception: The toys in view; safe to read from the recorder's thread.
        jpeg: The newest camera frame; called on the recorder's thread.
        servos: Reads the servos; called on the caller's thread, at the start and the end.
    """

    def __init__(
        self,
        store: RunStore,
        run: RunRecord,
        settings_json: str,
        config: RunsConfig,
        clock: Clock,
        perception: PerceptionFeed,
        jpeg: Callable[[], bytes | None],
        servos: Callable[[], tuple[ServoState, ...]] = tuple,
    ) -> None:
        super().__init__(logging.INFO)
        self._store = store
        self._run = run
        self._settings_json = settings_json
        self._config = config
        self._clock = clock
        self._perception = perception
        self._jpeg = jpeg
        self._servos = servos
        self._started_s = clock.monotonic()
        self._waiting: queue.SimpleQueue[RunEvent] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._last_frame_s: float | None = None
        self._next_photo_s = self._started_s
        self._photos = 0
        self._last_step = ""
        self._attempt: GraspAttempt | None = None
        self._delivery: DeliveryOutcome | None = None
        self._thread = threading.Thread(target=self._work, name="run-recorder", daemon=True)

    @property
    def run(self) -> RunRecord:
        """The record as last written."""
        return self._run

    def show(self, line: str) -> None:
        """Print a line for the operator and keep it as a step of the run."""
        print(line)
        self._last_step = line
        self._put(RunEventKind.STEP, line)

    def grasped(self, attempt: GraspAttempt | None) -> None:
        """The run's last grasp, or ``None`` if the robot did not get to grasping."""
        self._attempt = attempt

    def delivered(self, outcome: DeliveryOutcome | None) -> None:
        """What became of the toy, or ``None`` if there was none to deliver."""
        self._delivery = outcome

    def emit(self, record: logging.LogRecord) -> None:
        """Keep a log line; called by :mod:`logging` from any thread."""
        name = record.name.removeprefix("jetank.")
        self._put(RunEventKind.LOG, f"{record.levelname} {name}: {record.getMessage()}")

    def __enter__(self) -> RunRecorder:
        try:
            self._store.start(self._run, self._settings_json)
        except StorageError as exc:
            self._give_up(exc)
            return self
        logging.getLogger("jetank").addHandler(self)
        self._read_servos()
        self._thread.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._thread.ident is None:
            return  # there is not even a folder for this run
        self._read_servos()
        logging.getLogger("jetank").removeHandler(self)
        self._stop.set()
        self._thread.join(_CLOSE_TIMEOUT_S)
        result, detail = self._ending(exc)
        attempt = self._attempt
        self._run = self._run.model_copy(
            update={
                "duration_s": self._clock.monotonic() - self._started_s,
                "result": result,
                "detail": detail,
                "grasp": None if attempt is None else attempt.outcome,
                "attempt_id": None if attempt is None else attempt.record_id,
                "delivery": self._delivery,
                "photos": self._photos,
            }
        )
        try:
            self._store.update(self._run)
        except StorageError as error:
            self._give_up(error)
        else:
            print(f'run {self._run.run_id} recorded; what you saw: jetank runs note "..."')

    def _ending(self, exc: BaseException | None) -> tuple[RunResult, str]:
        if isinstance(exc, KeyboardInterrupt):
            return RunResult.STOPPED, str(exc) or "Ctrl-C"
        if exc is not None:
            return RunResult.FAILED, f"{type(exc).__name__}: {exc}"
        if self._attempt is None and self._delivery is None:
            return RunResult.NOT_REACHED, self._last_step
        return RunResult.FINISHED, self._last_step

    def _put(self, kind: RunEventKind, text: str = "", servos: tuple[ServoState, ...] = ()) -> None:
        t_s = self._clock.monotonic() - self._started_s
        self._waiting.put(RunEvent(t_s=t_s, kind=kind, text=text, servos=servos))

    def _read_servos(self) -> None:
        try:
            self._put(RunEventKind.SERVOS, servos=self._servos())
        except JetankError as exc:
            self._put(RunEventKind.SERVOS, f"not readable: {exc}")

    def _work(self) -> None:
        try:
            while not self._stop.wait(self._config.sample_period_s):
                self._sample()
                self._write_waiting()
            self._write_waiting()
        except StorageError as exc:
            self._give_up(exc)
        except Exception as exc:  # whatever it is, the run must go on
            self._give_up(exc)

    def _sample(self) -> None:
        now = self._clock.monotonic()
        t_s = now - self._started_s
        snapshot = self._perception.snapshot()
        if snapshot.frame_s != self._last_frame_s:
            self._last_frame_s = snapshot.frame_s
            seen = tuple(sighting_of(track) for track in snapshot.seen)
            self._waiting.put(RunEvent(t_s=t_s, kind=RunEventKind.SEEN, seen=seen))
        if now < self._next_photo_s:
            return
        self._next_photo_s = now + self._config.photo_period_s
        jpeg = self._jpeg()
        name = f"{t_s:07.2f}.jpg"
        if jpeg is not None and self._store.add_photo(self._run.run_id, name, jpeg):
            self._photos += 1
            self._waiting.put(RunEvent(t_s=t_s, kind=RunEventKind.PHOTO, text=name))

    def _write_waiting(self) -> None:
        while True:
            try:
                event = self._waiting.get_nowait()
            except queue.Empty:
                return
            self._store.add(self._run.run_id, event)

    def _give_up(self, exc: Exception) -> None:
        logging.getLogger("jetank").removeHandler(self)
        logger.warning("run %s is not recorded any further: %s", self._run.run_id, exc)
