from __future__ import annotations

import logging
import subprocess
import time
from typing import TYPE_CHECKING

import pytest

from jetank.app import run_recorder
from jetank.app.cli import main
from jetank.app.run_recorder import RunRecorder
from jetank.app.runs_command import cmd_runs
from jetank.app.software import software_version
from jetank.config.recording import RunsConfig
from jetank.config.settings import JetankSettings
from jetank.domain.run_log import RunEvent, RunEventKind, RunRecord, RunResult
from jetank.domain.servo import ServoState
from jetank.drivers.fake import FakeClock, FakeMotorDriver
from jetank.drivers.run_directory import RunDirectory
from jetank.errors import HardwareError, JetankError, StorageError
from tests.unit.control.lying_toy_helpers import LyingToyWorld
from tests.unit.domain.test_run_log import RUN

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

CONFIG = RunsConfig(sample_period_s=0.02, photo_period_s=0.1)
SERVO = ServoState(
    servo_id=1, position=551, voltage_v=5.1, temperature_c=23, moving=False, torque_enabled=True
)


def recorder(store: RunDirectory, **parts: object) -> RunRecorder:
    clock = FakeClock(100.0)
    given: dict[str, object] = {
        "perception": LyingToyWorld(clock, FakeMotorDriver()),
        "jpeg": lambda: b"jpeg",
        "servos": lambda: (SERVO,),
        **parts,
    }
    return RunRecorder(store, RUN, "{}", CONFIG, clock, **given)  # type: ignore[arg-type]


def wait_for(condition: Callable[[], bool]) -> None:
    for _ in range(200):
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("nothing happened for 2 s")


def kinds(store: RunDirectory) -> set[RunEventKind]:
    return {event.kind for event in store.events(RUN.run_id)}


def test_steps_log_lines_toys_servos_and_photos_are_kept(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    with recorder(store) as run:
        run.show("driving")
        logging.getLogger("jetank.control.approach").warning("top %.2f", 0.5)
        wait_for(lambda: kinds(store) == set(RunEventKind))
    logging.getLogger("jetank.control.approach").warning("after the run")
    assert "driving" in capsys.readouterr().out
    events = store.events(RUN.run_id)
    texts = [event.text for event in events]
    assert "driving" in texts
    assert "WARNING control.approach: top 0.50" in texts
    assert not any("after the run" in text for text in texts)
    seen = next(event for event in events if event.kind is RunEventKind.SEEN)
    assert seen.seen[0].label == "toy_animal"
    assert seen.seen[0].body is not None
    assert [e.servos for e in events if e.kind is RunEventKind.SERVOS] == [(SERVO,)] * 2
    (ended,) = store.runs()
    assert ended.result is RunResult.NOT_REACHED
    assert ended.detail == "driving"
    assert ended.photos == 1
    assert ended.duration_s == 0.0


@pytest.mark.parametrize(
    ("error", "result", "detail"),
    [
        (KeyboardInterrupt(), RunResult.STOPPED, "Ctrl-C"),
        (HardwareError("servo 3"), RunResult.FAILED, "HardwareError: servo 3"),
    ],
)
def test_how_a_broken_off_run_ended_is_kept(
    tmp_path: Path, error: BaseException, result: RunResult, detail: str
) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    with pytest.raises(type(error)), recorder(store):
        raise error
    (ended,) = store.runs()
    assert (ended.result, ended.detail) == (result, detail)


class FullDisk(RunDirectory):
    """Breaks after the run has started."""

    def add(self, run_id: str, event: RunEvent) -> None:
        raise StorageError("disk full")


def test_a_full_disk_does_not_stop_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = FullDisk(tmp_path, min_free_mb=0)
    with recorder(store) as run:
        wait_for(lambda: "not recorded any further" in caplog.text)
        run.show("still going")
    (ended,) = store.runs()
    assert ended.result is RunResult.NOT_REACHED


def test_without_a_folder_the_run_goes_on_unrecorded(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "runs").write_text("a file")
    with recorder(RunDirectory(tmp_path / "runs", min_free_mb=0)) as run:
        run.show("going")
    assert "not recorded" in caplog.text


def test_an_error_in_the_recorder_does_not_stop_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def broken() -> bytes:
        raise ValueError("no picture")

    with recorder(RunDirectory(tmp_path, min_free_mb=0), jpeg=broken):
        wait_for(lambda: "no picture" in caplog.text)


def test_servos_that_do_not_answer_are_noted(tmp_path: Path) -> None:
    def silent() -> tuple[ServoState, ...]:
        raise HardwareError("no answer")

    store = RunDirectory(tmp_path, min_free_mb=0)
    with recorder(store, servos=silent):
        pass
    assert any("no answer" in event.text for event in store.events(RUN.run_id))


def settings(tmp_path: Path) -> JetankSettings:
    return JetankSettings.model_validate({"runs": {"directory": str(tmp_path)}})


def test_runs_are_listed_shown_and_noted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = RunDirectory(tmp_path, min_free_mb=0)
    store.start(RUN, "{}")
    store.add(RUN.run_id, RunEvent(t_s=2.5, kind=RunEventKind.STEP, text="driving"))
    store.add(RUN.run_id, RunEvent(t_s=2.6, kind=RunEventKind.SEEN))
    assert cmd_runs(settings(tmp_path), "list", None, None) == 0
    assert "1 runs" in capsys.readouterr().out
    cmd_runs(settings(tmp_path), "note", "gripped by the neck", RUN.run_id)
    assert store.runs()[0].note == "gripped by the neck"
    capsys.readouterr()
    cmd_runs(settings(tmp_path), "show", None, None)
    out = capsys.readouterr().out.splitlines()
    assert "gripped by the neck" in out[0]
    assert out[1:] == ["   2.50 s  driving"]


def test_wrong_runs_and_notes_are_refused(tmp_path: Path) -> None:
    with pytest.raises(JetankError, match="no runs yet"):
        cmd_runs(settings(tmp_path), "show", None, None)
    RunDirectory(tmp_path, min_free_mb=0).start(RUN, "{}")
    with pytest.raises(JetankError, match="no run 'x'"):
        cmd_runs(settings(tmp_path), "show", None, "x")
    with pytest.raises(JetankError, match="what did you see"):
        cmd_runs(settings(tmp_path), "note", None, None)
    with pytest.raises(JetankError, match="invalid note"):
        cmd_runs(settings(tmp_path), "note", "x" * 1001, None)


def test_the_command_line_lists_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("JETANK_RUNS__DIRECTORY", str(tmp_path))
    assert main(["runs", "list"]) == 0
    assert "0 runs" in capsys.readouterr().out


def test_the_software_version_is_the_commit_and_tells_changes_of_the_package(
    tmp_path: Path,
) -> None:
    assert software_version(tmp_path) == "unknown"
    package = tmp_path / "src"
    package.mkdir()
    (package / "code.py").write_text("a = 1")
    who = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    for arguments in (["init", "-q"], ["add", "."], [*who, "commit", "-q", "-m", "first"]):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True)
    commit = software_version(package)
    assert 4 <= len(commit) <= 40
    (tmp_path / "README.md").write_text("notes")
    assert software_version(package) == commit
    (package / "code.py").write_text("a = 2")
    assert software_version(package) == f"{commit}-modified"


def test_a_recorder_that_hangs_does_not_hold_up_the_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run_recorder, "_CLOSE_TIMEOUT_S", 0.05)

    def slow() -> bytes:
        time.sleep(0.5)
        return b"jpeg"

    store = RunDirectory(tmp_path, min_free_mb=0)
    started = time.monotonic()
    with recorder(store, jpeg=slow):
        time.sleep(0.05)
    assert time.monotonic() - started < 0.4
    assert isinstance(store.runs()[0], RunRecord)
