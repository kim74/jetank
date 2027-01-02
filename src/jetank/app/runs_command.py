"""
``jetank runs``: look at the recorded runs and add what you saw.

Layer: app
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import ValidationError

from jetank.domain.run_log import RunEventKind, RunRecord, summary_line
from jetank.drivers.run_directory import RunDirectory
from jetank.errors import JetankError

if TYPE_CHECKING:
    from jetank.config.settings import JetankSettings


def run_store(settings: JetankSettings) -> RunDirectory:
    """Where the runs are kept, as configured."""
    return RunDirectory(settings.runs.directory, settings.runs.min_free_mb)


def cmd_runs(settings: JetankSettings, action: str, text: str | None, run_id: str | None) -> int:
    """List the runs, show one step by step, or add a note to one (default: the last).

    Raises:
        JetankError: There is no such run, or the note is missing or too long.
    """
    store = run_store(settings)
    runs = store.runs()
    if action == "list":
        for run in runs:
            print(summary_line(run))
        print(f"{len(runs)} runs in {settings.runs.directory}")
        return 0
    run = _pick(runs, run_id)
    if action == "note":
        if not text:
            raise JetankError('what did you see? e.g. jetank runs note "gripped by the neck"')
        try:
            run = RunRecord.model_validate({**run.model_dump(), "note": text})
        except ValidationError as exc:
            raise JetankError(f"invalid note: {exc.errors()[0]['msg']}") from exc
        store.update(run)
    print(summary_line(run))
    if action == "show":
        for event in store.events(run.run_id):
            if event.kind in {RunEventKind.STEP, RunEventKind.LOG}:
                print(f"{event.t_s:7.2f} s  {event.text}")
    return 0


def _pick(runs: list[RunRecord], run_id: str | None) -> RunRecord:
    chosen = [run for run in runs if run_id is None or run.run_id == run_id]
    if not chosen:
        raise JetankError("there are no runs yet" if run_id is None else f"no run {run_id!r}")
    return chosen[-1]
