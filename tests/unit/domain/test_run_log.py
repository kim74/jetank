from __future__ import annotations

from datetime import datetime, timezone

from jetank.domain.grasp import GraspOutcome, GraspSubject
from jetank.domain.run_log import RunRecord, RunResult, summary_line

RUN = RunRecord(
    run_id="20270102-132322-123456",
    started_at=datetime(2027, 1, 2, 13, 23, 22, tzinfo=timezone.utc),
    command="grasp",
    subject=GraspSubject(animal="cow", floor="tile"),
)


def test_a_run_that_was_cut_off_says_so() -> None:
    assert "never ended" in summary_line(RUN)


def test_the_summary_tells_why_there_was_no_grasp_and_what_was_noted() -> None:
    ended = RUN.model_copy(
        update={"duration_s": 33.4, "result": RunResult.NOT_REACHED, "detail": "overshot"}
    )
    line = summary_line(ended.model_copy(update={"note": "too close"}))
    assert line == (
        '20270102-132322-123456  cow on tile    33 s  not reached: overshot  "too close"'
    )


def test_the_summary_of_a_grasp_tells_how_it_went() -> None:
    held = RUN.model_copy(
        update={"duration_s": 20, "result": RunResult.FINISHED, "grasp": GraspOutcome.HELD_THIN}
    )
    assert summary_line(held).endswith("held thin")
