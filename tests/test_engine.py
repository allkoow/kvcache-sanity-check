from __future__ import annotations

import threading
import time

import pytest

from kvcache_sanity import engine
from kvcache_sanity.cases import messages_sha256
from kvcache_sanity.engine import Checkpoint, parse_plan, run_phases
from kvcache_sanity.models import Case, ReferenceSet
from kvcache_sanity.phases import Phase, PhaseContext, ReferencePhase, ReplayPhase, RunState
from kvcache_sanity.state import StateDir
from tests.conftest import FakeClient, make_response

MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]


class _Recorder(Phase):
    def __init__(self, name: str, ran: list[str], runs_after_interrupt: bool = False) -> None:
        self.name = name
        self.ran = ran
        self.runs_after_interrupt = runs_after_interrupt

    def run(self, state: RunState) -> None:
        self.ran.append(self.name)


def _answer_checkpoint(state_dir: StateDir, name: str, answer: str) -> threading.Thread:
    def answer_when_waiting():
        waiting = state_dir.control_dir / f"{name}.waiting"

        while not waiting.exists():
            time.sleep(0.01)

        (state_dir.control_dir / f"{name}.{answer}").touch()

    thread = threading.Thread(target=answer_when_waiting)
    thread.start()

    return thread


def _steps(ran: list[str]) -> list:
    return [
        _Recorder("before", ran),
        Checkpoint("wait-1"),
        _Recorder("after", ran),
        _Recorder("evaluate", ran, runs_after_interrupt=True),
    ]


def _context(client: FakeClient) -> PhaseContext:
    return PhaseContext(
        target_client=client,
        model="model",
        max_tokens=64,
        temperature=0.1,
        reference_retries=0,
    )


def _case(case_id: str) -> Case:
    return Case(
        case_id=case_id,
        scenario_id=case_id,
        question="q",
        messages=MESSAGES,
        messages_sha256=messages_sha256(MESSAGES),
    )


def test_plan_starts_with_a_reference_only_when_it_has_none():
    context = _context(FakeClient(lambda kwargs: None))

    implicit = parse_plan("replay, wait ,replay", context, 2, ["control"])
    explicit = parse_plan("wait,reference:control@W1,wait,replay:control@W4", context, 2, ["control"])

    reference, replay = explicit[1], explicit[3]

    assert [step.name for step in implicit] == ["reference", "replay-1", "wait-1", "replay-2"]
    assert (implicit[0].case_id, implicit[0].worker_alias) == (None, None)
    assert [step.name for step in explicit] == ["wait-1", "reference-1", "wait-2", "replay-1"]
    assert isinstance(reference, ReferencePhase)
    assert (reference.case_id, reference.worker_alias) == ("control", "W1")
    assert isinstance(replay, ReplayPhase)
    assert (replay.case_id, replay.worker_alias, replay.iterations) == ("control", "W4", 2)


@pytest.mark.parametrize("plan", ["replay,sleep", "replay:missing", "reference:control"])
def test_invalid_plan_is_rejected(plan):
    with pytest.raises(ValueError):
        parse_plan(plan, _context(FakeClient(lambda kwargs: None)), 2, ["control"])


def test_reference_step_mid_plan_feeds_the_replay_of_its_case(tmp_path):
    client = FakeClient(lambda kwargs: make_response("answer"))
    state = RunState(cases=[_case("control"), _case("new")])
    state_dir = StateDir(tmp_path)
    plan = "reference:control,replay:control,reference:new,replay:new"

    run_phases(parse_plan(plan, _context(client), 1, ["control", "new"]), state, state_dir)

    references = state.reference_records()
    saved = ReferenceSet.model_validate_json(state_dir.reference_set_path.read_text())

    assert len(client.calls) == 4
    assert references["new"].prefix != references["control"].prefix
    assert [attempt.prefix for attempt in state.replays["replay-2"].attempts] == [references["new"].prefix]
    assert [record.case.case_id for record in saved.records] == ["control", "new"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("continue", ["before", "after", "evaluate"]),
        ("abort", ["before", "evaluate"]),
    ],
)
def test_checkpoint_is_released_or_aborted_by_its_control_file(tmp_path, monkeypatch, answer, expected):
    monkeypatch.setattr(engine, "POLL_INTERVAL", 0.01)
    state_dir = StateDir(tmp_path)
    ran: list[str] = []

    thread = _answer_checkpoint(state_dir, "wait-1", answer)
    interrupted = run_phases(_steps(ran), RunState(cases=[]), state_dir, checkpoint_timeout=10)
    thread.join()

    assert ran == expected
    assert interrupted == (answer == "abort")
    assert not (state_dir.control_dir / "wait-1.waiting").exists()


def test_checkpoint_timeout_stops_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "POLL_INTERVAL", 0.01)
    ran: list[str] = []

    interrupted = run_phases(_steps(ran), RunState(cases=[]), StateDir(tmp_path), checkpoint_timeout=0.05)

    assert interrupted
    assert ran == ["before", "evaluate"]
