from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from openai import OpenAI
from rich.console import Console
from rich.markup import escape

from kvcache_sanity import report
from kvcache_sanity.evaluator import (
    JudgeConfig,
    evaluate_answers,
    match_key_facts,
    missing_key_facts,
    verdict_status,
)
from kvcache_sanity.logger import reference_attempt_log
from kvcache_sanity.models import (
    Case,
    EvaluationResult,
    ReferenceRecord,
    ReferenceSet,
    ReplayAttempt,
    ReplayRun,
    ResultStatus,
    RunResult,
    TestResult,
)
from kvcache_sanity.routing import Route, read_route, routing_error
from kvcache_sanity.runner import (
    _call_api,
    describe_generation,
    inject_prefix,
    is_complete,
    prepare_reference,
    utc_now,
)

console = Console()


@dataclass(frozen=True)
class PhaseContext:
    """Target server settings shared by the phases that send the evaluated conversations.

    routing_path is the routing file that maps the worker aliases of plan steps to Dynamo instance ids,
    metrics_endpoints_path the one that maps them to the Prometheus /metrics URL of the worker.
    metrics_endpoints are the /metrics URLs of unpinned steps given on the command line; they take
    precedence over the `*` entry of that file.
    """

    target_client: OpenAI
    model: str
    max_tokens: int
    temperature: float
    reference_retries: int
    routing_path: Path | None = None
    metrics_endpoints_path: Path | None = None
    metrics_endpoints: tuple[str, ...] = ()


@dataclass
class RunState:
    """Artifacts of one run, passed from phase to phase."""

    cases: list[Case]
    reference_set: ReferenceSet | None = None
    replays: dict[str, ReplayRun] = field(default_factory=dict)
    results: list[TestResult] = field(default_factory=list)

    def require_reference_set(self) -> ReferenceSet:
        if self.reference_set is None:
            raise ValueError("no reference set: run the reference phase first")

        return self.reference_set

    def reference_records(self) -> dict[str, ReferenceRecord]:
        """The latest reference record of every case referenced so far, by case id."""

        if self.reference_set is None:
            return {}

        return {record.case.case_id: record for record in self.reference_set.records}


class Phase(ABC):
    """One step of a run: reads its inputs from the run state and stores its output there.

    A phase interrupted by Ctrl+C or SIGTERM leaves in the state what it finished so far.
    A phase with runs_after_interrupt still runs after an earlier phase was interrupted.
    """

    name: str
    runs_after_interrupt: bool = False

    @abstractmethod
    def run(self, state: RunState) -> None:
        ...


def _generation_status(run: RunResult, incomplete: ResultStatus) -> ResultStatus:
    if run.error:
        return ResultStatus.TIMEOUT if run.timed_out else ResultStatus.ERROR

    if is_complete(run):
        return ResultStatus.PASS

    return incomplete


def _resolve_route(context: PhaseContext, alias: str | None) -> tuple[Route | None, str | None]:
    """The route of a step pinned to alias, or why it cannot be pinned; (None, None) for an unpinned step."""

    if alias is None:
        return None, None

    try:
        return read_route(context.routing_path, alias), None
    except ValueError as exc:
        return None, str(exc)


def _route_fields(route: Route | None) -> dict:
    if route is None:
        return {}

    return {"worker_alias": route.alias, "backend_instance_id": route.backend_instance_id}


def _send(context: PhaseContext, case: Case, prefix: str, label: str, route: Route | None = None) -> RunResult:
    """Send the case under prefix; a pinned run the response does not prove served by its worker gets an error."""

    temperature = case.temperature if case.temperature is not None else context.temperature

    run = _call_api(
        context.target_client,
        context.model,
        inject_prefix(case.messages, prefix),
        context.max_tokens,
        label,
        temperature=temperature,
        empty_retries=0,
        extra_body=route.extra_body if route else None,
    )
    run.unique_prefix = prefix

    if route and not run.error:
        run.error = routing_error(route, run.routed_worker_id)

    return run


class ReferencePhase(Phase):
    """Generate the reference of one case or of every case under a fresh cache-busting prefix (a full prefill).

    References accumulate across reference phases: a phase adds or replaces the records of its cases and keeps
    the others, storing each record as soon as it is ready. Every selected case gets a record, failed ones
    included, so later phases see it. The accepted prefix is the one later replays reuse to read its blocks.

    With a worker alias every request is pinned to the worker the routing file maps it to, read when the phase
    starts; when the alias cannot be resolved nothing is sent and every selected case gets an ERROR record.
    """

    def __init__(
        self,
        context: PhaseContext,
        name: str = "reference",
        case_id: str | None = None,
        worker_alias: str | None = None,
    ) -> None:
        self.context = context
        self.name = name
        self.case_id = case_id
        self.worker_alias = worker_alias

    def _store(self, state: RunState, record: ReferenceRecord) -> None:
        records = state.reference_records()
        records[record.case.case_id] = record

        state.reference_set = ReferenceSet(
            created_at=state.reference_set.created_at if state.reference_set else utc_now(),
            model=self.context.model,
            temperature=self.context.temperature,
            max_tokens=self.context.max_tokens,
            records=[records[case.case_id] for case in state.cases if case.case_id in records],
        )

    def _failed_record(self, case: Case, error: str) -> ReferenceRecord:
        console.print(f"  {escape(self.name)} [bold]{escape(case.case_id)}[/]: ERROR ({escape(error)})")

        return ReferenceRecord(
            case=case,
            prefix="",
            answer="",
            status=ResultStatus.ERROR,
            error=error,
            worker_alias=self.worker_alias,
        )

    def _record(self, case: Case, route: Route | None) -> ReferenceRecord:
        label = f"{self.name}, case={case.case_id}"

        def generate(prefix: str) -> RunResult:
            return _send(self.context, case, prefix, label, route)

        attempts = prepare_reference(
            generate,
            str(uuid.uuid4()),
            retries=self.context.reference_retries,
            label=label,
        )
        accepted = attempts[-1]
        status = _generation_status(accepted, ResultStatus.REFERENCE_INCOMPLETE)

        console.print(
            f"  {escape(self.name)} [bold]{escape(case.case_id)}[/]: {status.value} "
            f"({len(attempts)} attempt(s), {escape(describe_generation(accepted))})"
        )

        return ReferenceRecord(
            case=case,
            prefix=accepted.unique_prefix or "",
            answer=accepted.answer,
            status=status,
            attempts=[reference_attempt_log(attempt, route) for attempt in attempts],
            error=accepted.error,
            routed_worker_id=accepted.routed_worker_id,
            **_route_fields(route),
        )

    def run(self, state: RunState) -> None:
        cases = [case for case in state.cases if self.case_id in (None, case.case_id)]
        route, route_error = _resolve_route(self.context, self.worker_alias)

        for case in cases:
            record = self._failed_record(case, route_error) if route_error else self._record(case, route)
            self._store(state, record)


def reference_result(record: ReferenceRecord) -> TestResult:
    """Report reference readiness without issuing a replay or a judge request."""

    case = record.case
    status = record.status
    passed = status == ResultStatus.PASS
    evaluation = EvaluationResult(
        passed=passed, score=float(passed), reasoning="complete reference" if passed else record.error or status.value
    )

    if passed and case.evaluation == "exact":
        evaluation = match_key_facts(record.answer, case.key_facts)

        if not evaluation.passed:
            status = ResultStatus.REFERENCE_MISSING_FACTS

    return TestResult(
        scenario_id=case.scenario_id,
        iteration=1,
        question=case.question,
        target_answer="",
        reference_answer=record.answer,
        evaluation=evaluation,
        status=status,
        error=record.error,
        phase="reference",
    )


class ReplayPhase(Phase):
    """Send the conversation of one case or of every case under its reference prefix, without judging the answers.

    Every request reuses the prefix of the case's latest reference, so it reads the blocks that reference stored.
    Requests go one at a time, in rounds of one request per case, one round per iteration. With a worker alias
    every request is pinned to the worker the routing file maps it to, read when the phase starts.

    A case that is not sent still gets one attempt, so no case drops out of the results: the reference status
    when its reference is incomplete, ERROR when it has no reference yet or the alias cannot be resolved.
    """

    def __init__(
        self,
        context: PhaseContext,
        name: str,
        iterations: int,
        case_id: str | None = None,
        worker_alias: str | None = None,
    ) -> None:
        self.context = context
        self.name = name
        self.iterations = iterations
        self.case_id = case_id
        self.worker_alias = worker_alias

    @staticmethod
    def _carried_attempt(record: ReferenceRecord) -> ReplayAttempt:
        return ReplayAttempt(
            case_id=record.case.case_id,
            seq=1,
            prefix=record.prefix,
            status=record.status,
            error=record.error,
        )

    def _failed_attempt(self, case_id: str, prefix: str, error: str) -> ReplayAttempt:
        console.print(f"  {escape(self.name)} [bold]{escape(case_id)}[/]: ERROR ({escape(error)})")

        return ReplayAttempt(
            case_id=case_id,
            seq=1,
            prefix=prefix,
            status=ResultStatus.ERROR,
            error=error,
            worker_alias=self.worker_alias,
        )

    def _attempt(self, record: ReferenceRecord, seq: int, route: Route | None) -> ReplayAttempt:
        case = record.case

        run = _send(self.context, case, record.prefix, f"replay={self.name}, case={case.case_id}, seq={seq}", route)
        status = _generation_status(run, ResultStatus.TARGET_INCOMPLETE)

        console.print(
            f"  {escape(self.name)} [bold]{escape(case.case_id)}[/] #{seq}: {status.value} "
            f"({escape(describe_generation(run))})"
        )

        return ReplayAttempt(
            case_id=case.case_id,
            seq=seq,
            prefix=record.prefix,
            started_at=run.started_at,
            finished_at=run.finished_at,
            status=status,
            answer=run.answer,
            finish_reason=run.finish_reason,
            completion_tokens=run.completion_tokens,
            request_id=run.request_id,
            truncation=run.truncation,
            error=run.error,
            routed_worker_id=run.routed_worker_id,
            **_route_fields(route),
        )

    def run(self, state: RunState) -> None:
        replay = ReplayRun(name=self.name, started_at=utc_now())
        state.replays[self.name] = replay

        records = state.reference_records()
        case_ids = [self.case_id] if self.case_id else [case.case_id for case in state.cases]
        route, route_error = _resolve_route(self.context, self.worker_alias)
        sendable: list[ReferenceRecord] = []

        for case_id in case_ids:
            record = records.get(case_id)

            if record is None:
                error = f"no reference for case {case_id!r} before {self.name}: add a reference step before it"
                replay.attempts.append(self._failed_attempt(case_id, "", error))
            elif record.status != ResultStatus.PASS:
                replay.attempts.append(self._carried_attempt(record))
            elif route_error:
                replay.attempts.append(self._failed_attempt(case_id, record.prefix, route_error))
            else:
                sendable.append(record)

        try:
            for seq in range(1, self.iterations + 1):
                for record in sendable:
                    replay.attempts.append(self._attempt(record, seq, route))

            replay.finished_at = utc_now()
        finally:
            order = {case_id: index for index, case_id in enumerate(case_ids)}
            replay.attempts.sort(key=lambda attempt: (order[attempt.case_id], attempt.seq))


class EvaluatePhase(Phase):
    """Evaluate every attempt of every replay against the reference of its case.

    Only PASS attempts are evaluated. Any other attempt keeps its status (a failed request,
    a truncated answer, a case without a complete reference) and is never sent to the judge.
    Results come in replay order, each tagged with its replay name as phase.

    A "judge" case compares the answer with the reference answer through the judge. An "exact"
    case passes an answer containing every key fact, without a judge call; when the reference
    itself misses some, the case is REFERENCE_MISSING_FACTS.

    It also runs after an interrupt, so the attempts that came in before it still count.
    on_result gets every result as soon as it is known, e.g. to keep the accuracy CSV current.
    """

    name = "evaluate"
    runs_after_interrupt = True

    def __init__(
        self,
        judge: JudgeConfig,
        on_result: Callable[[TestResult], None] | None = None,
        verbose: bool = False,
    ) -> None:
        self.judge = judge
        self.on_result = on_result
        self.verbose = verbose

    def run(self, state: RunState) -> None:
        cases = {case.case_id: case for case in state.cases}
        references = state.reference_records()

        for replay in state.replays.values():
            for attempt in replay.attempts:
                result = self._result(replay.name, cases[attempt.case_id], references.get(attempt.case_id), attempt)
                state.results.append(result)

                if self.on_result:
                    self.on_result(result)

    def _verdict(
        self,
        case: Case,
        record: ReferenceRecord | None,
        attempt: ReplayAttempt,
    ) -> tuple[EvaluationResult, ResultStatus]:
        """A PASS attempt was sent under a complete reference, so its record exists."""

        if attempt.status != ResultStatus.PASS:
            reasoning = attempt.error or f"[{attempt.status.value}, not evaluated]"

            return EvaluationResult(score=0.0, reasoning=reasoning, passed=False), attempt.status

        if case.evaluation == "judge":
            trace = evaluate_answers(case.question, attempt.answer, record.answer, self.judge)

            return trace.result, verdict_status(trace)

        missing = missing_key_facts(record.answer, case.key_facts)
        if missing:
            reasoning = f"[reference misses key facts: {', '.join(missing)}]"

            return EvaluationResult(score=0.0, reasoning=reasoning, passed=False), ResultStatus.REFERENCE_MISSING_FACTS

        evaluation = match_key_facts(attempt.answer, case.key_facts)

        return evaluation, ResultStatus.PASS if evaluation.passed else ResultStatus.FAIL

    def _result(self, phase: str, case: Case, record: ReferenceRecord | None, attempt: ReplayAttempt) -> TestResult:
        evaluation, status = self._verdict(case, record, attempt)

        result = TestResult(
            scenario_id=case.scenario_id,
            iteration=attempt.seq,
            question=case.question,
            target_answer=attempt.answer,
            reference_answer=record.answer if record else "",
            evaluation=evaluation,
            status=status,
            error=attempt.error,
            target_request_id=attempt.request_id,
            target_truncation=attempt.truncation,
            phase=phase,
        )

        console.print(f"  {escape(phase)} [bold]{escape(case.case_id)}[/]:", end="")
        report.print_result(result, verbose=self.verbose)

        return result
