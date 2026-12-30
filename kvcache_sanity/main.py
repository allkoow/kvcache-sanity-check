from __future__ import annotations

import signal
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import click
import yaml
from openai import OpenAI
from rich.console import Console

from kvcache_sanity.corpus import load_documents
from kvcache_sanity.evaluator import (
    DEFAULT_JUDGE_MAX_TOKENS,
    DEFAULT_JUDGE_RETRIES,
    DEFAULT_PROMPT,
    PROMPT_NAMES,
    JudgeConfig,
    evaluate_answers,
    verdict_status,
)
from kvcache_sanity.logger import RunLogger
from kvcache_sanity.models import (
    Case,
    Document,
    EvaluationResult,
    EvaluationTrace,
    ReferenceSet,
    ResultStatus,
    RunResult,
    Scenario,
    ScenarioPair,
    TestResult,
)
from kvcache_sanity.runner import (
    DEFAULT_REFERENCE_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    describe_generation,
    get_reference_pair_answer,
    is_complete,
    make_client,
    prepare_reference,
    run_sequential_pair,
)
from kvcache_sanity.scenarios import find_named_scenarios, load_scenarios
from kvcache_sanity import report
from kvcache_sanity.cases import build_cases
from kvcache_sanity.engine import DEFAULT_CHECKPOINT_TIMEOUT, Checkpoint, parse_plan, run_phases
from kvcache_sanity.phases import EvaluatePhase, PhaseContext, ReferencePhase, ReplayPhase, RunState, reference_result
from kvcache_sanity.state import StateDir, load_reference_set

console = Console()

_CONFIG_SEARCH_PATHS = [
    Path("kvcache-check.yaml"),
    Path.home() / ".config" / "kvcache-check" / "config.yaml",
]


def _load_config(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    # Normalise keys: YAML may use dashes or underscores; Click wants underscores.
    return {k.replace("-", "_"): v for k, v in data.items()}


def _find_config(explicit: str | None) -> dict:
    if explicit:
        p = Path(explicit)
        if p.exists():
            return _load_config(p)
        raise click.BadParameter(f"Config file not found: {explicit}", param_hint="--config")
    for p in _CONFIG_SEARCH_PATHS:
        if p.exists():
            return _load_config(p)
    return {}


class _ConfigFileCommand(click.Command):
    """Command subclass that injects a YAML config file as Click's default_map."""

    def make_context(self, info_name, args, **kwargs):
        # Peek at args to find --config value before Click processes anything.
        config_path: str | None = None
        for i, arg in enumerate(args):
            if arg in ("--config", "-c") and i + 1 < len(args):
                config_path = args[i + 1]
                break
            if arg.startswith("--config="):
                config_path = arg.split("=", 1)[1]
                break
        try:
            config = _find_config(config_path)
        except click.BadParameter as exc:
            raise exc
        if config:
            kwargs.setdefault("default_map", {}).update(config)
        return super().make_context(info_name, args, **kwargs)


@dataclass(frozen=True)
class RunContext:
    """Settings and sinks shared by every scenario of a run."""

    documents: dict[str, Document]
    target_client: OpenAI
    model: str
    judge: JudgeConfig
    max_tokens: int
    iterations: int
    reference_retries: int
    all_results: list[TestResult]
    run_logger: RunLogger | None
    verbose: bool
    accuracy_csv: Path | None = None

    def record(self, result: TestResult) -> None:
        """Keep a finished result; the CSV is rewritten so an interrupted run still leaves one."""

        self.all_results.append(result)

        if self.accuracy_csv:
            report.write_accuracy_csv(self.all_results, self.accuracy_csv)


@dataclass(frozen=True)
class ReferenceRun:
    """Every reference attempt for one evaluated question, or the error that stopped them."""

    attempts: list[RunResult] = field(default_factory=list)
    error: str | None = None

    @property
    def run(self) -> RunResult:
        """The reference to compare against; incomplete when every attempt failed."""
        return self.attempts[-1] if self.attempts else RunResult(answer="")


def _pair_label(pairs: list[ScenarioPair], pair_index: int) -> str:
    return f"pair {pair_index + 1}/{len(pairs)} (doc={pairs[pair_index].doc_id})"


def _run_reference(
    context: RunContext,
    scenario: Scenario,
    temperature: float,
    prefix: str,
    pair_index: int,
) -> ReferenceRun:
    """Prepare the reference for one pair of a sequential_pairs scenario."""

    label = f"scenario={scenario.id}, {_pair_label(scenario.pairs, pair_index)}"

    def generate(attempt_prefix: str) -> RunResult:
        return get_reference_pair_answer(
            scenario.pairs, context.documents, context.target_client, context.model, pair_index,
            max_tokens=context.max_tokens, prefix=attempt_prefix, temperature=temperature,
        )

    try:
        attempts = prepare_reference(generate, prefix, retries=context.reference_retries, label=label)
    except Exception as exc:
        return ReferenceRun(error=str(exc) or repr(exc))

    return ReferenceRun(attempts=attempts)


def _incomplete_target_evaluation(target_run: RunResult) -> EvaluationResult:
    reasoning = f"[target incomplete, judge skipped] {describe_generation(target_run)}"
    return EvaluationResult(score=0.0, reasoning=reasoning, passed=False)


def _raise_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def _failed_request_status(target_run: RunResult) -> ResultStatus:
    return ResultStatus.TIMEOUT if target_run.timed_out else ResultStatus.ERROR


def _incomplete_reference_evaluation(attempts: list[RunResult]) -> EvaluationResult:
    reasoning = f"[reference incomplete after {len(attempts)} attempt(s)] {describe_generation(attempts[-1])}"
    return EvaluationResult(score=0.0, reasoning=reasoning, passed=False)


def _run_sequential_pairs(context: RunContext, scenario: Scenario, temperature: float) -> None:
    pairs = scenario.pairs
    # Reference runs first with a shared UUID per scenario, warming the KV cache.
    # All target iterations reuse the same UUID so every iteration exercises the cache.
    shared_prefix = str(uuid.uuid4())

    for pair_idx in range(scenario.evaluate_from_pair, len(pairs)):
        pair = pairs[pair_idx]
        pair_label = _pair_label(pairs, pair_idx)

        reference = _run_reference(context, scenario, temperature, shared_prefix, pair_index=pair_idx)
        reference_run = reference.run
        ref_error = reference.error

        for i in range(1, context.iterations + 1):
            error = ref_error
            target_run = RunResult(answer="")
            trace = EvaluationTrace(result=EvaluationResult(score=0.0, reasoning="", passed=False))

            if ref_error:
                result = TestResult(
                    scenario_id=f"{scenario.id}[{pair_label}]",
                    iteration=i, question=pair.question,
                    target_answer="", reference_answer="",
                    evaluation=EvaluationResult(score=0.0, reasoning=ref_error, passed=False),
                    status=ResultStatus.ERROR,
                    error=ref_error,
                )
            elif not is_complete(reference_run):
                trace = EvaluationTrace(result=_incomplete_reference_evaluation(reference.attempts))
                result = TestResult(
                    scenario_id=f"{scenario.id}[{pair_label}]",
                    iteration=i, question=pair.question,
                    target_answer="", reference_answer=reference_run.answer,
                    evaluation=trace.result,
                    status=ResultStatus.REFERENCE_INCOMPLETE,
                )
            else:
                try:
                    target_run = run_sequential_pair(
                        pairs, context.documents, context.target_client, context.model, pair_idx,
                        unique_prefix=reference_run.unique_prefix, max_tokens=context.max_tokens,
                        temperature=temperature, empty_retries=0,
                    )
                    if target_run.error:
                        error = target_run.error
                        trace = EvaluationTrace(result=EvaluationResult(score=0.0, reasoning=error, passed=False))
                        status = _failed_request_status(target_run)
                    elif is_complete(target_run):
                        trace = evaluate_answers(pair.question, target_run.answer, reference_run.answer, context.judge)
                        status = verdict_status(trace)
                    else:
                        trace = EvaluationTrace(result=_incomplete_target_evaluation(target_run))
                        status = ResultStatus.TARGET_INCOMPLETE
                    result = TestResult(
                        scenario_id=f"{scenario.id}[{pair_label}]",
                        iteration=i, question=pair.question,
                        target_answer=target_run.answer, reference_answer=reference_run.answer,
                        evaluation=trace.result,
                        status=status,
                        error=target_run.error,
                        target_request_id=target_run.request_id,
                        target_truncation=target_run.truncation,
                    )
                except Exception as exc:
                    error = str(exc)
                    result = TestResult(
                        scenario_id=f"{scenario.id}[{pair_label}]",
                        iteration=i, question=pair.question,
                        target_answer=target_run.answer, reference_answer=reference_run.answer,
                        evaluation=EvaluationResult(score=0.0, reasoning=str(exc), passed=False),
                        status=ResultStatus.ERROR,
                        error=error,
                    )

            context.record(result)
            report.print_result(result, verbose=context.verbose)
            if context.run_logger:
                context.run_logger.log(scenario=scenario, iteration=i,
                                       target=target_run, reference=reference_run, trace=trace, error=error,
                                       temperature=temperature, status=result.status,
                                       reference_attempts=reference.attempts)


def _read_replay_input(path: Path, model: str) -> ReferenceSet:
    try:
        saved = load_reference_set(path, model)
    except (OSError, ValueError) as exc:
        raise click.BadParameter(str(exc), param_hint="--reference-set") from exc

    ctx = click.get_current_context()

    for name, value in (("temperature", saved.temperature), ("max_tokens", saved.max_tokens)):
        if ctx.get_parameter_source(name) != click.core.ParameterSource.DEFAULT and ctx.params[name] != value:
            raise click.UsageError(f"--{name.replace('_', '-')} differs from the saved value {value}")

    return saved


def _load_cases(
    scenarios_file: str | Path | None, corpus_dir: str | None, saved: ReferenceSet | None
) -> tuple[dict[str, Document], list[Scenario], list[Case]]:
    """Use saved conversations directly and check any explicitly supplied inputs against them."""

    if saved is not None and not scenarios_file and not corpus_dir:
        return {}, [], [record.case for record in saved.records]

    documents = load_documents(Path(corpus_dir) if corpus_dir else None)
    scenarios = load_scenarios(scenarios_file)
    cases = build_cases(scenarios, documents)

    if saved is None:
        return documents, scenarios, cases

    current = {case.case_id: case for case in cases}

    for record in saved.records:
        if current.get(record.case.case_id) != record.case:
            raise click.UsageError(f"case {record.case.case_id!r} differs from --reference-set")

    return documents, scenarios, [record.case for record in saved.records]


@click.command(cls=_ConfigFileCommand)
@click.option("--config", "-c", default=None, is_eager=True, expose_value=False,
              type=click.Path(), metavar="PATH",
              help="YAML config file. Defaults: ./kvcache-check.yaml, "
                   "~/.config/kvcache-check/config.yaml.")
@click.option("--target-url", required=True,
              help="Base URL of the target inference server (OpenAI-compatible, e.g. http://localhost:8000).")
@click.option("--model", required=True,
              help="Model name as registered on the server.")
@click.option("--api-key", default="EMPTY", show_default=True,
              help="API key for the target server. Use 'EMPTY' for local servers that don't check it.")
@click.option("--judge-url", default=None,
              help="Optional separate endpoint for the LLM-as-judge evaluation call. "
                   "Defaults to --target-url (evaluation still uses a unique prefix to bust the cache).")
@click.option("--judge-model", default=None,
              help="Model name for the judge. Defaults to --model.")
@click.option("--judge-api-key", default="EMPTY", show_default=True,
              help="API key for the judge endpoint.")
@click.option("--temperature", default=0.1, show_default=True, type=float,
              help="Sampling temperature for scenario runs (0.0 = deterministic). "
                   "Per-scenario YAML 'temperature' field overrides this.")
@click.option("--judge-temperature", default=0.0, show_default=True, type=float,
              help="Sampling temperature for the LLM-as-judge evaluation call.")
@click.option("--judge-max-tokens", default=DEFAULT_JUDGE_MAX_TOKENS, show_default=True, type=int,
              help="Max tokens for the judge response. Reasoning models spend part of it before the JSON verdict.")
@click.option("--judge-retries", default=DEFAULT_JUDGE_RETRIES, show_default=True, type=click.IntRange(min=0),
              help="Extra judge calls when a response carries no valid verdict (empty, truncated, not JSON or "
                   "wrong schema). A valid verdict, including FAIL, is never retried; when all attempts fail the "
                   "case is JUDGE_ERROR.")
@click.option("--judge-structured/--no-judge-structured", default=True, show_default=True,
              help="Constrain the judge response to a JSON schema (OpenAI 'response_format', guided "
                   "decoding on vLLM). Use --no-judge-structured for servers that reject it.")
@click.option(
    "--request-timeout",
    default=DEFAULT_REQUEST_TIMEOUT,
    show_default=True,
    type=float,
    help="Seconds a single request may take. Requests are never retried by the HTTP client, "
         "so a failed request is reported as ERROR or TIMEOUT.",
)
@click.option("--reference-retries", default=DEFAULT_REFERENCE_RETRIES, show_default=True,
              type=click.IntRange(min=0),
              help="Extra reference generations, each under a fresh cache-busting prefix, when the reference "
                   "is truncated or empty. Target answers are never retried.")
@click.option("--iterations", default=1, show_default=True, type=click.IntRange(min=1),
              help="Number of times to run each scenario. "
                   "Multiple iterations help catch flaky caching failures.")
@click.option("--threshold", default=0.7, show_default=True, type=float,
              help="Minimum similarity score (0.0–1.0) to count as PASS.")
@click.option("--scenarios", "scenarios_name", default=None, metavar="NAME",
              help="Named scenario set, e.g. '32k' — resolved against the user scenarios dir "
                   "then the bundled presets/default.yaml (user wins on a name collision). "
                   "Mutually exclusive with --scenarios-file.")
@click.option("--scenarios-file", default=None, type=click.Path(exists=True),
              help="Path to a YAML file with test scenarios, used exclusively. Without this or "
                   "--scenarios, loads the bundled default.yaml merged with any *.yaml files in "
                   "the user scenarios dir (see paths.user_data_dir(); user scenarios win on a "
                   "matching id).")
@click.option("--corpus-dir", default=None, type=click.Path(exists=True),
              help="Directory of .txt document files, used exclusively. Without this, loads the "
                   "bundled corpus merged with the user corpus dir (see paths.user_data_dir(); "
                   "user documents win on a matching doc_id).")
@click.option("--max-tokens", default=1024, show_default=True, type=int,
              help="Max tokens for model answer responses.")
@click.option("--judge-prompt", default=DEFAULT_PROMPT, show_default=True,
              type=click.Choice(PROMPT_NAMES),
              help="Judge prompt style: 'strict' scores fine-grained consistency; "
                   "'topic' only catches wrong-document answers.")
@click.option("--log-file", default=None, type=click.Path(), metavar="PATH",
              help="Append full run traces (JSON Lines) to this file for later review with kvcache-logs.")
@click.option("--accuracy-csv", default=None, type=click.Path(), metavar="PATH",
              help="Write a CloudAI-compatible accuracy CSV (Task,Correct,Total,Accuracy,Invalid,"
                   "ReferenceIncomplete,TargetIncomplete,JudgeError,TargetLoop,Error,Timeout,"
                   "ReferenceMissingFacts with an OVERALL row) to PATH. "
                   "Per-scenario pass/fail is aggregated into a 0.0-1.0 fraction; Invalid and TargetIncomplete "
                   "iterations count in Total; TargetLoop is the subset of TargetIncomplete cut while repeating. "
                   "The file is written regardless of the exit code.")
@click.option(
    "--state-dir",
    default=None,
    type=click.Path(file_okay=False),
    metavar="DIR",
    help="Save the reference set and every replay (JSON) to DIR after each phase. "
         "Checkpoint control files, the worker routing file and the optional metrics_endpoints.json "
         "(worker alias to one or more Prometheus URLs, '*' for unpinned steps) live in DIR/control. "
         "Counter deltas are written to DIR/metrics/<step>/server_metrics_export.json.",
)
@click.option(
    "--metrics-endpoint",
    "metrics_endpoints",
    multiple=True,
    metavar="URL",
    help="Prometheus /metrics URL to scrape around every unpinned reference and replay step; repeat for "
         "several, e.g. the vLLM worker and the LMCache MP server. Takes precedence over the '*' entry of "
         "metrics_endpoints.json. Needs --state-dir, where the counter deltas are written.",
)
@click.option(
    "--reference-set",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    metavar="FILE",
    help="Replay a saved reference_set.json with its original messages, prefixes and generation settings. "
         "Only replay and wait steps are allowed. The model must match the saved run.",
)
@click.option(
    "--plan",
    default="replay",
    show_default=True,
    help="Steps before the evaluate phase, comma-separated. 'reference[:CASE][@ALIAS]' generates the reference "
         "of CASE (default: every case) under a fresh cache-busting prefix; references accumulate, a later one "
         "replaces the earlier one of its case. 'replay[:CASE][@ALIAS]' sends CASE (default: every case) "
         "--iterations times under its latest reference prefix. 'wait' pauses at a checkpoint. A plan without "
         "a reference step starts with one for every case unless --reference-set is given. "
         "Use 'reference' with --state-dir to save references without replaying. "
         "Steps are named reference-N, replay-N and wait-N in "
         "plan order. At a checkpoint the run writes DIR/control/wait-N.waiting and goes on once wait-N.continue "
         "appears; wait-N.abort or the timeout skips the remaining steps, evaluates what came in and fails the "
         "run. @ALIAS pins every request of the step to a Dynamo worker: its backend_instance_id is read from "
         "DIR/control/routing.json, a JSON object like {\"W1\": 7587889..., \"W4\": ...}, when the step starts. "
         "A missing alias fails the step's cases without sending them; a response not served by the pinned "
         "worker is ERROR. Example: 'wait,reference:control@W1,wait,replay:control@W4,wait,reference:new@W1,"
         "wait,replay:new@W4,wait,replay:control@W4,wait'.",
)
@click.option(
    "--checkpoint-timeout",
    default=DEFAULT_CHECKPOINT_TIMEOUT,
    show_default=True,
    type=click.FloatRange(min=0),
    help="Seconds to wait at a checkpoint before giving up on it.",
)
@click.option("--verbose", "-v", is_flag=True,
              help="Print target and reference answers for every test, not just failures.")
def cli(
    target_url, model, api_key,
    judge_url, judge_model, judge_api_key,
    temperature, judge_temperature, judge_max_tokens, judge_retries, judge_structured, request_timeout,
    reference_retries, iterations, threshold, scenarios_name, scenarios_file, corpus_dir,
    max_tokens, judge_prompt, log_file, accuracy_csv, state_dir, metrics_endpoints, reference_set, plan,
    checkpoint_timeout, verbose,
):
    """Sanity-check LLM output correctness when using offloaded KV cache.

    Builds multi-turn conversations that load several documents into context,
    then asks questions whose answers require recalling specific earlier documents
    (the most likely victims of KV block eviction). Compares the server's answer
    against a reference obtained by forcing a full recompute via a unique cache-busting
    prefix injected into the system message.
    """
    if scenarios_name and scenarios_file:
        raise click.UsageError("--scenarios and --scenarios-file are mutually exclusive.")
    if metrics_endpoints and not state_dir:
        raise click.UsageError("--metrics-endpoint needs --state-dir: the counter deltas are written there.")

    if scenarios_name:
        try:
            scenarios_file = find_named_scenarios(scenarios_name)
        except FileNotFoundError as exc:
            raise click.BadParameter(str(exc), param_hint="--scenarios")

    saved = _read_replay_input(reference_set, model) if reference_set is not None else None

    if saved is not None:
        temperature, max_tokens = saved.temperature, saved.max_tokens

    documents, scenarios, cases = _load_cases(scenarios_file, corpus_dir, saved)

    # Normalise base URLs — strip trailing slash
    target_base = target_url.rstrip("/")
    target_client = make_client(target_base, api_key, request_timeout)

    judge_client = target_client

    if judge_url:
        judge_client = make_client(judge_url, judge_api_key, request_timeout)

    judge = JudgeConfig(
        client=judge_client,
        model=judge_model or model,
        prompt=judge_prompt,
        temperature=judge_temperature,
        max_tokens=judge_max_tokens,
        retries=judge_retries,
        structured=judge_structured,
        threshold=threshold,
    )

    run_logger = RunLogger(Path(log_file)) if log_file else None

    console.print("[bold]KV Cache Sanity Check[/]")
    console.print(f"Target : {target_base}  model={model}")
    scenario_count = len(cases) if saved is not None else len(scenarios)
    console.print(f"Scenarios: {scenario_count}  iterations: {iterations}  threshold: {threshold}")
    console.print(f"Temperature: {temperature}  Judge temperature: {judge_temperature}")
    console.print(f"Judge max tokens: {judge_max_tokens}  Judge retries: {judge_retries}  "
                  f"Reference retries: {reference_retries}")
    if run_logger:
        console.print(f"Logging to: {log_file}")
    console.print()

    all_results: list[TestResult] = []
    context = RunContext(
        documents=documents,
        target_client=target_client,
        model=model,
        judge=judge,
        max_tokens=max_tokens,
        iterations=iterations,
        reference_retries=reference_retries,
        all_results=all_results,
        run_logger=run_logger,
        verbose=verbose,
        accuracy_csv=Path(accuracy_csv) if accuracy_csv else None,
    )

    run_state_dir = StateDir(Path(state_dir)) if state_dir else None
    phase_context = PhaseContext(
        target_client=target_client,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        reference_retries=reference_retries,
        routing_path=run_state_dir.routing_path if run_state_dir else None,
        metrics_endpoints_path=run_state_dir.metrics_endpoints_path if run_state_dir else None,
        metrics_endpoints=metrics_endpoints,
    )

    try:
        plan_steps = parse_plan(
            plan, phase_context, iterations, [case.case_id for case in cases], has_reference_set=saved is not None
        )
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--plan")

    reference_only = not any(isinstance(step, ReplayPhase) for step in plan_steps)

    if reference_only and not state_dir:
        raise click.UsageError("a reference-only plan needs --state-dir to save reference_set.json")
    if not state_dir and any(isinstance(step, Checkpoint) for step in plan_steps):
        raise click.UsageError("a plan with wait steps needs --state-dir: checkpoint control files live there.")

    pinned = [step for step in plan_steps if isinstance(step, (ReferencePhase, ReplayPhase)) and step.worker_alias]
    if not state_dir and pinned:
        raise click.UsageError(
            "a plan with @<alias> steps needs --state-dir: the routing file is DIR/control/routing.json."
        )

    # FIXME: the phases write no --log-file traces yet; only sequential_pairs scenarios are logged.
    if not reference_only:
        plan_steps.append(EvaluatePhase(judge, on_result=context.record, verbose=verbose))

    state = RunState(cases=cases, reference_set=saved)
    # Sequential pairs generate their own references outside the phase plan.
    pair_scenarios = []

    if not reference_only and saved is None:
        pair_scenarios = [scenario for scenario in scenarios if scenario.mode == "sequential_pairs"]

    # CloudAI and Slurm stop a job with SIGTERM; handled like Ctrl+C so finished results are kept.
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_interrupt)
    interrupted = False

    try:
        if state.cases:
            interrupted = run_phases(
                plan_steps,
                state,
                run_state_dir,
                checkpoint_timeout,
            )

        if reference_only:
            for record in state.reference_records().values():
                result = reference_result(record)
                context.record(result)
                report.print_result(result, verbose=verbose)

        for scenario in pair_scenarios:
            if interrupted:
                break

            console.print(f"[bold cyan]{scenario.id}[/] — {scenario.description}")

            effective_temp = scenario.temperature if scenario.temperature is not None else temperature
            _run_sequential_pairs(context, scenario, effective_temp)

            console.print()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)

    if interrupted:
        console.print(f"\n[bold yellow]Interrupted[/] after {len(all_results)} result(s); the run counts as failed.")

    report.print_summary(all_results)

    if accuracy_csv:
        report.write_accuracy_csv(all_results, Path(accuracy_csv))
        console.print(f"Accuracy CSV written to: {accuracy_csv}")

    if interrupted or report.run_failed(all_results):
        sys.exit(1)


if __name__ == "__main__":
    cli()
