from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

from rich.console import Console
from rich.markup import escape

from kvcache_sanity.metrics import StepMetrics, start_step_metrics
from kvcache_sanity.phases import Phase, PhaseContext, ReferencePhase, ReplayPhase, RunState
from kvcache_sanity.runner import utc_now
from kvcache_sanity.state import StateDir, write_atomic

console = Console()

DEFAULT_CHECKPOINT_TIMEOUT = 300.0
POLL_INTERVAL = 1.0

_PHASE_STEP = re.compile(r"(?P<kind>reference|replay)(?::(?P<case_id>[^@]+))?(?:@(?P<alias>[A-Za-z0-9_.-]+))?")
_STEP_FORMS = "wait, reference[:<case_id>][@<alias>] or replay[:<case_id>][@<alias>]"


@dataclass(frozen=True)
class Checkpoint:
    """A pause between phases until the orchestrating test releases or aborts the run.

    The engine writes control/<name>.waiting; the test answers with control/<name>.continue
    to go on or control/<name>.abort to stop.
    """

    name: str


Step = Phase | Checkpoint


def parse_plan(
    plan: str, context: PhaseContext, iterations: int, case_ids: list[str], has_reference_set: bool = False
) -> list[Step]:
    """Steps before the evaluate phase, e.g. "wait,reference:control@W1,wait,replay:control@W4".

    reference generates references, replay sends cases under them, wait pauses at a checkpoint. Without
    :<case_id> a step covers every case; with @<alias> its requests are pinned to the worker the routing file
    maps the alias to. Replay plans start with an implicit reference unless given a saved reference set
    or an explicit reference step. A reference-only plan prepares the inputs for a later replay.

    Raises:
        ValueError: An invalid step, an empty workload or a request to replace imported references.
    """

    steps: list[Step] = []
    counts = {"reference": 0, "replay": 0, "wait": 0}

    for item in plan.split(","):
        text = item.strip()

        if text == "wait":
            counts["wait"] += 1
            steps.append(Checkpoint(f"wait-{counts['wait']}"))
            continue

        match = _PHASE_STEP.fullmatch(text)
        if not match:
            raise ValueError(f"unknown plan step {text!r}: use {_STEP_FORMS}")

        kind, case_id, alias = match["kind"], match["case_id"], match["alias"]

        if case_id is not None and case_id not in case_ids:
            raise ValueError(f"plan step {text!r}: unknown case {case_id!r}, known: {', '.join(case_ids)}")

        counts[kind] += 1
        name = f"{kind}-{counts[kind]}"

        if kind == "reference":
            steps.append(ReferencePhase(context, name, case_id, alias))
        else:
            steps.append(ReplayPhase(context, name, iterations, case_id, alias))

    if not counts["replay"] and not counts["reference"]:
        raise ValueError("the plan needs at least one reference or replay")

    if has_reference_set and counts["reference"]:
        raise ValueError("--reference-set cannot be combined with reference steps")

    if not counts["reference"] and not has_reference_set:
        steps.insert(0, ReferencePhase(context))

    return steps


def save_state(state: RunState, state_dir: StateDir) -> None:
    if state.reference_set is not None:
        state_dir.save_reference_set(state.reference_set)

    for replay in state.replays.values():
        state_dir.save_replay(replay)


def wait_for_checkpoint(checkpoint: Checkpoint, state_dir: StateDir, timeout: float) -> bool:
    """Wait until the test releases the checkpoint; False when it aborts or the timeout expires."""

    control_dir = state_dir.control_dir
    waiting = control_dir / f"{checkpoint.name}.waiting"
    release = control_dir / f"{checkpoint.name}.continue"
    abort = control_dir / f"{checkpoint.name}.abort"

    release.unlink(missing_ok=True)
    abort.unlink(missing_ok=True)

    marker = {
        "name": checkpoint.name,
        "since": utc_now(),
        "timeout": timeout,
    }
    write_atomic(waiting, json.dumps(marker))

    console.print(f"  waiting for {escape(str(release))} (or .abort), timeout {timeout:.0f} s")

    deadline = time.monotonic() + timeout

    try:
        while time.monotonic() < deadline:
            if release.exists():
                console.print("  released")
                return True

            if abort.exists():
                console.print("  [bold yellow]aborted[/]")
                return False

            time.sleep(POLL_INTERVAL)
    finally:
        waiting.unlink(missing_ok=True)

    console.print("  [bold yellow]timed out[/]")

    return False


def _start_metrics(step: Phase, state_dir: StateDir | None) -> StepMetrics | None:
    """Scrape the worker a step is pinned to before it runs; None for an unpinned step."""

    if state_dir is None or not isinstance(step, (ReferencePhase, ReplayPhase)):
        return None

    return start_step_metrics(
        step.context.metrics_endpoints_path, step.worker_alias, step.context.metrics_endpoints
    )


def run_phases(
    steps: list[Step],
    state: RunState,
    state_dir: StateDir | None = None,
    checkpoint_timeout: float = DEFAULT_CHECKPOINT_TIMEOUT,
) -> bool:
    """Run the steps in order and return whether the run was interrupted.

    Ctrl+C, SIGTERM, an aborted checkpoint or one that timed out stops the run; of the remaining
    phases only those with runs_after_interrupt still run, on what the earlier phases finished.
    With state_dir the artifacts are saved after every phase, interrupted ones included. Configured
    metrics endpoints contribute their counter growth to metrics/<name>.
    Checkpoints need state_dir: their control files live in it.
    """

    interrupted = False

    for step in steps:
        if interrupted and not (isinstance(step, Phase) and step.runs_after_interrupt):
            continue

        console.print(f"[bold cyan]{escape(step.name)}[/]")
        step_metrics = None

        try:
            if isinstance(step, Checkpoint):
                if state_dir is None:
                    raise ValueError(f"checkpoint {step.name} needs a state dir")

                interrupted = not wait_for_checkpoint(step, state_dir, checkpoint_timeout)
            else:
                step_metrics = _start_metrics(step, state_dir)
                step.run(state)
        except KeyboardInterrupt:
            interrupted = True
            console.print(f"[bold yellow]Interrupted[/] during {escape(step.name)}")
        finally:
            if state_dir and isinstance(step, Phase):
                save_state(state, state_dir)

        if step_metrics:
            try:
                step_metrics.finish(state_dir.metrics_export_path(step.name))
            except KeyboardInterrupt:
                interrupted = True
                console.print(f"[bold yellow]Interrupted[/] while scraping the metrics of {escape(step.name)}")

        console.print()

    return interrupted
