from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from kvcache_sanity.cases import messages_sha256
from kvcache_sanity.evaluator import missing_key_facts
from kvcache_sanity.models import ReferenceSet, ReplayRun, ResultStatus

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")

# The umask can only be read by setting it; done once, at import, before any thread starts.
_UMASK = os.umask(0)
os.umask(_UMASK)


def write_atomic(path: Path, text: str) -> None:
    """Readers never see a partial file: a SIGKILL mid-write leaves the previous version.

    The file gets the mode a plain open() would give it: mkstemp alone leaves it 0600, readable
    only by its owner, while other users of a shared results directory need to read it.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")

    try:
        os.fchmod(fd, 0o666 & ~_UMASK)

        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(text)

        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def load_reference_set(path: Path, model: str) -> ReferenceSet:
    """Read a saved run and reject unusable references before sending any requests."""

    saved = ReferenceSet.model_validate_json(path.read_bytes())

    if saved.schema_version != 1:
        raise ValueError(f"unsupported reference schema version {saved.schema_version}")
    if saved.model != model:
        raise ValueError(f"saved model {saved.model!r} differs from --model {model!r}")
    if not saved.records:
        raise ValueError("the reference set is empty")

    seen: set[str] = set()

    for record in saved.records:
        case = record.case

        if case.case_id in seen:
            raise ValueError(f"duplicate reference for {case.case_id!r}")
        seen.add(case.case_id)

        if messages_sha256(case.messages) != case.messages_sha256:
            raise ValueError(f"messages changed for {case.case_id!r}")
        if not case.messages or case.messages[0].get("role") != "system" or any(
            not isinstance(message.get("content"), str) or not message.get("role") for message in case.messages
        ):
            raise ValueError(f"invalid conversation for {case.case_id!r}")
        if record.status != ResultStatus.PASS or not record.attempts or not record.answer.strip() or record.error:
            raise ValueError(f"no complete reference for {case.case_id!r}")

        accepted = record.attempts[-1]

        if (
            not accepted.complete or accepted.error or accepted.finish_reason != "stop"
            or not record.prefix.strip() or accepted.prefix != record.prefix or accepted.answer != record.answer
        ):
            raise ValueError(f"reference differs from the accepted attempt for {case.case_id!r}")
        if case.evaluation == "exact" and (not case.key_facts or missing_key_facts(record.answer, case.key_facts)):
            raise ValueError(f"reference misses key facts for {case.case_id!r}")

    return saved


class StateDir:
    """Where a run saves its phase artifacts and keeps its checkpoint control files."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    @property
    def reference_set_path(self) -> Path:
        return self.path / "reference_set.json"

    @property
    def replays_dir(self) -> Path:
        return self.path / "replays"

    @property
    def control_dir(self) -> Path:
        return self.path / "control"

    @property
    def routing_path(self) -> Path:
        """Worker alias to Dynamo backend_instance_id, written by the orchestrating test."""

        return self.control_dir / "routing.json"

    @property
    def metrics_endpoints_path(self) -> Path:
        """Prometheus URLs by worker alias, with optional `*` for unpinned steps."""

        return self.control_dir / "metrics_endpoints.json"

    def metrics_export_path(self, step_name: str) -> Path:
        if not _NAME_RE.fullmatch(step_name):
            raise ValueError(f"step name {step_name!r} must match {_NAME_RE.pattern}")

        return self.path / "metrics" / step_name / "server_metrics_export.json"

    def save_reference_set(self, reference_set: ReferenceSet) -> None:
        write_atomic(self.reference_set_path, reference_set.model_dump_json(indent=2))

    def replay_path(self, name: str) -> Path:
        if not _NAME_RE.fullmatch(name):
            raise ValueError(f"replay name {name!r} must match {_NAME_RE.pattern}")

        return self.replays_dir / f"{name}.json"

    def save_replay(self, replay: ReplayRun) -> None:
        write_atomic(self.replay_path(replay.name), replay.model_dump_json(indent=2))
