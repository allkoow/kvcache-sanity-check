from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from kvcache_sanity.models import ReferenceSet, ReplayRun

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
        """Worker alias to Prometheus /metrics URL, written by the orchestrating test."""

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
