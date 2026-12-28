from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from kvcache_sanity import main
from tests.conftest import SCENARIO_YAML, FakeClient, make_response

ARGS = ["--target-url", "http://server", "--model", "model"]


def _reference(tmp_path: Path, client: FakeClient, monkeypatch: pytest.MonkeyPatch):
    scenario = tmp_path / "scenarios.yaml"
    scenario.write_text(SCENARIO_YAML + "    evaluation: exact\n    key_facts: [Guido, Rossum]\n")
    monkeypatch.setattr(main, "make_client", lambda *_: client)

    return CliRunner().invoke(main.cli, [
        *ARGS, "--plan", "reference", "--scenarios-file", str(scenario),
        "--state-dir", str(tmp_path / "r1"), "--accuracy-csv", str(tmp_path / "r1.csv"),
        "--temperature", "0", "--max-tokens", "64", "--reference-retries", "0",
    ])


def _overall(path: Path) -> dict[str, str]:
    with path.open() as stream:
        return list(csv.DictReader(stream))[-1]


def test_second_invocation_replays_only_the_saved_request(tmp_path, monkeypatch):
    first = FakeClient(lambda _: make_response("Guido van Rossum", request_id="r1"))
    reference = _reference(tmp_path, first, monkeypatch)

    assert reference.exit_code == 0, reference.output
    assert len(first.calls) == 1
    assert _overall(tmp_path / "r1.csv")["Correct"] == "1"
    assert not (tmp_path / "r1/replays").exists()

    second = FakeClient(lambda _: make_response("wrong", request_id="r2"))
    monkeypatch.setattr(main, "make_client", lambda *_: second)
    replay = CliRunner().invoke(main.cli, [
        *ARGS, "--reference-set", str(tmp_path / "r1/reference_set.json"),
        "--state-dir", str(tmp_path / "r2"), "--accuracy-csv", str(tmp_path / "r2.csv"),
    ])

    assert second.calls == first.calls
    assert replay.exit_code == 1, replay.output
    assert _overall(tmp_path / "r2.csv")["Correct"] == "0"
    attempt, = json.loads((tmp_path / "r2/replays/replay-1.json").read_text())["attempts"]
    assert attempt["request_id"] == "r2"


@pytest.mark.parametrize(("answer", "finish", "column"), [
    ("Guido", "stop", "ReferenceMissingFacts"),
    ("Guido van Rossum", "length", "ReferenceIncomplete"),
])
def test_unusable_reference_fails_both_runs_without_replay(tmp_path, monkeypatch, answer, finish, column):
    client = FakeClient(lambda _: make_response(answer, finish_reason=finish))
    reference = _reference(tmp_path, client, monkeypatch)

    assert reference.exit_code == 1, reference.output
    assert _overall(tmp_path / "r1.csv")[column] == "1"

    replay = CliRunner().invoke(main.cli, [*ARGS, "--reference-set", str(tmp_path / "r1/reference_set.json")])

    assert replay.exit_code == 2, replay.output
    assert len(client.calls) == 1


def test_replay_rejects_rewarming_and_changed_messages_before_sending(tmp_path, monkeypatch):
    client = FakeClient(lambda _: make_response("Guido van Rossum"))
    assert _reference(tmp_path, client, monkeypatch).exit_code == 0
    path = tmp_path / "r1/reference_set.json"
    args = [*ARGS, "--reference-set", str(path)]
    invalid = CliRunner().invoke(main.cli, [*args, "--plan", "reference,replay"])

    assert invalid.exit_code == 2
    assert "reference steps" in invalid.output

    saved = json.loads(path.read_text())
    saved["records"][0]["case"]["messages"][-1]["content"] = "changed"
    path.write_text(json.dumps(saved))
    changed = CliRunner().invoke(main.cli, args)

    assert changed.exit_code == 2
    assert "messages changed" in changed.output
    assert len(client.calls) == 1
