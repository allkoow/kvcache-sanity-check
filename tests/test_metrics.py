from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

from click.testing import CliRunner

from kvcache_sanity import main, metrics
from kvcache_sanity.cases import messages_sha256
from kvcache_sanity.engine import run_phases
from kvcache_sanity.models import Case
from kvcache_sanity.phases import PhaseContext, ReferencePhase, RunState
from kvcache_sanity.state import StateDir
from tests.conftest import FakeClient, make_response

URL = "http://worker-1:9090/metrics"
MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
CASE = Case(
    case_id="control",
    scenario_id="control",
    question="q",
    messages=MESSAGES,
    messages_sha256=messages_sha256(MESSAGES),
)

BEFORE = """\
# HELP lmcache:num_hit_tokens_total hits
# TYPE lmcache:num_hit_tokens_total counter
lmcache:num_hit_tokens_total{model_name="m",worker_id="0"} 100.0
# HELP lmcache:num_hit_tokens_created hits
# TYPE lmcache:num_hit_tokens_created gauge
lmcache:num_hit_tokens_created{model_name="m",worker_id="0"} 1.7e9
# HELP vllm:prompt_tokens_total prompt
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="m"} 10.0
"""

AFTER = """\
# HELP lmcache:num_hit_tokens_total hits
# TYPE lmcache:num_hit_tokens_total counter
lmcache:num_hit_tokens_total{model_name="m",worker_id="0"} 350.0
lmcache:num_hit_tokens_total{model_name="m",worker_id="1"} 40.0
# HELP lmcache:num_hit_tokens_created hits
# TYPE lmcache:num_hit_tokens_created gauge
lmcache:num_hit_tokens_created{model_name="m",worker_id="0"} 1.7e9
lmcache:num_hit_tokens_created{model_name="m",worker_id="1"} 1.8e9
# HELP vllm:prompt_tokens_total prompt
# TYPE vllm:prompt_tokens_total counter
vllm:prompt_tokens_total{model_name="m"} 30.0
# HELP vllm:num_requests_running running
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{model_name="m"} 1.0
"""


def _context(state_dir: StateDir) -> PhaseContext:
    return PhaseContext(
        target_client=FakeClient(lambda kwargs: make_response("answer")),
        model="model",
        max_tokens=64,
        temperature=0.1,
        reference_retries=0,
        routing_path=state_dir.routing_path,
        metrics_endpoints_path=state_dir.metrics_endpoints_path,
    )


def test_pinned_step_writes_the_counter_growth_of_its_worker(tmp_path, monkeypatch):
    state_dir = StateDir(tmp_path)
    state_dir.control_dir.mkdir()
    state_dir.metrics_endpoints_path.write_text(json.dumps({"W1": URL}))
    scrapes = iter([BEFORE, AFTER, AFTER])
    monkeypatch.setattr(metrics, "fetch", lambda url: next(scrapes))
    monkeypatch.setattr(metrics, "POLL_INTERVAL", 0.0)
    monkeypatch.setattr(metrics, "SETTLE_SECONDS", 0.0)
    step = ReferencePhase(_context(state_dir), "reference-1", None, "W1")

    run_phases([step], RunState(cases=[CASE]), state_dir)

    export = json.loads(state_dir.metrics_export_path("reference-1").read_text())
    summary = export["summary"]
    totals = {
        name: [(series["labels"], series["stats"]["total"]) for series in entry["series"]]
        for name, entry in export["metrics"].items()
    }

    assert export["schema_version"] == "1.0"
    assert summary["endpoints_configured"] == [URL]
    assert summary["endpoints_successful"] == [URL]
    assert summary["worker_alias"] == "W1"
    assert summary["settled"] is True
    assert summary["errors"] == []
    assert {entry["type"] for entry in export["metrics"].values()} == {"counter"}
    assert totals == {
        "lmcache:num_hit_tokens": [
            ({"model_name": "m", "worker_id": "0"}, 250.0),
            ({"model_name": "m", "worker_id": "1"}, 40.0),
        ],
        "vllm:prompt_tokens": [({"model_name": "m"}, 20.0)],
    }


def test_unpinned_step_or_missing_endpoints_file_writes_nothing(tmp_path, monkeypatch):
    def no_scrape(url: str) -> str:
        raise AssertionError(f"scraped {url}")

    state_dir = StateDir(tmp_path)
    monkeypatch.setattr(metrics, "fetch", no_scrape)
    context = _context(state_dir)
    steps = [
        ReferencePhase(context, "reference-1"),
        ReferencePhase(context, "reference-2", None, "W1"),
    ]

    run_phases(steps, RunState(cases=[CASE]), state_dir)

    assert not (tmp_path / "metrics").exists()


def test_unpinned_step_waits_for_mp_and_exports_both_endpoints(tmp_path, monkeypatch):
    state_dir = StateDir(tmp_path)
    state_dir.control_dir.mkdir()
    mp_url = "http://localhost:18080/metrics"
    state_dir.metrics_endpoints_path.write_text(json.dumps({"*": [URL, mp_url]}))
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(metrics, "time", clock)
    monkeypatch.setattr(metrics, "SETTLE_SECONDS", 4.0)

    def scrape(url: str) -> str:
        if url == URL:
            return BEFORE

        # A second batch lands after the original settle deadline.
        loaded = 10 + int(clock.now >= 2) + int(clock.now >= 6)
        name = "lmcache_mp_num_chunks_loaded_total"
        ticks = "lmcache_mp_l1_eviction_loop_ticks_total"

        return f"# TYPE {name} counter\n{name} {loaded}\n# TYPE {ticks} counter\n{ticks} {clock.now}\n"

    monkeypatch.setattr(metrics, "fetch", scrape)
    run_phases([ReferencePhase(_context(state_dir))], RunState(cases=[CASE]), state_dir)

    export = json.loads(state_dir.metrics_export_path("reference").read_text())
    assert export["summary"]["endpoints_successful"] == [URL, mp_url]
    assert export["summary"]["settled"] is True
    assert export["metrics"]["lmcache_mp_l1_eviction_loop_ticks"]["series"][0]["stats"]["total"] > 0
    assert export["metrics"]["vllm:prompt_tokens"]["series"][0]["endpoint_url"] == URL
    assert export["metrics"]["lmcache_mp_num_chunks_loaded"]["series"] == [
        {"endpoint_url": mp_url, "labels": {}, "stats": {"total": 2.0}}
    ]


def test_unpinned_step_scrapes_the_command_line_endpoints_instead_of_the_file(tmp_path, monkeypatch):
    state_dir = StateDir(tmp_path)
    state_dir.control_dir.mkdir()
    state_dir.metrics_endpoints_path.write_text(json.dumps({"*": "http://other:9090/metrics"}))
    scraped: list[str] = []
    monkeypatch.setattr(metrics, "fetch", lambda url: scraped.append(url) or BEFORE)
    monkeypatch.setattr(metrics, "SETTLE_SECONDS", 0.0)
    context = replace(_context(state_dir), metrics_endpoints=(URL, URL))

    run_phases([ReferencePhase(context)], RunState(cases=[CASE]), state_dir)

    export = json.loads(state_dir.metrics_export_path("reference").read_text())
    assert export["summary"]["endpoints_configured"] == [URL]
    assert set(scraped) == {URL}


def test_metrics_endpoint_needs_a_state_dir():
    result = CliRunner().invoke(
        main.cli, ["--target-url", "http://server", "--model", "model", "--metrics-endpoint", URL]
    )

    assert result.exit_code == 2
    assert "--metrics-endpoint needs --state-dir" in result.output


def test_missing_mp_baseline_cannot_turn_cumulative_counts_into_hits(tmp_path, monkeypatch):
    mp_url = "http://localhost:18080/metrics"
    worker = iter([BEFORE, AFTER])

    def scrape(url: str) -> str:
        if url == URL:
            return next(worker)
        if not available:
            raise TimeoutError("MP not ready")

        return "# TYPE lmcache_mp_lookup_hit_tokens_total counter\nlmcache_mp_lookup_hit_tokens_total 4096\n"

    monkeypatch.setattr(metrics, "fetch", scrape)
    monkeypatch.setattr(metrics, "SETTLE_SECONDS", 0.0)
    available = False
    step = metrics.StepMetrics("W1", [URL, mp_url])
    available = True
    path = tmp_path / "metrics.json"
    step.finish(path)
    export = json.loads(path.read_text())

    assert export["summary"]["endpoints_successful"] == [URL]
    assert not export["summary"]["settled"]
    assert "lmcache_mp_lookup_hit_tokens" not in export["metrics"]
    assert export["metrics"]["vllm:prompt_tokens"]["series"][0]["stats"]["total"] == 20.0
