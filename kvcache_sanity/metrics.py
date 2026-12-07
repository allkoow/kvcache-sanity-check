from __future__ import annotations

import http.client
import json
import time
import urllib.request
from pathlib import Path

from prometheus_client.parser import text_string_to_metric_families
from rich.console import Console
from rich.markup import escape

from kvcache_sanity.runner import utc_now
from kvcache_sanity.state import write_atomic

console = Console()

FETCH_TIMEOUT = 10.0
POLL_INTERVAL = 2.0
# LMCache flushes its counters to Prometheus every 10 s (LMCacheStatsLogger log_interval).
SETTLE_SECONDS = 12.0
SETTLE_TIMEOUT = 60.0

SeriesKey = tuple[str, tuple[tuple[str, str], ...]]


def fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=FETCH_TIMEOUT) as response:
        return response.read().decode("utf-8")


def parse_counters(text: str) -> dict[SeriesKey, float]:
    """The _total sample of every counter series, keyed by family name (without _total) and sorted labels."""

    counters: dict[SeriesKey, float] = {}

    for family in text_string_to_metric_families(text):
        if family.type != "counter":
            continue

        for sample in family.samples:
            if sample.name == f"{family.name}_total":
                counters[(family.name, tuple(sorted(sample.labels.items())))] = sample.value

    return counters


def read_endpoint(path: Path | None, alias: str) -> str:
    """Look the alias up in the metrics endpoints file, a JSON object of alias to Prometheus /metrics URL.

    Raises:
        ValueError: no endpoints file, invalid JSON, or no URL for the alias.
    """

    if path is None:
        raise ValueError(f"no metrics endpoints file for worker alias {alias!r}")

    try:
        endpoints = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no metrics endpoints file {path} for worker alias {alias!r}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"metrics endpoints file {path} is not valid JSON: {exc}") from None

    url = endpoints.get(alias) if isinstance(endpoints, dict) else None

    if not isinstance(url, str) or not url:
        raise ValueError(f"metrics endpoints file {path} has no URL for worker alias {alias!r}")

    return url


def _lmcache(counters: dict[SeriesKey, float]) -> dict[SeriesKey, float]:
    return {key: value for key, value in counters.items() if key[0].startswith("lmcache:")}


class StepMetrics:
    """Counter growth of one worker during one pinned plan step, as an aiperf server_metrics_export.json.

    A scrape error never fails the step: it is recorded in the export, whose endpoints_successful is then empty.
    """

    def __init__(self, alias: str, url: str) -> None:
        self.alias = alias
        self.url = url
        self.start_time = utc_now()
        self.errors: list[str] = []
        self.settled = False
        self.before = self._scrape()
        self.after: dict[SeriesKey, float] | None = None

    def _scrape(self) -> dict[SeriesKey, float] | None:
        try:
            return parse_counters(fetch(self.url))
        except (OSError, ValueError, http.client.HTTPException) as exc:
            self.errors.append(f"scrape {self.url}: {exc}")

            return None

    def _settle(self) -> None:
        """Scrape until no lmcache:* counter changed for SETTLE_SECONDS, at most SETTLE_TIMEOUT."""

        deadline = time.monotonic() + SETTLE_TIMEOUT
        self.after = self._scrape()
        stable_since = time.monotonic()

        while time.monotonic() - stable_since < SETTLE_SECONDS:
            if time.monotonic() >= deadline:
                return

            time.sleep(POLL_INTERVAL)
            latest = self._scrape()

            if latest is None:
                continue

            if self.after is None or _lmcache(latest) != _lmcache(self.after):
                stable_since = time.monotonic()

            self.after = latest

        self.settled = self.after is not None

    def export(self) -> dict:
        metrics: dict[str, dict] = {}

        if self.before is not None and self.after is not None:
            for (name, labels), value in self.after.items():
                series = {
                    "endpoint_url": self.url,
                    "labels": dict(labels),
                    "stats": {"total": value - self.before.get((name, labels), 0.0)},
                }
                metrics.setdefault(name, {"type": "counter", "series": []})["series"].append(series)

        summary = {
            "endpoints_configured": [self.url],
            "endpoints_successful": [] if self.errors else [self.url],
            "start_time": self.start_time,
            "end_time": utc_now(),
            "worker_alias": self.alias,
            "settled": self.settled,
            "errors": self.errors,
        }

        return {"schema_version": "1.0", "summary": summary, "metrics": metrics}

    def finish(self, path: Path) -> None:
        """Take the after snapshot once the counters settle and write the export.

        When they do not settle in time, or Ctrl+C stops the wait, the last scrape is written with settled false.
        """

        console.print(f"  scraping {escape(self.url)} until the lmcache counters settle")

        try:
            self._settle()
        finally:
            write_atomic(path, json.dumps(self.export(), indent=2))
            console.print(f"  metrics of {escape(self.alias)} written to {escape(str(path))}")


def start_step_metrics(endpoints_path: Path | None, alias: str) -> StepMetrics | None:
    """Scrape the worker of alias before a pinned step; None, with a warning, when it has no endpoint."""

    try:
        url = read_endpoint(endpoints_path, alias)
    except ValueError as exc:
        console.print(f"  [yellow]no server metrics for this step:[/] {escape(str(exc))}")

        return None

    return StepMetrics(alias, url)
