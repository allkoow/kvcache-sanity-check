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


def read_endpoints(path: Path | None, alias: str | None) -> list[str]:
    """Read one or more metrics URLs for a worker. The optional `*` entry covers unpinned steps.

    Raises:
        ValueError: no endpoints file, invalid JSON, or no URL for the alias.
    """

    if alias is None and (path is None or not path.exists()):
        return []

    if path is None:
        raise ValueError(f"no metrics endpoints file for worker alias {alias!r}")

    try:
        endpoints = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no metrics endpoints file {path} for worker alias {alias!r}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"metrics endpoints file {path} is not valid JSON: {exc}") from None

    if alias is None and isinstance(endpoints, dict) and "*" not in endpoints:
        return []

    urls = endpoints.get(alias or "*") if isinstance(endpoints, dict) else None

    if isinstance(urls, str):
        urls = [urls]

    if not isinstance(urls, list) or not urls or not all(isinstance(url, str) and url.strip() for url in urls):
        raise ValueError(f"metrics endpoints file {path} has no URL for worker alias {alias!r}")

    return list(dict.fromkeys(urls))


def _lmcache(counters: dict[SeriesKey, float]) -> dict[SeriesKey, float]:
    # MP counts each L1 eviction loop tick even when there is no KV activity.
    return {
        key: value
        for key, value in counters.items()
        if key[0].startswith(("lmcache:", "lmcache_mp_")) and key[0] != "lmcache_mp_l1_eviction_loop_ticks"
    }


class StepMetrics:
    """Collect a worker's counters and its optional LMCache MP server counters for one step.

    Scrape errors exclude the affected endpoints from `endpoints_successful`.
    """

    def __init__(self, alias: str | None, urls: list[str]) -> None:
        self.alias = alias
        self.urls = urls
        self.start_time = utc_now()
        self.errors: list[str] = []
        self.failed: set[str] = set()
        self.settled = False
        self.before = self._scrape()
        self.after: dict[str, dict[SeriesKey, float]] = {}

    def _scrape(self) -> dict[str, dict[SeriesKey, float]]:
        snapshot = {}

        for url in self.urls:
            try:
                snapshot[url] = parse_counters(fetch(url))
            except (OSError, ValueError, http.client.HTTPException) as exc:
                self.failed.add(url)
                self.errors.append(f"scrape {url}: {exc}")

        return snapshot

    def _settle(self) -> None:
        """Wait for both in-process and MP counters to settle within the timeout."""

        deadline = time.monotonic() + SETTLE_TIMEOUT
        self.after = self._scrape()
        stable_since = time.monotonic()

        while time.monotonic() - stable_since < SETTLE_SECONDS:
            if time.monotonic() >= deadline:
                return

            time.sleep(POLL_INTERVAL)
            latest = self._scrape()

            if latest.keys() != self.after.keys() or any(
                _lmcache(latest[url]) != _lmcache(self.after[url]) for url in latest
            ):
                stable_since = time.monotonic()

            self.after = latest

        self.settled = not self.failed

    def export(self) -> dict:
        """Keep series with identical labels from different endpoints separate."""

        metrics: dict[str, dict] = {}

        for url, counters in self.after.items():
            if url not in self.before:
                continue

            for (name, labels), value in counters.items():
                series = {
                    "endpoint_url": url,
                    "labels": dict(labels),
                    "stats": {"total": value - self.before[url].get((name, labels), 0.0)},
                }
                metrics.setdefault(name, {"type": "counter", "series": []})["series"].append(series)

        summary = {
            "endpoints_configured": self.urls,
            "endpoints_successful": [url for url in self.after if url not in self.failed],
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

        console.print(f"  scraping {escape(', '.join(self.urls))} until the lmcache counters settle")

        try:
            self._settle()
        finally:
            write_atomic(path, json.dumps(self.export(), indent=2))
            console.print(f"  metrics written to {escape(str(path))}")


def start_step_metrics(
    endpoints_path: Path | None, alias: str | None, unpinned_urls: tuple[str, ...] = ()
) -> StepMetrics | None:
    """Take a baseline for the step when its endpoints are configured.

    An unpinned step scrapes `unpinned_urls` when given, without reading the endpoints file.
    """

    if alias is None and unpinned_urls:
        return StepMetrics(None, list(dict.fromkeys(unpinned_urls)))

    try:
        urls = read_endpoints(endpoints_path, alias)
    except (OSError, ValueError) as exc:
        console.print(f"  [yellow]no server metrics for this step:[/] {escape(str(exc))}")

        return None

    return StepMetrics(alias, urls) if urls else None
