from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Route:
    """The Dynamo worker a plan step pins its requests to: the plan alias and the instance id it maps to."""

    alias: str
    backend_instance_id: int

    @property
    def extra_body(self) -> dict:
        """Dynamo nvext that pins the request and asks for the worker that served it."""

        return {"nvext": {"backend_instance_id": self.backend_instance_id, "extra_fields": ["worker_id"]}}


def read_route(path: Path | None, alias: str) -> Route:
    """Look the alias up in the routing file, a JSON object of alias to backend_instance_id.

    Raises:
        ValueError: no routing file, invalid JSON, or no integer id for the alias.
    """

    if path is None:
        raise ValueError(f"worker alias {alias!r} needs --state-dir: the routing file lives there")

    try:
        routing = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"no routing file {path} for worker alias {alias!r}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"routing file {path} is not valid JSON: {exc}") from None

    instance_id = routing.get(alias) if isinstance(routing, dict) else None

    if isinstance(instance_id, bool) or not isinstance(instance_id, int):
        raise ValueError(f"routing file {path} has no integer backend_instance_id for worker alias {alias!r}")

    return Route(alias, instance_id)


def routing_error(route: Route, routed_worker_id: int | None) -> str | None:
    """Why a pinned response does not prove the pinned worker served it; None when it does."""

    pinned = f"pinned to {route.alias} ({route.backend_instance_id})"

    if routed_worker_id is None:
        return f"{pinned} but the response carries no nvext.worker_id"

    if routed_worker_id != route.backend_instance_id:
        return f"{pinned} but served by worker {routed_worker_id}"

    return None
