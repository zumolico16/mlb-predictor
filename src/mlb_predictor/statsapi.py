"""Transport to the MLB Stats API (statsapi.mlb.com): live, recording and replay.

A transport answers `get(path, params) -> JSON` for paths under `/api`, e.g.
`get("/v1/schedule", {"sportId": 1, "date": "2026-07-17"})`. The data source
(`mlb_predictor.source`) parses those answers; swapping the transport is how
tests and simulations run without the network:

- `HttpTransport`: the real API, with a small rate limit and retries.
- `RecordingTransport`: wraps another transport and saves every answer as a
  JSON fixture.
- `ReplayTransport`: serves saved fixtures and fails loudly on anything else.

Fixtures are named after the request (path plus sorted params), so the same
request always maps to the same file whatever the param order.
"""

import hashlib
import json
import re
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

BASE_URL = "https://statsapi.mlb.com/api"

Params = Mapping[str, str | int]


class Transport(Protocol):
    def get(self, path: str, params: Params) -> Any:
        """The decoded JSON answer to `GET {BASE_URL}{path}?{params}`."""
        ...


class FixtureNotFoundError(LookupError):
    """A replayed request has no recorded answer."""


class HttpTransport:
    """The live API. Spaces requests by `min_interval` seconds (across threads:
    it can be shared by concurrent workers) and retries transport errors, 429
    and 5xx answers with exponential backoff."""

    _RETRY_STATUS = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        min_interval: float = 0.5,
        max_attempts: int = 4,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = client or httpx.Client(base_url=BASE_URL, timeout=30.0)
        self._min_interval = min_interval
        self._max_attempts = max_attempts
        self._backoff = backoff
        self._sleep = sleep
        self._monotonic = monotonic
        self._last_request: float | None = None
        self._turn = threading.Lock()

    def get(self, path: str, params: Params) -> Any:
        for attempt in range(1, self._max_attempts + 1):
            self._wait_turn()
            try:
                response = self._client.get(path, params=dict(params))
            except httpx.TransportError:
                if attempt == self._max_attempts:
                    raise
            else:
                if response.status_code not in self._RETRY_STATUS or attempt == self._max_attempts:
                    response.raise_for_status()
                    return response.json()
            self._sleep(self._backoff * 2 ** (attempt - 1))
        raise AssertionError("unreachable")  # pragma: no cover

    def _wait_turn(self) -> None:
        with self._turn:
            if self._last_request is not None:
                elapsed = self._monotonic() - self._last_request
                if elapsed < self._min_interval:
                    self._sleep(self._min_interval - elapsed)
            self._last_request = self._monotonic()


class RecordingTransport:
    """Passes requests to `inner` and saves each answer under `fixtures_dir`."""

    def __init__(self, inner: Transport, fixtures_dir: Path | str) -> None:
        self._inner = inner
        self._dir = Path(fixtures_dir)

    def get(self, path: str, params: Params) -> Any:
        payload = self._inner.get(path, params)
        file = self._dir / fixture_name(path, params)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
        return payload


class ReplayTransport:
    """Serves answers recorded by `RecordingTransport`; never touches the network."""

    def __init__(self, fixtures_dir: Path | str) -> None:
        self._dir = Path(fixtures_dir)

    def get(self, path: str, params: Params) -> Any:
        file = self._dir / fixture_name(path, params)
        if not file.exists():
            raise FixtureNotFoundError(
                f"no recorded answer for GET {path}?{_query(params)} (expected {file})"
            )
        return json.loads(file.read_text())


def fixture_name(path: str, params: Params) -> str:
    """Stable, readable file name for a request: `<path>__<short params>__<hash>.json`.

    The hash covers the full query, so long `fields`/`hydrate` values stay out of
    the name without two different requests sharing a file.
    """
    query = _query(params)
    digest = hashlib.sha1(f"{path}?{query}".encode()).hexdigest()[:8]
    short = _query({k: v for k, v in params.items() if k not in ("fields", "hydrate")})
    slug = re.sub(r"[^A-Za-z0-9=._-]+", "_", f"{path.strip('/')}__{short}").strip("_")
    return f"{slug}__{digest}.json"


def _query(params: Params) -> str:
    return urlencode(sorted((k, str(v)) for k, v in params.items()))
