import httpx
import pytest

from mlb_predictor.statsapi import (
    FixtureNotFoundError,
    HttpTransport,
    RecordingTransport,
    ReplayTransport,
)


class _FakeTransport:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, path, params):
        self.calls.append((path, params))
        return self.payload


def test_recorded_response_is_replayed_for_the_same_request(tmp_path):
    inner = _FakeTransport({"dates": [{"date": "2026-07-17"}]})
    params = {"sportId": 1, "date": "2026-07-17"}
    RecordingTransport(inner, tmp_path).get("/v1/schedule", params)

    replayed = ReplayTransport(tmp_path).get("/v1/schedule", dict(reversed(params.items())))

    assert replayed == {"dates": [{"date": "2026-07-17"}]}


def test_replay_of_an_unrecorded_request_fails_naming_the_request(tmp_path):
    with pytest.raises(FixtureNotFoundError, match="2026-07-18"):
        ReplayTransport(tmp_path).get("/v1/schedule", {"sportId": 1, "date": "2026-07-18"})


def _http(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://x/api")
    return HttpTransport(client=client, sleep=lambda _s: None, **kwargs)


def test_http_transport_retries_transient_failures():
    responses = iter(
        [httpx.Response(503), httpx.Response(429), httpx.Response(200, json={"ok": 1})]
    )
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return next(responses)

    assert _http(handler, max_attempts=3).get("/v1/schedule", {"date": "2026-07-17"}) == {"ok": 1}
    assert len(seen) == 3
    assert seen[0] == "https://x/api/v1/schedule?date=2026-07-17"


def test_http_transport_gives_up_after_max_attempts():
    def handler(request):
        return httpx.Response(500)

    with pytest.raises(httpx.HTTPStatusError):
        _http(handler, max_attempts=2).get("/v1/schedule", {})


def test_http_transport_does_not_retry_client_errors():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(404)

    with pytest.raises(httpx.HTTPStatusError):
        _http(handler, max_attempts=3).get("/v1/nope", {})
    assert len(calls) == 1
