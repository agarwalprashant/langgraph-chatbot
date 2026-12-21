"""Logs and Sentry events must help find a problem without exposing what users wrote."""

import io
import json
import logging

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

import api
import langgraph_backend as backend
import observability
from test_user_isolation import app, chat, new_thread  # noqa: F401

# Joined at runtime: Sentry sends nearby source lines, which must not match by themselves.
PRIVATE = " ".join(["my", "salary", "is", "95000"])


class FailingModel:
    async def ainvoke(self, *_args, **_kwargs):
        raise RuntimeError(f"bad request: {PRIVATE}")


@pytest.fixture
def logs():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(observability.JsonFormatter())
    logging.getLogger().addHandler(handler)
    yield lambda message=None: [
        entry
        for entry in map(json.loads, stream.getvalue().splitlines())
        if message in (None, entry["message"])
    ]
    logging.getLogger().removeHandler(handler)


@pytest.fixture
def sentry_events(monkeypatch):
    events = []

    class MemoryTransport(Transport):
        def capture_envelope(self, envelope):
            events.extend(item.payload.json for item in envelope.items if item.type == "event")

    real_init = sentry_sdk.init
    monkeypatch.setenv("SENTRY_DSN", "https://key@sentry.example.com/1")
    monkeypatch.setattr(sentry_sdk, "init", lambda **options: real_init(transport=MemoryTransport, **options))
    observability.configure()
    yield events
    real_init()  # turn Sentry off again


def test_request_log_has_an_id_and_no_thread_id_in_the_route(app, logs):
    thread_id = new_thread(app, app.alice)
    response = app.client.get(f"/threads/{thread_id}/messages", headers=app.alice)

    entry = logs("request_finished")[-1]
    assert entry["request_id"] == response.headers["X-Request-ID"]
    assert (entry["method"], entry["status"]) == ("GET", 200)
    assert entry["route"] == "/threads/{thread_id}/messages"
    assert thread_id not in json.dumps(entry)


def test_incoming_request_id_is_kept_only_if_it_is_safe(app):
    def returned(value):
        return app.client.get("/live", headers={"X-Request-ID": value}).headers["X-Request-ID"]

    assert returned("abc-12345678") == "abc-12345678"
    assert returned('x" injected: value') != 'x" injected: value'


def test_failed_reply_can_be_traced_without_exposing_the_message(app, logs, sentry_events, monkeypatch):
    monkeypatch.setattr(backend, "llm_with_tools", FailingModel())
    response = chat(app, app.alice, PRIVATE, new_thread(app, app.alice))

    (entry,) = logs("reply_failed")
    assert entry["error_type"] == "RuntimeError"
    assert any("ainvoke" in line for line in entry["stack"])
    assert entry["request_id"] == response.headers["X-Request-ID"]
    assert entry["request_id"] in response.text  # shown to the user as the error ID
    assert logs("reply_finished")[-1]["request_id"] == entry["request_id"]

    (event,) = sentry_events
    assert event["exception"]["values"][-1]["type"] == "RuntimeError"
    assert event["tags"]["request_id"] == entry["request_id"]

    for output in (logs(), sentry_events, response.text):
        assert PRIVATE not in json.dumps(output)


def test_unexpected_error_returns_a_safe_500_and_is_reported_once(app, logs, sentry_events, monkeypatch):
    async def broken(*_args):
        raise RuntimeError(PRIVATE)

    monkeypatch.setattr(app.store, "list_threads_for_owner", broken)
    response = app.client.get("/threads", headers=app.alice)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Something went wrong.",
        "request_id": response.headers["X-Request-ID"],
    }
    assert len(logs("request_failed")) == len(sentry_events) == 1
    assert logs("request_finished")[-1]["status"] == 500
    assert PRIVATE not in json.dumps([logs(), sentry_events])


def test_failed_sub_agent_is_logged(logs):
    import asyncio

    from subgraphs.runtime import run_isolated_subgraph

    class Broken:
        async def ainvoke(self, *_args, **_kwargs):
            raise RuntimeError(PRIVATE)

    asyncio.run(run_isolated_subgraph(agent="news_agent", graph=Broken(), input_state={}, thread_id="t"))
    entry = logs("subgraph_event")[-1]
    assert (entry["level"], entry["agent"], entry["error_type"]) == ("ERROR", "news_agent", "RuntimeError")
    assert PRIVATE not in json.dumps(logs())


def test_successful_health_checks_are_not_logged(app, logs):
    app.client.get("/live")
    assert logs("request_finished") == []


def test_sentry_stays_off_without_a_dsn(app, monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "")
    monkeypatch.setattr(sentry_sdk, "init", lambda **_: pytest.fail("Sentry was started"))
    observability.configure()
