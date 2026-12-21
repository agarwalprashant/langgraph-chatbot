"""JSON logs with request IDs, plus optional Sentry error tracking.

Errors are recorded by type and code location only. Exception messages and local
variables are left out, because they can contain users' messages or PDF text.
"""

import json
import logging
import os
import re
import sys
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from time import perf_counter
from typing import Any

import sentry_sdk
from sentry_sdk.integrations.logging import LoggingIntegration

logger = logging.getLogger("chatbot.api")
request_id: ContextVar[str | None] = ContextVar("request_id", default=None)

_STANDARD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "color_message"}
_VALID_REQUEST_ID = re.compile(r"[A-Za-z0-9-]{8,64}")
_QUIET_ROUTES = {"/live", "/health"}

# Sentry 3 collects all of this unless told not to, so every category is listed.
SENTRY_DATA_COLLECTION = {
    "user_info": False,
    "cookies": {"mode": "off"},
    "http_headers": {"request": {"mode": "off"}},
    "http_bodies": [],
    "url_query_params": {"mode": "off"},
    "graphql": {"document": False, "variables": False},
    "gen_ai": {"inputs": False, "outputs": False},
    "mcp": {"inputs": False, "outputs": False},
    "database_query_data": False,
    "queues": False,
    "stack_frame_variables": False,
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id.get(),
        }
        entry.update({k: v for k, v in vars(record).items() if k not in _STANDARD_FIELDS})
        if record.exc_info and record.exc_info[0]:
            entry["error_type"] = record.exc_info[0].__name__
            entry["stack"] = [
                f"{frame.filename}:{frame.lineno} {frame.name}"
                for frame in traceback.extract_tb(record.exc_info[2])
            ]
        return json.dumps(entry, default=str)


def scrub_event(event: dict[str, Any], _hint: Any = None) -> dict[str, Any]:
    """Remove text that could come from a user before an event leaves for Sentry."""
    for error in event.get("exception", {}).get("values", []):
        error["value"] = ""
    # Keep the message template, but not the values filled into it.
    for filled_in in ("formatted", "params"):
        event.get("logentry", {}).pop(filled_in, None)
    if request_id.get():
        event.setdefault("tags", {})["request_id"] = request_id.get()
    return event


def configure() -> None:
    """Send all logs to stdout as JSON, and errors to Sentry if SENTRY_DSN is set."""
    root = logging.getLogger()
    if not any(isinstance(handler.formatter, JsonFormatter) for handler in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    logging.getLogger("chatbot").setLevel(logging.INFO)
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = True
    # Replaced by the request log below, which leaves thread IDs out of the URL.
    logging.getLogger("uvicorn.access").disabled = True

    dsn = os.getenv("SENTRY_DSN", "").strip()
    if dsn:
        sentry_sdk.init(
            dsn=dsn,
            data_collection=SENTRY_DATA_COLLECTION,
            max_request_body_size="never",
            max_breadcrumbs=0,
            auto_enabling_integrations=False,
            integrations=[
                # Report logger.error() and logger.exception(), but send no other logs.
                LoggingIntegration(level=None, breadcrumb_level=None, event_level=logging.ERROR)
            ],
            before_send=scrub_event,
        )


class RequestLogMiddleware:
    """Give each request an ID, log its outcome, and report unexpected errors."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope["headers"]).get(b"x-request-id", b"").decode("latin-1")
        current_id = incoming if _VALID_REQUEST_ID.fullmatch(incoming) else str(uuid.uuid4())
        token = request_id.set(current_id)
        id_header = (b"x-request-id", current_id.encode())
        started_at, status = perf_counter(), None

        async def send_with_id(message: Any) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                message = {**message, "headers": [*message.get("headers", []), id_header]}
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            # Not re-raised: the server would log it again, message text included.
            logger.exception("request_failed", extra={"route": _route(scope)})
            if status is None:
                body = {"detail": "Something went wrong.", "request_id": current_id}
                await send_with_id(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send({"type": "http.response.body", "body": json.dumps(body).encode()})
        finally:
            failed = status is None or status >= 500
            if failed or _route(scope) not in _QUIET_ROUTES:
                logger.log(
                    logging.WARNING if failed else logging.INFO,
                    "request_finished",
                    extra={
                        "method": scope["method"],
                        "route": _route(scope),
                        "status": status,
                        "duration_ms": round((perf_counter() - started_at) * 1000),
                    },
                )
            request_id.reset(token)


def _route(scope: Any) -> str:
    """The route pattern, such as /threads/{thread_id}/messages, never the real URL."""
    return getattr(scope.get("route"), "path", "unmatched")
