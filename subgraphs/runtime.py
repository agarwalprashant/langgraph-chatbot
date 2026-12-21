"""Failure isolation and lightweight observability for subgraph invocations."""

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from time import perf_counter, time
from typing import Any
from uuid import uuid4

from langchain_core.messages import ToolMessage


logger = logging.getLogger("chatbot.subgraphs")
_EVENTS: deque[dict[str, Any]] = deque(maxlen=500)


@dataclass(frozen=True)
class SubgraphRunResult:
    """The safe, small contract returned to the parent tool wrapper."""

    content: str
    trace_id: str
    status: str


def _record_event(
    *,
    agent: str,
    event: str,
    trace_id: str,
    thread_id: str | None,
    **details: Any,
) -> None:
    record = {
        "agent": agent,
        "event": event,
        "trace_id": trace_id,
        "thread_id": thread_id,
        "occurred_at": datetime.now(timezone.utc).isoformat(),
        "timestamp_epoch": time(),
        **details,
    }
    _EVENTS.append(record)
    level = {"failed": logging.ERROR, "timed_out": logging.WARNING}.get(event, logging.INFO)
    # Inside an except block, exc_info adds the error's type and location.
    logger.log(level, "subgraph_event", extra=record, exc_info=level == logging.ERROR)


def get_observability_events(
    thread_id: str,
    *,
    since_epoch: float | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Return recent metadata-only agent events for one chat conversation."""
    matching_events = [event for event in _EVENTS if event["thread_id"] == str(thread_id)]
    if since_epoch is not None:
        matching_events = [
            event for event in matching_events if event["timestamp_epoch"] >= since_epoch
        ]
    return matching_events[-max(1, limit) :]


def _tool_names_from_result(result: dict[str, Any]) -> list[str]:
    """Extract tool names, never raw tool arguments or result content."""
    state_tool_names = [
        tool_name for tool_name in result.get("tools_used", []) if isinstance(tool_name, str)
    ]
    message_tool_names = [
        message.name
        for message in result.get("messages", [])
        if isinstance(message, ToolMessage) and getattr(message, "name", None)
    ]
    return list(dict.fromkeys([*state_tool_names, *message_tool_names]))


async def run_isolated_subgraph(
    *,
    agent: str,
    graph: Any,
    input_state: dict[str, Any],
    thread_id: str | None,
    timeout_seconds: float = 45,
) -> SubgraphRunResult:
    """Run a subgraph without letting its timeout or exception escape its tool boundary."""
    trace_id = str(uuid4())
    safe_thread_id = str(thread_id) if thread_id is not None else None
    started_at = perf_counter()
    _record_event(
        agent=agent,
        event="started",
        trace_id=trace_id,
        thread_id=safe_thread_id,
        state_fields=sorted(input_state),
    )

    try:
        result = await asyncio.wait_for(
            graph.ainvoke(
                input_state,
                config={
                    "run_name": f"{agent}_subgraph",
                    "metadata": {"agent": agent, "trace_id": trace_id},
                },
            ),
            timeout=timeout_seconds,
        )
        messages = result.get("messages", [])
        if not messages or not getattr(messages[-1], "content", None):
            raise ValueError("Subgraph returned no final assistant response.")

        content = str(messages[-1].content)
        _record_event(
            agent=agent,
            event="completed",
            trace_id=trace_id,
            thread_id=safe_thread_id,
            duration_ms=round((perf_counter() - started_at) * 1000),
            tools=_tool_names_from_result(result),
        )
        return SubgraphRunResult(content=content, trace_id=trace_id, status="completed")
    except TimeoutError:
        _record_event(
            agent=agent,
            event="timed_out",
            trace_id=trace_id,
            thread_id=safe_thread_id,
            duration_ms=round((perf_counter() - started_at) * 1000),
        )
    except Exception as error:
        _record_event(
            agent=agent,
            event="failed",
            trace_id=trace_id,
            thread_id=safe_thread_id,
            duration_ms=round((perf_counter() - started_at) * 1000),
            error_type=type(error).__name__,
        )

    return SubgraphRunResult(
        content=(
            f"{agent.replace('_', ' ').title()} is temporarily unavailable. "
            "Please try again in a moment."
        ),
        trace_id=trace_id,
        status="failed",
    )
