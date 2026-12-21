"""HTTP API for the Next.js client.

Run from this directory:
    .venv/bin/uvicorn api:app --reload --port 8000
"""

import json
import logging
import os
import asyncio
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage
from pydantic import BaseModel, Field

import observability
from auth import current_subject
from langgraph_backend import (
    build_chatbot,
    get_mcp_server_status,
    ingest_pdf,
    thread_document_metadata,
)
from limits import (
    MAX_PDF_TOKENS,
    Limits,
    ReplyMeter,
    embedding_cost,
    enforce_rate_limit,
    reserve_spend,
)
from persistence import get_persistence

MAX_PDF_BYTES = 10_000_000

logger = logging.getLogger("chatbot.api")


class ChatRequest(BaseModel):
    """One message sent by the browser for a particular conversation."""

    message: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = Field(default=None, min_length=1, max_length=200)


def _allowed_origins() -> list[str]:
    configured = os.getenv("CORS_ORIGINS", "http://localhost:3000")
    return [origin.strip() for origin in configured.split(",") if origin.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Open PostgreSQL on the serving event loop and release it on shutdown."""
    observability.configure()
    for server, state in get_mcp_server_status().items():
        if state["status"] == "unavailable":
            logger.error("mcp_server_unavailable", extra={"server": server})
    app.state.limits = Limits.from_env()
    persistence = get_persistence()
    await persistence.open()
    try:
        app.state.chatbot = build_chatbot(persistence.checkpointer)
        yield
    finally:
        await persistence.close()


app = FastAPI(title="LangGraph Chat API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(observability.RequestLogMiddleware)  # added last, so it wraps everything


Subject = Annotated[str, Depends(current_subject)]


async def _require_owner(thread_id: str, owner_sub: str) -> None:
    """Answer 404, not 403, so callers cannot learn which thread IDs exist."""
    if not await get_persistence().owns_thread(thread_id, owner_sub):
        raise HTTPException(status_code=404, detail="Conversation not found.")


async def _owned_thread(thread_id: str, owner_sub: Subject) -> str:
    """Resolve a {thread_id} path parameter only for the thread's owner."""
    await _require_owner(thread_id, owner_sub)
    return thread_id


OwnedThread = Annotated[str, Depends(_owned_thread)]


def _content_to_text(content: Any) -> str:
    """Make LangChain's string or multimodal message content safe for JSON."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item if isinstance(item, str) else item.get("text", "")
            for item in content
            if isinstance(item, (str, dict))
        )
    return str(content)


def _serialize_message(message: BaseMessage) -> dict[str, str] | None:
    if isinstance(message, HumanMessage):
        return {"role": "user", "content": _content_to_text(message.content)}
    if isinstance(message, AIMessage):
        text = _content_to_text(message.content)
        if text:
            return {"role": "assistant", "content": text}
    return None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.get("/live")
async def live() -> dict[str, str]:
    """The process is running. Use this to decide whether to restart a container."""
    return {"status": "ok"}


@app.get("/health")
async def health() -> JSONResponse:
    """The API can serve users. Use this to decide whether to send it traffic."""
    checks = await get_persistence().check_health()
    healthy = all(checks.values())
    return JSONResponse(
        {
            "status": "ok" if healthy else "unavailable",
            "checks": {name: "ok" if ready else "unavailable" for name, ready in checks.items()},
        },
        status_code=200 if healthy else 503,
    )


@app.get("/auth/me")
async def auth_me(subject: Subject) -> dict[str, str]:
    return {"sub": subject}


@app.get("/mcp/status", dependencies=[Depends(current_subject)])
async def mcp_status() -> dict[str, dict]:
    return get_mcp_server_status()


@app.post("/threads", status_code=201)
async def create_thread(owner_sub: Subject, request: Request) -> dict[str, str]:
    limits: Limits = request.app.state.limits
    await enforce_rate_limit(owner_sub, "thread", limits.new_threads_per_minute, 60)
    thread_id = await get_persistence().create_thread(owner_sub)
    return {"thread_id": thread_id}


@app.get("/threads")
async def list_threads(owner_sub: Subject) -> dict[str, list[str]]:
    thread_ids = await get_persistence().list_threads_for_owner(owner_sub)
    return {"thread_ids": thread_ids}


@app.get("/threads/{thread_id}/messages")
async def get_messages(thread_id: OwnedThread, request: Request) -> dict[str, Any]:
    state = await request.app.state.chatbot.aget_state(
        {"configurable": {"thread_id": thread_id}}
    )
    messages = [
        serialized
        for message in state.values.get("messages", [])
        if (serialized := _serialize_message(message)) is not None
    ]
    return {
        "thread_id": thread_id,
        "messages": messages,
        "document": await asyncio.to_thread(thread_document_metadata, thread_id),
    }


@app.post("/chat/stream")
async def stream_chat(
    payload: ChatRequest, request: Request, owner_sub: Subject
) -> StreamingResponse:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    thread_id = payload.thread_id
    if thread_id is not None:
        await _require_owner(thread_id, owner_sub)

    limits: Limits = request.app.state.limits
    await enforce_rate_limit(owner_sub, "chat", limits.chats_per_minute, 60)
    reservation = await reserve_spend(owner_sub, limits.reply_budget, limits)
    meter = ReplyMeter(limits.reply_budget)

    if thread_id is None:
        thread_id = await get_persistence().create_thread(owner_sub)
    chatbot = request.app.state.chatbot

    async def events() -> AsyncIterator[str]:
        try:
            yield _sse("meta", {"thread_id": thread_id})
            config = {"configurable": {"thread_id": thread_id}, "callbacks": [meter]}
            async for chunk, _metadata in chatbot.astream(
                {"messages": [HumanMessage(content=message)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    text = _content_to_text(chunk.content)
                    if text:
                        yield _sse("token", {"content": text})
            yield _sse("done", {"thread_id": thread_id})
        except Exception:
            detail = "The assistant could not complete this response."
            if meter.exceeded:
                logger.warning("reply_over_budget", extra={"thread_id": thread_id})
                detail = "This reply became too long to finish. Try a simpler question or a new chat."
            else:
                logger.exception("reply_failed", extra={"thread_id": thread_id})
            yield _sse(
                "error", {"message": detail, "request_id": observability.request_id.get()}
            )
        finally:
            cost = meter.charge()
            logger.info("reply_finished", extra={"thread_id": thread_id, "cost_micro_usd": cost})
            await reservation.settle(cost)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/threads/{thread_id}/documents")
async def upload_document(
    thread_id: OwnedThread, owner_sub: Subject, request: Request, file: UploadFile = File(...)
) -> dict[str, Any]:
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")

    if file.size is None or file.size > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="The PDF must be 10 MB or smaller.")

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=422, detail="The uploaded PDF is empty.")

    limits: Limits = request.app.state.limits
    await enforce_rate_limit(owner_sub, "upload", limits.uploads_per_hour, 3600)
    reservation = await reserve_spend(owner_sub, embedding_cost(MAX_PDF_TOKENS), limits)
    try:
        document = await ingest_pdf(file_bytes, thread_id, file.filename)
        await reservation.settle(embedding_cost(document.pop("embedding_tokens")))
    except ValueError as error:
        await reservation.settle(0)  # rejected before anything was sent to OpenAI
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {"thread_id": thread_id, "document": document}
