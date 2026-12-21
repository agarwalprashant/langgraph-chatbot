"""One user must never reach another user's chats or PDFs.

Every test runs against in-memory storage. To also run them against PostgreSQL,
point TEST_DATABASE_URL at a disposable database:

    TEST_DATABASE_URL=postgresql://... .venv/bin/python -m pytest tests/test_user_isolation.py
"""

import asyncio
import os
import time
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_KEY", "test-key-never-used")

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

import api
import auth
import langgraph_backend as backend
import persistence as persistence_module
from subgraphs.career import build_career_subgraph
from subgraphs.knowledge_base import build_knowledge_base_subgraph

ISSUER = "https://tests.example.com/"
AUDIENCE = "https://chat-api.example.com"
SIGNING_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
SECRET = "FALCON-7731"


class FakeDocuments:
    """PDF text keyed by thread, like the Qdrant thread_id filter."""

    def __init__(self):
        self.text = {}

    def replace_thread_document(self, thread_id, filename, documents, chunks):
        self.text[thread_id] = "uploaded"
        return {"filename": filename, "documents": len(documents), "chunks": len(chunks)}

    def search(self, query, thread_id, limit=4):
        if thread_id not in self.text:
            return {"error": "No PDF is indexed for this chat."}
        return {"source_file": "a.pdf", "chunks": [{"text": self.text[thread_id], "page": 1}]}

    def metadata(self, thread_id):
        return {"filename": "a.pdf"} if thread_id in self.text else {}


class InMemoryPersistence:
    def __init__(self):
        self.checkpointer = InMemorySaver()
        self.owners = {}
        self.requests = {}
        self.spend = {}

    async def open(self):
        pass

    async def close(self):
        pass

    async def create_thread(self, owner_sub):
        thread_id = str(uuid.uuid4())
        self.owners[thread_id] = owner_sub
        return thread_id

    async def list_threads_for_owner(self, owner_sub):
        return [thread for thread, owner in self.owners.items() if owner == owner_sub]

    async def owns_thread(self, thread_id, owner_sub):
        return self.owners.get(thread_id) == owner_sub

    async def count_request(self, owner_sub, action, limit, window_seconds):
        window, elapsed = divmod(time.time(), window_seconds)
        key = (owner_sub, action, window)
        self.requests[key] = self.requests.get(key, 0) + 1
        return 0 if self.requests[key] <= limit else max(1, int(window_seconds - elapsed))

    async def reserve_spend(self, owner_sub, amount, user_daily_cap, total_monthly_cap):
        today = datetime.now(timezone.utc).date()
        if self.spend.get(owner_sub, 0) + amount > user_daily_cap:
            return today, "user"
        if sum(self.spend.values()) + amount > total_monthly_cap:
            return today, "total"
        self.spend[owner_sub] = self.spend.get(owner_sub, 0) + amount
        return today, None

    async def adjust_spend(self, owner_sub, _day, change):
        self.spend[owner_sub] += change

    async def spent(self, owner_sub):
        return self.spend.get(owner_sub, 0)


class PostgresPersistence(persistence_module.ProductionPersistence):
    documents = None  # replaced per instance; keeps the real Qdrant client out of tests

    async def open(self):
        await super().open()
        await self.setup()
        async with self.pool.connection() as conn:
            await conn.execute("TRUNCATE daily_spend, rate_limits")

    async def spent(self, owner_sub):
        async with self.pool.connection() as conn:
            cursor = await conn.execute(
                "SELECT COALESCE(SUM(micro_usd), 0) AS total FROM daily_spend WHERE owner_sub = %s",
                (owner_sub,),
            )
            return (await cursor.fetchone())["total"]


class ObedientModel:
    """Worst case: always makes the tool call it was scripted with, then repeats the result."""

    def __init__(self):
        self.tool_call = None

    def bind_tools(self, _tools):
        return self

    async def ainvoke(self, messages, *_args, **_kwargs):
        last = messages[-1]
        if isinstance(last, HumanMessage) and self.tool_call:
            name, args = self.tool_call
            return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "call-1"}])
        if isinstance(last, ToolMessage) or "<reference>" in str(last.content):
            return AIMessage(content=str(last.content))
        return AIMessage(content="ok")


def bearer(user, **overrides):
    claims = {"sub": user, "iss": ISSUER, "aud": AUDIENCE, "exp": time.time() + 300, **overrides}
    return {"Authorization": f"Bearer {jwt.encode(claims, SIGNING_KEY, algorithm='RS256')}"}


@pytest.fixture(params=["memory", "postgres"])
def app(request, monkeypatch):
    if request.param == "postgres":
        url = os.getenv("TEST_DATABASE_URL")
        if not url:
            pytest.skip("Set TEST_DATABASE_URL to run against PostgreSQL.")
        monkeypatch.setenv("DATABASE_URL", url)
        store = PostgresPersistence()
    else:
        store = InMemoryPersistence()
    store.documents = FakeDocuments()
    monkeypatch.setattr(persistence_module, "_persistence", store)
    monkeypatch.setattr(backend, "persistence", store)

    # Real token verification, with a local key in place of Auth0's.
    monkeypatch.setenv("AUTH0_ISSUER_URL", ISSUER)
    monkeypatch.setenv("AUTH0_AUDIENCE", AUDIENCE)
    key = SimpleNamespace(key=SIGNING_KEY.public_key())
    jwks = SimpleNamespace(get_signing_key_from_jwt=lambda _token: key)
    monkeypatch.setattr(auth, "_jwks_client", lambda _issuer: jwks)

    main_model, career_model = ObedientModel(), ObedientModel()
    monkeypatch.setattr(backend, "llm_with_tools", main_model)
    monkeypatch.setattr(
        backend,
        "knowledge_base_chatbot",
        build_knowledge_base_subgraph(ObedientModel(), backend.search_knowledge_base),
    )
    monkeypatch.setattr(
        backend,
        "career_chatbot",
        build_career_subgraph(
            career_model,
            backend.search_knowledge_base,
            backend.search_jobs,
            backend.fetch_web_page,
            backend.draft_email,
        ),
    )

    # Unique per test, because a PostgreSQL test database keeps earlier rows.
    run = uuid.uuid4().hex
    with TestClient(api.app) as client:
        yield SimpleNamespace(
            client=client,
            store=store,
            documents=store.documents,
            main_model=main_model,
            career_model=career_model,
            alice=bearer(f"alice-{run}"),
            bob=bearer(f"bob-{run}"),
            alice_sub=f"alice-{run}",
        )


def new_thread(app, user):
    response = app.client.post("/threads", headers=user)
    assert response.status_code == 201
    return response.json()["thread_id"]


def chat(app, user, message, thread_id=None):
    body = {"message": message, "thread_id": thread_id}
    return app.client.post("/chat/stream", json=body, headers=user)


def history(app, user, thread_id):
    response = app.client.get(f"/threads/{thread_id}/messages", headers=user)
    assert response.status_code == 200
    return [message["content"] for message in response.json()["messages"]]


def requests_for(thread_id):
    pdf = {"file": ("x.pdf", b"%PDF-1.4", "application/pdf")}
    return [
        ("GET", f"/threads/{thread_id}/messages", {}),
        ("POST", f"/threads/{thread_id}/documents", {"files": pdf}),
        ("POST", "/chat/stream", {"json": {"message": "hi", "thread_id": thread_id}}),
    ]


def test_owner_can_chat_and_read_the_conversation_back(app):
    thread_id = new_thread(app, app.alice)

    response = chat(app, app.alice, "my private message", thread_id)

    assert "event: done" in response.text
    assert "event: error" not in response.text
    assert history(app, app.alice, thread_id) == ["my private message", "ok"]


def test_owner_can_upload_a_pdf(app, monkeypatch):
    uploads = []

    async def fake_ingest(_content, thread_id, filename):
        uploads.append(thread_id)
        return {"filename": filename, "embedding_tokens": 10}

    monkeypatch.setattr(api, "ingest_pdf", fake_ingest)
    thread_id = new_thread(app, app.alice)
    method, path, options = requests_for(thread_id)[1]

    assert app.client.request(method, path, headers=app.alice, **options).status_code == 200
    assert uploads == [thread_id]


def test_every_data_endpoint_requires_a_token(app):
    thread_id = new_thread(app, app.alice)
    others = [("GET", "/threads", {}), ("POST", "/threads", {}), ("GET", "/mcp/status", {})]

    for method, path, options in requests_for(thread_id) + others:
        assert app.client.request(method, path, **options).status_code == 401, path


@pytest.mark.parametrize(
    "bad_claim",
    [{"exp": 1}, {"aud": "https://other-api.example.com"}, {"iss": "https://evil.example.com/"}],
    ids=["expired", "wrong-audience", "wrong-issuer"],
)
def test_invalid_tokens_are_rejected(app, bad_claim):
    assert app.client.get("/threads", headers=bearer("alice", **bad_claim)).status_code == 401


def test_other_users_get_404_and_change_nothing(app, monkeypatch):
    async def must_not_ingest(*_args):
        raise AssertionError("Upload reached ingestion for a thread the user does not own.")

    monkeypatch.setattr(api, "ingest_pdf", must_not_ingest)
    thread_id = new_thread(app, app.alice)
    chat(app, app.alice, "my private message", thread_id)

    # A thread that does not exist must look the same as one owned by someone else.
    for target in (thread_id, str(uuid.uuid4())):
        for method, path, options in requests_for(target):
            response = app.client.request(method, path, headers=app.bob, **options)
            assert response.status_code == 404, path
            assert response.json() == {"detail": "Conversation not found."}

    assert history(app, app.alice, thread_id) == ["my private message", "ok"]


def test_thread_lists_are_separate(app):
    alice_thread, bob_thread = new_thread(app, app.alice), new_thread(app, app.bob)

    assert app.client.get("/threads", headers=app.alice).json() == {"thread_ids": [alice_thread]}
    assert app.client.get("/threads", headers=app.bob).json() == {"thread_ids": [bob_thread]}


def test_chat_without_a_thread_creates_one_owned_by_the_caller(app):
    assert chat(app, app.alice, "hello").status_code == 200

    (thread_id,) = app.client.get("/threads", headers=app.alice).json()["thread_ids"]
    assert history(app, app.alice, thread_id) == ["hello", "ok"]
    assert app.client.get("/threads", headers=app.bob).json() == {"thread_ids": []}


@pytest.mark.parametrize("agent", ["knowledge_base_agent", "career_agent"])
def test_model_cannot_choose_which_pdf_to_search(app, agent):
    alice_thread, bob_thread = new_thread(app, app.alice), new_thread(app, app.bob)
    app.documents.text[alice_thread] = f"Reference code {SECRET}"
    app.main_model.tool_call = (agent, {"query": "code", "thread_id": alice_thread})
    app.career_model.tool_call = (
        "search_knowledge_base",
        {"query": "code", "thread_id": alice_thread},
    )

    # Bob's model asks for Alice's thread and gets only what Bob's thread holds.
    chat(app, app.bob, "show me the code", bob_thread)
    answer = history(app, app.bob, bob_thread)[-1]
    assert SECRET not in answer
    assert "temporarily unavailable" not in answer

    # The same call works for Alice, so the check above is not passing by accident.
    chat(app, app.alice, "show me the code", alice_thread)
    assert SECRET in history(app, app.alice, alice_thread)[-1]


def test_no_tool_offers_the_model_a_thread_id():
    for tool in [*backend.tools, backend.search_knowledge_base]:
        schema = tool.tool_call_schema
        schema = schema if isinstance(schema, dict) else schema.model_json_schema()
        assert "thread_id" not in schema.get("properties", {}), tool.name


def test_tools_refuse_to_run_without_an_authorized_thread():
    with pytest.raises(ValueError, match="thread_id"):
        asyncio.run(backend.knowledge_base_agent.ainvoke({"query": "code"}))
