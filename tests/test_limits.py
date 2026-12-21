"""Rate limits and the OpenAI spending cap. Storage setup matches test_user_isolation.py."""

import asyncio
from dataclasses import replace

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from openai import RateLimitError

import api
import langgraph_backend as backend
import limits as limits_module
from limits import Limits, ReplyMeter
from test_user_isolation import app, chat, history, new_thread  # noqa: F401

PDF = {"file": ("x.pdf", b"%PDF-1.4", "application/pdf")}


class MeteredModel(BaseChatModel):
    """Runs LangChain's real callbacks and reports the token usage it is given."""

    input_tokens: int = 1_000
    output_tokens: int = 100
    failure: Exception | None = None
    loops: bool = False

    @property
    def _llm_type(self):
        return "metered"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.failure:
            raise self.failure
        total = self.input_tokens + self.output_tokens
        usage = {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": total,
        }
        call = {"name": "draft_email", "id": "c", "args": {"company": "A", "role": "B", "applicant_name": "C"}}
        message = AIMessage(content="ok", usage_metadata=usage, tool_calls=[call] if self.loops else [])
        return ChatResult(generations=[ChatGeneration(message=message)])


def set_limits(app, **changes):
    api.app.state.limits = replace(api.app.state.limits, **changes)


def spent(app, user_sub):
    return app.client.portal.call(app.store.spent, user_sub)


def test_chat_rate_limit_is_per_user_and_says_when_to_retry(app):
    set_limits(app, chats_per_minute=2)
    alice_thread, bob_thread = new_thread(app, app.alice), new_thread(app, app.bob)

    codes = [chat(app, app.alice, "hi", alice_thread).status_code for _ in range(6)]
    # The minute may roll over once mid-test, which can allow two more requests.
    assert codes[:2] == [200, 200]
    assert 429 in codes

    blocked = next(r for r in (chat(app, app.alice, "hi", alice_thread) for _ in range(4)) if r.status_code == 429)
    assert 1 <= int(blocked.headers["Retry-After"]) <= 60
    assert chat(app, app.bob, "hi", bob_thread).status_code == 200


def test_upload_and_new_thread_rate_limits(app, monkeypatch):
    async def fake_ingest(_content, _thread_id, filename):
        return {"filename": filename, "embedding_tokens": 10}

    monkeypatch.setattr(api, "ingest_pdf", fake_ingest)
    thread_id = new_thread(app, app.alice)
    set_limits(app, uploads_per_hour=1, new_threads_per_minute=1)

    uploads = [app.client.post(f"/threads/{thread_id}/documents", files=PDF, headers=app.alice) for _ in range(3)]
    threads = [app.client.post("/threads", headers=app.bob) for _ in range(3)]
    assert uploads[0].status_code == 200 and uploads[-1].status_code == 429
    assert "embedding_tokens" not in uploads[0].json()["document"]
    assert threads[0].status_code == 201 and threads[-1].status_code == 429


def test_reply_is_charged_its_real_cost(app, monkeypatch):
    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel())
    chat(app, app.alice, "hi", new_thread(app, app.alice))

    # 1,000 input tokens at $0.10 and 100 output tokens at $0.50 per million.
    assert spent(app, app.alice_sub) == 150


def test_daily_cap_blocks_only_that_user_and_saves_nothing(app, monkeypatch):
    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel(input_tokens=200_000))
    set_limits(app, reply_budget=50_000, user_daily_cap=60_000)
    alice_thread, bob_thread = new_thread(app, app.alice), new_thread(app, app.bob)

    assert chat(app, app.alice, "first", alice_thread).status_code == 200
    refused = chat(app, app.alice, "second", alice_thread)
    assert refused.status_code == 429
    assert "today's usage limit" in refused.json()["detail"]
    assert history(app, app.alice, alice_thread) == ["first", "ok"]
    assert chat(app, app.bob, "hi", bob_thread).status_code == 200


def test_monthly_cap_covers_all_users_and_uploads(app, monkeypatch):
    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel(input_tokens=300_000))
    set_limits(app, total_monthly_cap=60_000)
    alice_thread, bob_thread = new_thread(app, app.alice), new_thread(app, app.bob)

    assert chat(app, app.alice, "hi", alice_thread).status_code == 200
    assert chat(app, app.bob, "hi", bob_thread).status_code == 503
    upload = app.client.post(f"/threads/{bob_thread}/documents", files=PDF, headers=app.bob)
    assert upload.status_code == 503


def test_parallel_reservations_cannot_pass_the_cap_together(app):
    async def reserve_all():
        return await asyncio.gather(
            *(app.store.reserve_spend(app.alice_sub, 10, 50, 1_000) for _ in range(20))
        )

    results = app.client.portal.call(reserve_all)
    assert sum(refused_by is None for _day, refused_by in results) == 5
    assert spent(app, app.alice_sub) == 50


def test_a_looping_reply_is_stopped_at_its_budget(app, monkeypatch):
    # Each call costs 10,050 micro-dollars, so the fifth crosses the budget and no sixth runs.
    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel(input_tokens=100_000, loops=True))
    response = chat(app, app.alice, "loop", new_thread(app, app.alice))

    assert "too long to finish" in response.text
    assert spent(app, app.alice_sub) == 5 * 10_050


def test_call_refused_by_openai_is_free_but_an_unknown_failure_is_not(app, monkeypatch):
    refused = httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com"))
    thread_id = new_thread(app, app.alice)

    failure = RateLimitError("no quota", response=refused, body=None)
    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel(failure=failure))
    assert "event: error" in chat(app, app.alice, "hi", thread_id).text
    assert spent(app, app.alice_sub) == 0

    monkeypatch.setattr(backend, "llm_with_tools", MeteredModel(failure=TimeoutError()))
    chat(app, app.alice, "hi", thread_id)
    assert spent(app, app.alice_sub) == api.app.state.limits.reply_budget


def test_rejected_pdf_is_free(app, monkeypatch):
    async def reject(*_args):
        raise ValueError("No text chunks could be extracted from this PDF.")

    monkeypatch.setattr(api, "ingest_pdf", reject)
    thread_id = new_thread(app, app.alice)
    assert app.client.post(f"/threads/{thread_id}/documents", files=PDF, headers=app.alice).status_code == 422
    assert spent(app, app.alice_sub) == 0


def test_large_pdf_is_refused(app):
    big = {"file": ("x.pdf", b"0" * (api.MAX_PDF_BYTES + 1), "application/pdf")}
    thread_id = new_thread(app, app.alice)
    assert app.client.post(f"/threads/{thread_id}/documents", files=big, headers=app.alice).status_code == 413


def test_cancelled_call_is_charged_the_full_budget():
    meter = ReplyMeter(budget=50_000)
    meter.on_chat_model_start()
    meter.on_llm_error(asyncio.CancelledError())
    assert meter.charge() == 50_000


def test_bad_settings_stop_startup(monkeypatch):
    monkeypatch.setenv("USER_DAILY_LIMIT_USD", "0.01")
    with pytest.raises(RuntimeError, match="cover one full"):
        Limits.from_env()
    monkeypatch.setenv("USER_DAILY_LIMIT_USD", "-1")
    with pytest.raises(RuntimeError, match="greater than zero"):
        Limits.from_env()


def test_cache_and_long_context_prices():
    usage = {
        "input_tokens": 10_000,
        "output_tokens": 1_000,
        "input_token_details": {"cache_read": 4_000, "cache_creation": 2_000},
    }
    # 4,000 plain + 4,000 cached + 2,000 written input tokens, then output.
    assert limits_module.chat_cost(usage) == pytest.approx(400 + 40 + 250 + 500)

    long = {"input_tokens": 300_000, "output_tokens": 1_000}
    assert limits_module.chat_cost(long) == pytest.approx(30_000 * 2 + 500 * 1.5)


def test_chat_model_has_a_price():
    assert limits_module.CHAT_MODEL in limits_module.CHAT_PRICES
