"""Per-user rate limits and an OpenAI spending cap, both counted in PostgreSQL.

Money is stored in micro-dollars (1 USD = 1,000,000). Each request reserves its
maximum budget before calling OpenAI and is corrected to the real cost afterwards,
so simultaneous requests cannot slip past the cap together.
"""

import logging
import math
import os
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Any

import anyio
import tiktoken
from fastapi import HTTPException
from langchain_core.callbacks import BaseCallbackHandler
from openai import APIStatusError

from persistence import get_persistence

# To change the chat model, change this name, add its prices below, and check that
# the ChatOpenAI options in langgraph_backend.py suit it.
CHAT_MODEL = "gpt-6-luna"
EMBEDDING_MODEL = "text-embedding-3-small"

# USD per million tokens, which is the same number as micro-dollars per token.
# Source: https://developers.openai.com/api/docs/pricing (checked 2026-12-21)
CHAT_PRICES = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "cache_write": 0.125, "output": 0.50}
}
# Above this many input tokens, OpenAI charges 2x for all input and 1.5x for output.
LONG_CONTEXT_TOKENS = 272_000
EMBEDDING_PRICES = {"text-embedding-3-small": 0.02}

MAX_PDF_TOKENS = 1_000_000

logger = logging.getLogger("chatbot.limits")


def embedding_cost(tokens: int) -> int:
    return math.ceil(tokens * EMBEDDING_PRICES[EMBEDDING_MODEL])


def chat_cost(usage: dict[str, Any]) -> float:
    prices = CHAT_PRICES[CHAT_MODEL]
    details = usage.get("input_token_details") or {}
    cached = details.get("cache_read") or 0
    written = details.get("cache_creation") or 0
    input_cost = (
        (usage["input_tokens"] - cached - written) * prices["input"]
        + cached * prices["cached_input"]
        + written * prices["cache_write"]
    )
    output_cost = usage["output_tokens"] * prices["output"]
    if usage["input_tokens"] > LONG_CONTEXT_TOKENS:
        return input_cost * 2 + output_cost * 1.5
    return input_cost + output_cost


def count_embedding_tokens(texts: Iterable[str]) -> int:
    encoding = tiktoken.encoding_for_model(EMBEDDING_MODEL)
    return sum(len(encoding.encode_ordinary(text)) for text in texts)


def _positive(name: str, default: str) -> float:
    value = float(os.getenv(name, "").strip() or default)
    if not (math.isfinite(value) and value > 0):
        raise RuntimeError(f"{name} must be a number greater than zero.")
    return value


@dataclass(frozen=True)
class Limits:
    chats_per_minute: int
    uploads_per_hour: int
    new_threads_per_minute: int
    reply_budget: int  # micro-dollars, like the two caps below
    user_daily_cap: int
    total_monthly_cap: int

    @classmethod
    def from_env(cls) -> "Limits":
        limits = cls(
            chats_per_minute=math.ceil(_positive("CHAT_LIMIT_PER_MINUTE", "10")),
            uploads_per_hour=math.ceil(_positive("UPLOAD_LIMIT_PER_HOUR", "10")),
            new_threads_per_minute=math.ceil(_positive("NEW_THREAD_LIMIT_PER_MINUTE", "10")),
            reply_budget=round(_positive("REPLY_BUDGET_USD", "0.05") * 1_000_000),
            user_daily_cap=round(_positive("USER_DAILY_LIMIT_USD", "0.50") * 1_000_000),
            total_monthly_cap=round(_positive("TOTAL_MONTHLY_LIMIT_USD", "10") * 1_000_000),
        )
        largest_request = max(limits.reply_budget, embedding_cost(MAX_PDF_TOKENS))
        if min(limits.user_daily_cap, limits.total_monthly_cap) < largest_request:
            raise RuntimeError(
                "USER_DAILY_LIMIT_USD and TOTAL_MONTHLY_LIMIT_USD must each cover one full "
                f"request (${largest_request / 1_000_000:.2f}), or every request is refused."
            )
        return limits


async def enforce_rate_limit(owner_sub: str, action: str, limit: int, window_seconds: int) -> None:
    retry_after = await get_persistence().count_request(owner_sub, action, limit, window_seconds)
    if retry_after:
        raise HTTPException(
            status_code=429,
            detail=f"Too many requests. Please try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


@dataclass
class Reservation:
    owner_sub: str
    day: date
    amount: int

    async def settle(self, actual: int) -> None:
        """Replace the reserved amount with the real cost.

        Shielded, because this also runs after the browser has disconnected. If it
        fails, the full reservation stays charged, so spending is never undercounted.
        """
        with anyio.CancelScope(shield=True):
            try:
                await get_persistence().adjust_spend(self.owner_sub, self.day, actual - self.amount)
            except Exception:
                logger.exception("spend_settlement_failed")


async def reserve_spend(owner_sub: str, amount: int, limits: Limits) -> Reservation:
    day, refused_by = await get_persistence().reserve_spend(
        owner_sub, amount, limits.user_daily_cap, limits.total_monthly_cap
    )
    if refused_by == "user":
        raise HTTPException(
            status_code=429,
            detail="You have reached today's usage limit. It resets at midnight UTC.",
        )
    if refused_by == "total":
        raise HTTPException(
            status_code=503, detail="The assistant has reached its monthly usage limit."
        )
    return Reservation(owner_sub, day, amount)


class ReplyBudgetExceeded(RuntimeError):
    pass


class ReplyMeter(BaseCallbackHandler):
    """Adds up one reply's model calls, sub-agents included, and stops it over budget."""

    raise_error = True  # let ReplyBudgetExceeded stop the run instead of being logged
    run_inline = True  # stay on the event loop, so the counters need no lock

    def __init__(self, budget: int) -> None:
        self.budget = budget
        self.cost = 0.0
        self.unfinished_calls = 0
        self.exceeded = False

    def on_chat_model_start(self, *_args: Any, **_kwargs: Any) -> None:
        if self.cost >= self.budget:
            self.exceeded = True
            raise ReplyBudgetExceeded("This reply used its whole budget.")
        self.unfinished_calls += 1

    def on_llm_end(self, response: Any, **_kwargs: Any) -> None:
        usage = getattr(response.generations[0][0].message, "usage_metadata", None)
        if not usage:
            return
        self.cost += chat_cost(usage)
        self.unfinished_calls -= 1

    def on_llm_error(self, error: BaseException, **_kwargs: Any) -> None:
        if isinstance(error, APIStatusError):  # OpenAI refused the call, so it was free
            self.unfinished_calls -= 1

    def charge(self) -> int:
        """A cancelled call reports no usage, so assume it used the whole budget."""
        cost = math.ceil(self.cost)
        return max(cost, self.budget) if self.unfinished_calls else cost
