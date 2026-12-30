"""Tests for the replies to admin searches and evaluations."""

import asyncio
from datetime import datetime, timezone
from typing import cast
from unittest.mock import AsyncMock

import pytest
from telegram import Bot, Chat, Message, User

from janitorbot import db as D
from janitorbot import search, spam
from janitorbot.config import cfg
from janitorbot.describe import MAX_TEXT_LENGTH, pack_parts
from janitorbot.messages import ParsedMessage, parse_message
from janitorbot.models import MessageSource, Sample, Verdict

ADMIN = 1
TEXT = "this message is long enough for the LLM"


def verdict(name: str, *probs: float) -> Verdict:
    """Return an LLM verdict whose sample reasonings consist of the name and probability."""
    return Verdict.from_samples((Sample(p, f"{name} {p}") for p in probs), cfg.llm.threshold)


def run_search(text: str) -> str:
    """Return the replies to a /search for the text."""
    msg = AsyncMock()
    asyncio.run(
        search.search_text(cast(Bot, AsyncMock()), msg, ParsedMessage(search=True, text=text))
    )
    return "\n---\n".join(call.args[0] for call in msg.reply_text.await_args_list)


def test_search_includes_latest_a_b_test() -> None:
    async def prepare() -> spam.LLMContent:
        return await spam.prepare_llm_content(ParsedMessage(text=TEXT))

    content = asyncio.run(prepare())
    source = MessageSource(-1, 1, 0, 5)
    spam.record_checked_message(source, content, verdict("test", 0.9), "a_b_test")
    assert run_search(TEXT) == "No matching spam checks found."

    spam.record_checked_message(source, content, verdict("primary", 0.1, 0.2))
    spam.record_checked_message(source, content, verdict("newer", 0.8), "a_b_test")
    replies = run_search(TEXT)
    for expected in ("primary 0.1", "primary 0.2", "A/B test: spam", "newer 0.8"):
        assert expected in replies
    assert replies.index("primary") < replies.index("newer")
    assert "test 0.9" not in replies


@pytest.mark.parametrize("a_spam", [False, True])
@pytest.mark.parametrize("b_spam", [False, True])
def test_evaluation_shows_all_samples(
    monkeypatch: pytest.MonkeyPatch, a_spam: bool, b_spam: bool
) -> None:
    """Evaluations show all samples of both sides, also when both verdicts are cached."""
    monkeypatch.setattr(cfg.llm.a_b_test, "model", "test/other")

    async def llm_check(*_: object, **kwargs: object) -> Verdict:
        is_b = "llm_cfg" in kwargs
        probs = (0.7, 0.8, 0.9) if (b_spam if is_b else a_spam) else (0.1, 0.2, 0.3)
        return verdict("B" if is_b else "A", *probs)

    llm = AsyncMock(side_effect=llm_check)
    monkeypatch.setattr(spam, "llm_check", llm)

    async def evaluate(message_id: int) -> str:
        bot = AsyncMock()
        bot.send_message.return_value.message_id = 100
        msg = Message(
            message_id,
            datetime.now(timezone.utc),
            Chat(ADMIN, "private"),
            from_user=User(ADMIN, "admin", False),
            text=TEXT,
        )
        tasks = asyncio.all_tasks()
        assert await spam.check_spam(cast(Bot, bot), msg, parse_message(msg)) != a_spam
        await asyncio.gather(*(asyncio.all_tasks() - tasks))
        assert all(call.kwargs["chat_id"] == ADMIN for call in bot.send_message.await_args_list)
        return "\n---\n".join(call.kwargs["text"] for call in bot.send_message.await_args_list)

    for message_id in (1, 2):
        replies = asyncio.run(evaluate(message_id))
        for side, is_spam in (("A", a_spam), ("B", b_spam)):
            for prob in (0.7, 0.8, 0.9) if is_spam else (0.1, 0.2, 0.3):
                assert replies.count(f"Reasoning: {side} {prob}") == 1
        assert f"verdicts {"agree" if a_spam == b_spam else "differ"}" in replies
        assert ("cached" in replies) == (message_id == 2)
    assert llm.await_count == 2


def test_pack_parts() -> None:
    long = "x" * (MAX_TEXT_LENGTH - 5)
    assert pack_parts(["a", "b", long, "abc", "abcd"]) == ["a\n\nb", f"{long}\n\nabc", "abcd"]
    assert pack_parts(["y" * 5000]) == ["y" * MAX_TEXT_LENGTH]
