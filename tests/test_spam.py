"""Tests for spam check recording helpers."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock

import pytest
from openrouter.components import GenerationResponseData
from pydantic import ValidationError
from telegram import (
    Bot,
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    MessageOriginHiddenUser,
    User,
)
from telegram.error import BadRequest

from janitorbot import db as D
from janitorbot import spam
from janitorbot.config import EstablishedUserConfig
from janitorbot.llm import LLMError
from janitorbot.messages import parse_message
from janitorbot.models import FailedSample, MessageSource, SampleMeta
from janitorbot.names import UserName


def test_generation_stats_recorded_when_looked_up() -> None:
    async def lookup(generation_id: str) -> GenerationResponseData | None:
        if generation_id == "gen-3":
            return None
        stats = SimpleNamespace(provider_name=f"provider of {generation_id}", total_cost=0.001)
        return cast(GenerationResponseData, stats)

    def meta(generation_id: str) -> SampleMeta:
        task = asyncio.create_task(lookup(generation_id))
        return SampleMeta(latency_ms=1, generation_id=generation_id, stats=task)

    async def run() -> int:
        check_id = D.start_check(MessageSource(-1, 1, 0, 5))
        src = MessageSource(-1, 1, 0, 5, check_id=check_id)
        failure = FailedSample("bad", meta("gen-1"))
        spam.record_llm_error(src, cast(LLMError, SimpleNamespace(failed_sample=failure)))
        content = spam.LLMContent(
            text="hello", user_message="hello", c_hash=D.content_hash("hello"), llm_viable=True
        )
        record = spam.sample_recorder(src, content)
        record(0.1, "r", meta("gen-2"))
        # A sample whose lookup found nothing.
        record(0.2, "r", meta("gen-3"))
        # Let the lookups and recording run.
        for _ in range(10):
            await asyncio.sleep(0)
        return check_id

    check_id = asyncio.run(run())
    D.cursor.execute("""
        SELECT check_id, generation_id, provider, cost FROM samples ORDER BY sample_id
        """)
    assert D.cursor.fetchall() == [
        (check_id, "gen-1", "provider of gen-1", 0.001),
        (check_id, "gen-2", "provider of gen-2", 0.001),
        (check_id, "gen-3", None, None),
    ]
    # The pending check got the sampled content's hashes.
    D.cursor.execute("SELECT content_hash FROM checks WHERE check_id = ?", [check_id])
    assert D.cursor.fetchall() == [(D.content_hash("hello"),)]


@pytest.mark.parametrize(
    ("forwarded", "via_bot", "keyboard", "enabled", "spam_expected"),
    [
        (True, True, True, True, True),
        (False, True, True, True, False),
        (True, False, True, True, False),
        (True, True, False, True, False),
        (True, True, True, False, False),
    ],
)
def test_forwarded_via_bot_keyboard(
    monkeypatch: pytest.MonkeyPatch,
    forwarded: bool,
    via_bot: bool,
    keyboard: bool,
    enabled: bool,
    spam_expected: bool,
) -> None:
    now = datetime.now(timezone.utc)
    markup = InlineKeyboardMarkup([[InlineKeyboardButton("Win", url="https://example.com")]])
    msg = Message(
        1,
        now,
        Chat(-2, "supergroup", title="chat"),
        from_user=User(5, "user", False),
        text="this message is long enough for the LLM",
        forward_origin=MessageOriginHiddenUser(now, "someone") if forwarded else None,
        via_bot=User(6, "bot", True, username="some_bot") if via_bot else None,
        reply_markup=markup if keyboard else None,
    )
    act = AsyncMock()
    llm = AsyncMock(return_value=spam.Verdict(spam=False, reasoning="fine"))
    monkeypatch.setattr(spam, "attempt_delete_ban", act)
    monkeypatch.setattr(spam, "llm_check", llm)
    monkeypatch.setattr(spam.cfg.spam, "via_bot_forwarded_with_keyboard", enabled)

    not_spam = asyncio.run(spam.check_spam(cast(Bot, AsyncMock()), msg, parse_message(msg)))

    assert not_spam != spam_expected
    assert llm.await_count == (0 if spam_expected else 1)
    if spam_expected:
        assert act.await_args is not None
        assert act.await_args.args[3].method == "via_bot_keyboard"
    else:
        act.assert_not_awaited()


def ban_or_warn(
    monkeypatch: pytest.MonkeyPatch, bot: AsyncMock, sender_name: UserName, spam_count: int = 1
) -> tuple[str | None, list[tuple[str, str]]]:
    """
    Run ban_unless_established for an established user with the number of recent spam messages.
    Return its result and the recorded results and details of bans.
    """
    monkeypatch.setattr(spam, "is_established_user", lambda user_id: True)
    monkeypatch.setattr(spam, "recent_spam_count", lambda user_id: spam_count)
    monkeypatch.setattr(spam.cfg, "admin_name", "Tom & Co")
    source = MessageSource(-2, 1, 0, 5, thread_id=7, sender_name=sender_name)
    check_id = D.start_check(source)
    result = asyncio.run(spam.ban_unless_established(cast(Bot, bot), source, 5, check_id))
    D.cursor.execute("SELECT result, detail FROM actions WHERE kind = 'ban'")
    return result, D.cursor.fetchall()


@pytest.mark.parametrize(
    ("name", "mention"),
    [
        (UserName(5, "handle", "Name"), "@handle"),
        (UserName(5, None, "A <b>"), '<a href="tg://user?id=5">A &lt;b&gt;</a>'),
        (UserName(5, None, None), '<a href="tg://user?id=5">5</a>'),
    ],
)
def test_established_user_warned(
    monkeypatch: pytest.MonkeyPatch, name: UserName, mention: str
) -> None:
    monkeypatch.setattr(spam.cfg.established_user, "warning_message", "{user}: ask {admin_name}")
    bot = AsyncMock()
    result, actions = ban_or_warn(monkeypatch, bot, name)
    assert result == "(established user, not banned, warned)"
    assert actions == [("skipped", "established, warned")]
    bot.ban_chat_member.assert_not_awaited()
    sent = bot.send_message.await_args.kwargs
    assert sent["chat_id"] == -2
    assert sent["message_thread_id"] == 7
    assert sent["text"] == f"{mention}: ask Tom &amp; Co"
    assert sent["parse_mode"] == "HTML"
    # The warning must never be visible to others.
    assert sent["ephemeral_message_parameters"].receiver_user_id == 5


def test_established_user_warning_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spam.cfg.established_user, "warning_message", "{user}: ask {admin_name}")
    bot = AsyncMock()
    bot.send_message.side_effect = BadRequest("nope")
    result, actions = ban_or_warn(monkeypatch, bot, UserName(5, "handle", None))
    assert result == "(established user, not banned, failed to warn: nope)"
    assert actions[0][0] == "skipped"
    bot.ban_chat_member.assert_not_awaited()


def test_established_user_warning_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(spam.cfg.established_user, "warning_message", "")
    bot = AsyncMock()
    result, _ = ban_or_warn(monkeypatch, bot, UserName(5, "handle", None))
    assert result == "(established user, not banned)"
    bot.send_message.assert_not_awaited()


def test_established_user_banned_without_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    bot = AsyncMock()
    result, _ = ban_or_warn(monkeypatch, bot, UserName(5, "handle", None), spam_count=3)
    assert result is None
    bot.ban_chat_member.assert_awaited_once()
    bot.send_message.assert_not_awaited()


@pytest.mark.parametrize("template", ["no mention", "{{user}}", "{user} {other}", "{user} {", "{}"])
def test_invalid_warning_message(template: str) -> None:
    with pytest.raises(ValidationError):
        EstablishedUserConfig(warning_message=template)
