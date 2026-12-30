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
from janitorbot.describe import MAX_TEXT_LENGTH, describe_samples, hidden_samples, pack_parts
from janitorbot.messages import ParsedMessage, parse_message
from janitorbot.models import FailedSample, MessageSource, Sample, SampleMeta, Verdict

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
    for expected in ("primary 0.1", "primary 0.2", "A/B test for message 1 ", "newer 0.8"):
        assert expected in replies
    assert replies.index("primary") < replies.index("newer")
    assert "test 0.9" not in replies


def test_search_finds_non_llm_check() -> None:
    """Verdicts reached without the LLM have no probability, only the verdict and reasoning."""
    regex = Verdict.spam_by("regex", "Matched spam regex: long")
    spam.record_checked_message(MessageSource(-1, 1, 0, 5), ParsedMessage(text=TEXT), regex)
    replies = run_search(TEXT)
    assert "\nVerdict: spam\nReasoning: Matched spam regex: long" in replies
    assert "probability" not in replies


def test_reused_samples_show_origin() -> None:
    """Reused samples are shown with their reasoning, and their original message when it changes."""

    async def prepare() -> spam.LLMInput:
        content = await spam.prepare_llm_content(ParsedMessage(text=TEXT))
        return spam.prepare_llm_input(content, "testing", cfg.llm)

    def cached() -> Verdict:
        result = D.cached_verdict(content.sp_hash, content.c_hash, cfg.llm.threshold)
        assert result is not None
        return result

    def describe(result: D.RecordResult) -> list[str]:
        (check,) = D.checks_by_id([result.check_id])
        return asyncio.run(search.describe_check(cast(Bot, AsyncMock()), check))

    content = asyncio.run(prepare())
    first = spam.record_checked_message(
        MessageSource(-1, 1, 0, 5), content, verdict("first", 0.1, 0.2)
    )
    second = spam.record_checked_message(
        MessageSource(-1, 2, 0, 5, edited_at=60), content, verdict("second", 0.3)
    )
    header, *samples = describe(second)
    assert "\nEdited at " in header
    assert samples == ["Reasoning: second 0.3"]

    # A fully cached check.
    reused = spam.record_checked_message(MessageSource(-1, 3, 0, 5), content, cached())
    header, *samples = describe(reused)
    assert header.startswith("Message 3 sent by")
    assert header.endswith("\nVerdict: not spam, probability 0.20")
    assert ["Reused from message 1 " in text for text in samples] == [True, False, False]
    assert ["Reused from message 2 " in text for text in samples] == [False, False, True]
    for text, reasoning in zip(samples, ("first 0.1", "first 0.2", "second 0.3"), strict=True):
        assert text.endswith(f"\nReasoning: {reasoning}")

    # A check that adds a fresh sample to the reused ones.
    mixed = Verdict.from_samples([*cached().samples, Sample(0.4, "fresh")], cfg.llm.threshold)
    resample = spam.record_checked_message(
        MessageSource(-1, 4, 0, 5), content, mixed, kind="resample"
    )
    _, *samples = describe(resample)
    assert sum("Reused from" in text for text in samples) == 2
    assert samples[-1] == "Sample 4/4: spam probability 0.40\nReasoning: fresh"

    # The original check has been purged, but the check reusing it hasn't.
    D.cursor.execute("UPDATE samples SET reasoning = NULL WHERE check_id = ?", [first.check_id])
    D.cursor.execute("UPDATE checks SET purged = TRUE WHERE check_id = ?", [first.check_id])
    _, *samples = describe(reused)
    assert [text.endswith("Reasoning: purged due to age") for text in samples] == [
        True,
        True,
        False,
    ]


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


@pytest.mark.parametrize(
    ("count", "hidden"),
    [(0, []), (1, []), (5, []), (6, []), (7, [2, 4]), (8, [2, 5]), (9, [2, 3, 5, 6])],
)
def test_hidden_samples(count: int, hidden: list[int]) -> None:
    """The 2 lowest, 2 highest and 1-2 median samples are shown, regardless of their order."""
    samples = [Sample(i / 10, "") for i in range(count)]
    for ordered in (samples, samples[::-1]):
        cached = Verdict(spam=False, reasoning="", samples=ordered, method="cached")
        result, description = hidden_samples(cached)
        assert [i for i, sample in enumerate(samples) if sample in result] == hidden
        assert description == ([f"{len(hidden)} more reused samples not shown."] if hidden else [])


def test_many_cached_samples_limited() -> None:
    """Evaluations and searches limit the samples of cached checks, but not of others."""

    async def prepare() -> spam.LLMInput:
        content = await spam.prepare_llm_content(ParsedMessage(text=TEXT))
        return spam.prepare_llm_input(content, "testing", cfg.llm)

    def describe(source: MessageSource, result: Verdict, failed_calls: int = 0) -> list[str]:
        check_id = spam.record_checked_message(source, content, result).check_id
        for _ in range(failed_calls):
            D.record_failed_call(check_id, FailedSample("bad", SampleMeta(latency_ms=1)))
        (check,) = D.checks_by_id([check_id])
        return asyncio.run(search.describe_check(cast(Bot, AsyncMock()), check))[1:]

    content = asyncio.run(prepare())
    fresh = verdict("old", *(i / 10 for i in range(1, 10)))
    assert len(describe_samples(fresh)) == 9
    assert len(describe(MessageSource(-1, 1, 0, 5), fresh)) == 9

    cached = D.cached_verdict(content.sp_hash, content.c_hash, cfg.llm.threshold)
    assert cached is not None
    for parts in (describe_samples(cached), describe(MessageSource(-1, 2, 0, 5), cached)):
        assert [part.split(":")[0] for part in parts[:-1]] == [
            f"Sample {i}/9" for i in (1, 2, 5, 8, 9)
        ]
        assert parts[-1] == "4 more reused samples not shown."

    # Failed calls of a cached check, e.g. a resample, are always shown and not counted as reused.
    parts = describe(MessageSource(-1, 3, 0, 5), cached, failed_calls=2)
    assert [part.split(":")[0] for part in parts[:-1]] == [
        *(f"Sample {i}/11" for i in (1, 2, 5, 8, 9)),
        "Sample 10/11 failed",
        "Sample 11/11 failed",
    ]
    assert parts[-1] == "4 more reused samples not shown."

    # Partly reused checks are shown in full.
    mixed = Verdict.from_samples([*cached.samples, Sample(0.31, "fresh")], cfg.llm.threshold)
    assert len(describe(MessageSource(-1, 4, 0, 5), mixed)) == 10


def test_pack_parts() -> None:
    long = "x" * (MAX_TEXT_LENGTH - 5)
    assert pack_parts(["a", "b", long, "abc", "abcd"]) == ["a\n\nb", f"{long}\n\nabc", "abcd"]
    assert pack_parts(["y" * 5000]) == ["y" * MAX_TEXT_LENGTH]
