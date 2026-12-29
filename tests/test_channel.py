"""Tests for message deletion helpers."""

import asyncio
from typing import cast

import pytest
from telegram import Bot
from telegram.error import BadRequest, Forbidden, TelegramError

from janitorbot import db as D
from janitorbot.channel import bulk_delete, delete_message


class FakeBot:
    """A bot whose deletions succeed, or raise the given error."""

    def __init__(self, error: TelegramError | None = None, bulk_result: bool = True) -> None:
        self.error = error
        self.bulk_result = bulk_result

    async def delete_message(self, chat_id: int, message_id: int) -> bool:
        if self.error:
            raise self.error
        return True

    async def delete_messages(self, chat_id: int, message_ids: list[int]) -> bool:
        if self.error:
            raise self.error
        return self.bulk_result


def actions() -> list[tuple[object, ...]]:
    """Return the recorded actions as (kind, result, chat_id, message_id, check_id, detail)."""
    D.cursor.execute(
        "SELECT kind, result, chat_id, message_id, check_id, detail FROM actions ORDER BY action_id"
    )
    return D.cursor.fetchall()


@pytest.mark.parametrize(
    ("error", "returned", "result", "detail"),
    [
        (None, None, "done", "spam"),
        (BadRequest("Message to delete not found"), None, "skipped", "already deleted"),
        (BadRequest("Message can't be deleted"), "Message can't be deleted", "failed",
         "Message can't be deleted"),
        (Forbidden("Forbidden: no rights"), "Forbidden: no rights", "failed",
         "Forbidden: no rights"),
    ],
)  # fmt: skip
def test_delete_message(
    error: TelegramError | None, returned: str | None, result: str, detail: str
) -> None:
    bot = cast(Bot, FakeBot(error))
    assert asyncio.run(delete_message(bot, -1, 10, "spam message", detail="spam")) == returned
    assert actions() == [("delete", result, -1, 10, None, detail)]


@pytest.mark.parametrize(
    ("bot", "expected"),
    [
        (FakeBot(), True),
        (FakeBot(bulk_result=False), False),
        (FakeBot(Forbidden("no rights")), False),
    ],
)
def test_bulk_delete(bot: FakeBot, expected: bool) -> None:
    ids = list(range(150))
    assert asyncio.run(bulk_delete(cast(Bot, bot), -1, ids, "messages")) is expected
    assert asyncio.run(bulk_delete(cast(Bot, bot), -1, [], "messages")) is True
