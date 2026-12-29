"""Tests for message parsing and LLM input preparation."""

import asyncio
from datetime import datetime, timezone

from telegram import (
    Chat,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    PhotoSize,
    WebAppInfo,
)

from janitorbot.messages import ParsedMessage, llm_user_message, parse_message

KEYBOARD = InlineKeyboardMarkup(
    [
        [
            InlineKeyboardButton("Win [now]", url="https://example.com/a(b)"),
            InlineKeyboardButton("App", web_app=WebAppInfo("https://example.com/app")),
        ],
        [InlineKeyboardButton("Vote", callback_data="vote")],
    ]
)
DESCRIPTION = "[Win \\[now\\]](https://example.com/a(b\\)) [App](https://example.com/app)\n[Vote]"


def make_message(
    text: str | None = None,
    photo: list[PhotoSize] | None = None,
    reply_markup: InlineKeyboardMarkup | None = None,
) -> Message:
    """Return a group message with the given content."""
    return Message(
        1,
        datetime.now(timezone.utc),
        Chat(-1, "supergroup"),
        text=text,
        photo=photo,
        reply_markup=reply_markup,
    )


def test_keyboard_in_user_message() -> None:
    parsed = parse_message(make_message("hi", reply_markup=KEYBOARD))
    assert parsed.keyboard == DESCRIPTION
    # Even a short message is worth checking with a keyboard.
    assert asyncio.run(llm_user_message(parsed)) == (
        f"hi\n\n<keyboard>{DESCRIPTION}</keyboard>",
        True,
    )


def test_keyboard_after_attachments() -> None:
    photo = [PhotoSize("id", "unique", 1, 1)]
    parsed = parse_message(make_message(photo=photo, reply_markup=KEYBOARD))
    user_message, _ = asyncio.run(llm_user_message(parsed))
    assert user_message == (
        "<attachments>The message contains a photo.</attachments>\n\n"
        f"<keyboard>{DESCRIPTION}</keyboard>"
    )


def test_no_keyboard() -> None:
    parsed = parse_message(make_message("hi"))
    assert asyncio.run(llm_user_message(parsed)) == ("hi", False)


def test_keyboard_kept_with_admin_commands() -> None:
    parsed = ParsedMessage(text="/reeval\nhi", keyboard="[Vote]").parse_admin_commands()
    assert parsed.reevaluate and parsed.keyboard == "[Vote]"
    combined = ParsedMessage(text="hi", keyboard="[Vote]").combine(ParsedMessage(debug=True))
    assert combined.debug and combined.keyboard == "[Vote]"
