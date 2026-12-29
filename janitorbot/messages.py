#!/usr/bin/env python
#
# This is a Telegram bot that moderates chats with the help of an LLM.
#
# Copyright (C) 2026 PurkkaKoodari
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as
# published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

import re
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import cast

import httpx

from telegram import InlineKeyboardMarkup, Message, MessageEntity, User
from telegram.helpers import escape_markdown

from janitorbot.config import Rule, cfg
from janitorbot.log import logger
from janitorbot.models import MessageSource
from janitorbot.names import ChatName, UserName

# Commands accepted in admin DMs.
COMMANDS = frozenset({"evalpurpose", "reeval", "debug", "search"})

# A command line is either "/cmd args" (optionally "/cmd@bot args") or "cmd: args".
_COMMAND_RE = re.compile(
    r"(?:/(?P<slash>[a-z]+)(?:@\w+)?(?=\s|$)|(?P<colon>[a-z]+):)\s*(?P<args>.*)"
)


class OverrideError(Exception):
    """Invalid admin commands, replied to the sender."""


@dataclass(eq=False)
class ParsedMessage:
    """
    A message's text, attachment description and inline keyboard. For admin DMs, also the admin
    commands parsed from its leading lines, in which case the text is the remaining body.
    """

    purpose: str | None = None
    reevaluate: bool = False
    debug: bool = False
    search: bool = False
    text: str = ""
    media: str = ""
    keyboard: str = ""

    @property
    def has_overrides(self) -> bool:
        """Return True if any evaluation overrides are set."""
        return self.purpose is not None or self.reevaluate or self.debug

    @property
    def bare(self) -> bool:
        """Return True if the message has no text or attachments (besides any commands)."""
        return not self.text.strip() and not self.media

    def matches(self, rule: Rule) -> bool:
        """Return True if the message matches the channel forwarding ignore rule."""
        if rule.media is not None and bool(self.media) != rule.media:
            return False
        return bool(re.search(rule.regex, self.text, re.I))

    def combine(self, previous: "ParsedMessage | None") -> "ParsedMessage":
        """Return both sets of overrides together, preferring the current (later) set."""
        if not previous:
            return self
        # Search cancels any pending evaluation commands.
        if self.search:
            return self
        exclusive = self if self.reevaluate or self.debug else previous
        return ParsedMessage(
            purpose=self.purpose if self.purpose is not None else previous.purpose,
            reevaluate=exclusive.reevaluate,
            debug=exclusive.debug,
            # Evaluation commands cancel a pending search.
            search=previous.search and not self.has_overrides,
            text=self.text,
            media=self.media,
            keyboard=self.keyboard,
        )

    def describe_overrides(self) -> str:
        """Describe the applied overrides to the admin."""
        lines: list[str] = []
        if self.purpose is not None:
            lines.append(f'Overriding purpose to "{self.purpose}" for evaluation.')
        if self.reevaluate:
            lines.append("Ignoring cached verdicts and reevaluating.")
        if self.debug:
            lines.append("Showing LLM prompt instead of evaluating.")
        return "\n".join(lines)

    def parse_admin_commands(self) -> "ParsedMessage":
        """
        Return a copy with leading command lines parsed from an admin message. Evaluation commands
        can be given in any order; ``search`` takes the rest of the message as its content.
        """
        parsed = ParsedMessage(media=self.media, keyboard=self.keyboard)
        seen: set[str] = set()
        lines = self.text.split("\n")
        for index, line in enumerate(lines):
            match = _COMMAND_RE.fullmatch(line)
            name = match and (match["slash"] or match["colon"])
            if not match or name not in COMMANDS:
                # Treat rest of message as body.
                parsed.text = "\n".join(lines[index:])
                return parsed
            args = match["args"].strip()

            if name == "search":
                if parsed.has_overrides:
                    raise OverrideError("/search cannot be combined with evaluation commands.")
                parsed.search = True
                parsed.text = "\n".join(([args] if args else []) + lines[index + 1 :])
                return parsed

            if name in seen:
                raise OverrideError(f"/{name} was given more than once.")
            seen.add(name)

            if name == "evalpurpose":
                if not args:
                    raise OverrideError("Usage: /evalpurpose <purpose>")
                parsed.purpose = args
            elif args:
                raise OverrideError(f"/{name} does not take arguments.")
            elif name == "reeval":
                parsed.reevaluate = True
            else:
                parsed.debug = True

            if parsed.reevaluate and parsed.debug:
                raise OverrideError("/reeval and /debug cannot be combined.")
        return parsed


def markdown_link(label: str, url: str | None) -> str:
    """
    Format a Markdown ``[label](url)`` link, or just ``[label]`` without a URL. Only the structural
    Markdown characters needed to keep the link well-formed are escaped.
    """
    label = re.sub(r"([\\\[\]])", r"\\\1", label)
    if not url:
        return f"[{label}]"
    return f"[{label}]({escape_markdown(url, version=2, entity_type=MessageEntity.TEXT_LINK)})"


def expand_links(text: str, entities: Sequence[MessageEntity]) -> str:
    """
    Expand hidden-URL link entities (``text_link``) in ``text`` to Markdown ``[label](url)``.

    Telegram lets spammers hide a URL behind innocuous display text, so the raw message text
    never contains the actual link. Expanding these entities surfaces the URL to both the spam
    regexes and the LLM.
    """
    links = sorted(
        (e for e in entities if e.type == MessageEntity.TEXT_LINK and e.url),
        key=lambda e: e.offset,
    )
    if not links:
        return text
    # Entity offsets/lengths are UTF-16 code units (per the Bot API), so slice the UTF-16 encoding
    # rather than the Python string to stay correct for emoji and other non-BMP characters.
    utf16 = text.encode("utf-16-le")
    parts: list[str] = []
    last = 0
    for entity in links:
        start, end = entity.offset * 2, (entity.offset + entity.length) * 2
        # Leave non-link text verbatim so the existing plain-text regexes keep matching.
        parts.append(utf16[last:start].decode("utf-16-le"))
        parts.append(markdown_link(utf16[start:end].decode("utf-16-le"), entity.url))
        last = end
    parts.append(utf16[last:].decode("utf-16-le"))
    return "".join(parts)


def describe_keyboard(markup: InlineKeyboardMarkup | None) -> str:
    """
    Describe the buttons of an inline keyboard as Markdown links, one row per line. Buttons that
    don't open a URL only have their label.
    """
    if not markup:
        return ""
    rows: list[str] = []
    for row in markup.inline_keyboard:
        buttons: list[str] = []
        for button in row:
            target = button.web_app or button.login_url or button
            buttons.append(markdown_link(button.text, target.url))
        rows.append(" ".join(buttons))
    return "\n".join(rows)


def parse_message(msg: Message) -> ParsedMessage:
    """
    Return the message's text, with links expanded, attachment description and inline keyboard.
    """
    # Describe any attachments to the message.
    if msg.contact is not None:  # Contact → "contact: <name>"
        name = f"{msg.contact.first_name or ""} {msg.contact.last_name or ""}".strip()
        media_info = (
            f"The message contains a contact with the name:\n\n{name}"
            if name
            else "The message contains a contact."
        )
    elif msg.photo:  # photo → list[PhotoSize]
        media_info = "The message contains a photo."
    elif msg.video_note:  # VideoNote → "videonote"
        media_info = "The message contains a video note."
    elif (attachment := msg.effective_attachment) is not None:
        media_info = f"The message contains a {type(attachment).__name__.lower()}."
    else:
        media_info = ""

    # Expand link entities in the message to Markdown.
    if msg.text is not None:
        text = expand_links(msg.text, msg.entities)
    elif msg.caption is not None:
        text = expand_links(msg.caption, msg.caption_entities)
    else:
        text = ""

    # Spammers can hide a URL in the link preview instead of the text, so append it if missing.
    preview = msg.link_preview_options
    if preview and preview.url and str(preview.url) not in text:
        text += f"\n{preview.url}"

    return ParsedMessage(text=text, media=media_info, keyboard=describe_keyboard(msg.reply_markup))


def extract_mentions(msg: Message) -> list[str]:
    """
    Return the users and URLs mentioned in the message. Users are lowercase usernames or numeric
    user IDs, URLs include hidden link targets and the link preview URL.
    """
    types: list[str | None] = [
        MessageEntity.MENTION,
        MessageEntity.TEXT_MENTION,
        MessageEntity.URL,
        MessageEntity.TEXT_LINK,
    ]
    entities = msg.parse_entities(types) | msg.parse_caption_entities(types)
    mentions: list[str] = []
    for entity, text in entities.items():
        if entity.type == MessageEntity.TEXT_MENTION and entity.user:
            mentions.append(str(entity.user.id))
        elif entity.type == MessageEntity.MENTION:
            mentions.append(text.removeprefix("@").lower())
        elif entity.type == MessageEntity.TEXT_LINK and entity.url:
            mentions.append(entity.url)
        elif entity.type == MessageEntity.URL:
            mentions.append(text)
    preview = msg.link_preview_options
    if preview and preview.url:
        mentions.append(str(preview.url))
    return sorted(set(mentions))


def message_source(msg: Message) -> MessageSource:
    """Return the metadata of the message needed to record and act on spam."""
    sender = cast(User, msg.from_user)
    caller = msg.guest_bot_caller_user
    return MessageSource(
        chat_id=msg.chat.id,
        message_id=msg.message_id,
        timestamp=int(msg.date.timestamp()),
        sender_id=sender.id,
        caller_id=caller and caller.id,
        mentions=extract_mentions(msg),
        edited_at=int(msg.edit_date.timestamp()) if msg.edit_date else None,
        thread_id=msg.message_thread_id if msg.is_topic_message else None,
        chat_name=ChatName.from_chat(msg.chat),
        sender_name=UserName.from_user(sender),
    )


class _OGDescriptionParser(HTMLParser):
    """Minimal HTML parser that extracts the content of the first og:description meta tag."""

    def __init__(self) -> None:
        super().__init__()
        self.description: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "meta" or self.description is not None:
            return
        attrs_dict = dict(attrs)
        if attrs_dict.get("property") == "og:description":
            self.description = attrs_dict.get("content") or ""


async def fetch_tme_description(url: str) -> str:
    """Fetch the og:description meta tag of a t.me link, or "" if unavailable."""
    logger.info("Fetching description for link: %s", url)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(url)
            response.raise_for_status()
    except httpx.HTTPError as e:
        logger.warning("Failed to fetch og:description from %s: %s", url, e)
        return ""
    parser = _OGDescriptionParser()
    parser.feed(response.text)
    return (parser.description or "").strip()


# CJK spam is often very short, so always check messages containing CJK characters.
CJK_REGEX = re.compile(r"[\u4E00-\u9FFF]")
# Messages containing Cyrillic are often spam.
CYRILLIC_WORD_REGEX = re.compile(r"[\u0400-\u052F]{3,}")
TME_LINK_REGEX = re.compile(r"https?://t\.me/[^\s)\]]+")


async def llm_user_message(parsed: ParsedMessage) -> tuple[str, bool]:
    """Build the user message content to send to the LLM, embedding attachment info and any
    linked Telegram post description as an <attachments> tag and any inline keyboard as a
    <keyboard> tag, as described in the system prompt's <message_format> section.

    Return the user message and a boolean indicating if the message has enough data to be worth checking via LLM.
    """
    text = parsed.text
    media_info = parsed.media
    # Short-circuit the LLM check for short messages, as they are unlikely to be spam
    # and it's not worth the cost and false positives to check them.
    # A media with a description or an inline keyboard always gets forwarded to the LLM.
    # This is checked via formatting, as any media_info usually exceeds cfg.llm.min_length.
    viable = (
        len(text) >= cfg.llm.min_length
        or "\n\n" in media_info
        or ":" in media_info
        or bool(CJK_REGEX.search(text))
        or bool(parsed.keyboard)
    )

    tme_link = TME_LINK_REGEX.search(text)
    if tme_link:
        description = await fetch_tme_description(tme_link.group())
        if description:
            media_info = f"{media_info}\n\nThe message contains a Telegram link with the description:\n\n{description}".strip()
            # A Telegram link with a description always gets forwarded to the LLM.
            viable = True

    parts = [text.strip()] if text.strip() else []

    if media_info:
        parts.append(f"<attachments>{media_info}</attachments>")

    if parsed.keyboard:
        parts.append(f"<keyboard>{parsed.keyboard}</keyboard>")

    user_message = "\n\n".join(parts)
    return user_message, viable
