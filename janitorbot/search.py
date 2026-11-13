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

from datetime import datetime
from typing import cast

from telegram import Bot, Message, MessageOriginChannel, MessageOriginUser

from janitorbot.config import cfg
from janitorbot.db import (
    CACHED_REASONING,
    RecordedCheck,
    find_checks,
    find_mirrored_checks,
    latest_uncached_check,
    text_hash,
)
from janitorbot.messages import ParsedMessage
from janitorbot.names import fetch_chat_name, fetch_user_name
from janitorbot.spam import prepare_llm_content


async def describe_check(bot: Bot, check: RecordedCheck, nested: bool = False) -> list[str]:
    """Describe a recorded check: a header and each LLM sample with its reasoning."""
    chat = await fetch_chat_name(bot, check.chat_id)
    sender = await fetch_user_name(bot, check.chat_id, check.user_id) if check.user_id else None
    by = f" by {sender}" if sender else ""
    date = datetime.fromtimestamp(check.timestamp).strftime("%Y-%m-%d %H:%M:%S")
    parts = [f"Message {check.message_id} sent{by} in {chat} at {date}"]
    if not nested:
        parts[0] += ": " + (
            "unknown" if not check.primary else "spam" if check.spam else "not spam"
        )

    if check.cached:
        original = latest_uncached_check(
            c_hash=cast(bytes, check.c_hash),
            sp_hash=check.sp_hash,
            before=check.check_id,
            primary_only=False,
        )
        if original and not original.cached:  # Should never be cached, but sanity check
            header, *reasoning = await describe_check(bot, original, nested=True)
            parts[0] += "\nCached reasoning used:\n" + header
            parts.extend(reasoning)
        else:
            parts[0] += "\nCached reasoning used, original not found."
    else:
        if check.purged:
            parts[0] += "\nReasoning has been purged due to age."
        if not check.llm_samples:
            if check.reasoning:
                parts[0] += f"\nReasoning: {check.reasoning}"
            else:
                parts[0] += "\nReasoning not available."
        for index, (prob, reasoning) in enumerate(check.llm_samples, 1):
            sample = (
                f"Sample {index}/{len(check.llm_samples)}: {prob:.2f}"
                if len(check.llm_samples) > 1
                else f"Spam probability: {prob:.2f}"
            )
            if not reasoning:
                sample += "\nReasoning not available, may be purged due to age"
            elif reasoning == CACHED_REASONING:
                sample += " (reused from an earlier check)"
            elif not check.purged:
                sample += f"\nReasoning: {reasoning}"
            parts.append(sample)

    return parts


async def reply_checks(bot: Bot, msg: Message, checks: list[RecordedCheck]) -> None:
    """
    Reply with the description of each check as separate messages.

    Cached verdicts are dropped if their message also has an uncached LLM verdict,
    otherwise described with their original.
    """
    messages_with_useful_checks = set(
        (check.chat_id, check.message_id)
        for check in checks
        if check.llm_samples and not check.purged and not check.cached
    )
    replies: list[str] = []
    for check in checks:
        if check.cached and (check.chat_id, check.message_id) in messages_with_useful_checks:
            continue
        parts = await describe_check(bot, check)
        for part in parts:
            if not replies or len(replies[-1]) + 2 + len(part) > 4095:
                replies.append(part[:4095])
            else:
                replies[-1] += f"\n\n{part}"
    for reply in replies:
        await msg.reply_text(reply)


async def search_forwarded(bot: Bot, msg: Message, parsed: ParsedMessage) -> bool:
    """
    Reply to a message forwarded by an admin with the recorded checks of the original message.

    Forwards from the CHANNEL are resolved to the mirrored source message. Others are matched on
    sender, send date and content, then without content in case the message was edited. Returns
    False if nothing matched, so the message should be simulated instead.
    """
    origin = msg.forward_origin
    assert origin is not None
    c_hash = (await prepare_llm_content(parsed)).c_hash

    if (
        isinstance(origin, MessageOriginChannel)
        and origin.chat.id == cfg.channel_forwarding.channel
    ):
        # The sender and date are the channel's, so only the mirrored message or content can match.
        checks = find_mirrored_checks(origin.message_id)
    else:
        # The sender is only known for users who allow linking forwards to their account.
        user_id = origin.sender_user.id if isinstance(origin, MessageOriginUser) else None
        timestamp = int(origin.date.timestamp())
        # Search with user + timestamp + content, or just the timestamp + content if user is hidden.
        checks = find_checks(user_id, timestamp, c_hash)
        if not checks and parsed.text:
            # No match with content hash, but there is text. Perhaps a link description changed.
            # Retry with (user +) timestamp + text-only hash.
            t_hash = text_hash(parsed.text)
            checks = find_checks(user_id, timestamp, t_hash, text_only=True)
        if not checks and user_id is not None:
            # User is visible, but still no content match. May be an edit we haven't seen.
            # Retry with just user + timestamp.
            checks = find_checks(user_id, timestamp, None)
            if checks:
                await msg.reply_text(
                    "Original spam check not found, showing messages/edits with that user and timestamp."
                )
    if not checks:
        # No match with timestamp. Try with just the content hash, which may match a different message,
        # but still produces a "search" result rather than a simulation.
        check = latest_uncached_check(c_hash=c_hash)
        if check:
            checks = [check]
            await msg.reply_text(
                "Original spam check not found, showing latest message with the same content."
            )
    if not checks:
        # Fall back to normal simulation.
        await msg.reply_text("No matching spam checks found, rechecking the message.")
        return False
    await reply_checks(bot, msg, checks)
    return True


async def search_text(bot: Bot, msg: Message, parsed: ParsedMessage) -> None:
    """
    Reply to a ``/search`` message with the latest uncached LLM check of the same content, or of
    the same text if the attachments differ, or failing that, the latest non-LLM verdict of the
    same text.
    """
    c_hash = (await prepare_llm_content(parsed)).c_hash
    check = latest_uncached_check(c_hash=c_hash)
    if check is None and parsed.text.strip():
        # No match with the same attachments, but perhaps the query is missing some or
        # a link description changed.
        t_hash = text_hash(parsed.text)
        check = latest_uncached_check(c_hash=t_hash, text_only=True)
        if check is None:
            # No LLM verdict, but the message may have been handled without the LLM.
            # If so, it will have no c_hash stored (as creating it may require fetching attachments).
            check = latest_uncached_check(c_hash=t_hash, text_only=True, llm_only=False)
    if check is None:
        await msg.reply_text("No matching spam checks found.")
        return
    await reply_checks(bot, msg, [check])
