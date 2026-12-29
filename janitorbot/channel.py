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

import time
from typing import cast

from telegram import (
    Bot,
    InlineKeyboardMarkup,
    InlineKeyboardButton,
    Message,
    User,
)
from telegram.error import BadRequest, TelegramError

from janitorbot.config import cfg
from janitorbot.db import (
    Mirror,
    add_mirror,
    delete_mirror_records,
    mirrors_of,
    record_action,
    record_deletions,
)
from janitorbot.log import logger
from janitorbot.messages import ParsedMessage

recent_senders: dict[int, float] = {}
recent_ignored: dict[int, float] = {}


class ReplyNotFound(Exception):
    pass


def make_keyboard(msg: Message) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("See message", url=msg.link),
                InlineKeyboardButton("Delete this", callback_data="delete:" + str(msg.message_id)),
            ]
        ]
    )


async def delete_message(
    bot: Bot,
    chat_id: int,
    message_id: int,
    what: str,
    *,
    check_id: int | None = None,
    detail: str | None = None,
) -> str | None:
    """
    Delete the message, recording the result. A message that no longer exists is recorded as
    skipped. Returns the error if the deletion failed.
    """
    try:
        await bot.delete_message(chat_id=chat_id, message_id=message_id)
    except BadRequest as ex:
        if "message to delete not found" not in str(ex).lower():
            return _record_failed_deletion(chat_id, message_id, what, check_id, ex)
        logger.info("%s already deleted", what.capitalize())
        record_action(
            "delete",
            "skipped",
            chat_id,
            message_id=message_id,
            check_id=check_id,
            detail="already deleted",
        )
        return None
    except TelegramError as ex:
        return _record_failed_deletion(chat_id, message_id, what, check_id, ex)
    record_action(
        "delete", "done", chat_id, message_id=message_id, check_id=check_id, detail=detail
    )
    return None


def _record_failed_deletion(
    chat_id: int, message_id: int, what: str, check_id: int | None, ex: TelegramError
) -> str:
    """Log and record a failed deletion of the message, and return the error."""
    logger.warning("Failed to delete %s", what, exc_info=True)
    record_action(
        "delete", "failed", chat_id, message_id=message_id, check_id=check_id, detail=str(ex)
    )
    return str(ex)


async def bulk_delete(bot: Bot, chat_id: int, message_ids: list[int], what: str) -> bool:
    """Delete the given messages in the chat. Telegram skips messages that no longer exist.

    Returns whether all deletion requests succeeded.
    """
    if not message_ids:
        return True
    logger.info("Deleting %d %s", len(message_ids), what)
    success = True
    for start in range(0, len(message_ids), 100):
        try:
            if not await bot.delete_messages(
                chat_id=chat_id, message_ids=message_ids[start : start + 100]
            ):
                logger.warning("Failed to delete %s", what)
                success = False
        except TelegramError:
            logger.warning("Failed to delete %s", what, exc_info=True)
            success = False
    return success


async def delete_from_channel(bot: Bot, channel_id: int, msg_ids: list[int]) -> bool:
    """Delete the given forwarded messages from the channel and the DB, recording the result.

    The DB records are kept if the deletion fails, so it can be retried. Returns whether the
    deletion succeeded.
    """
    if not msg_ids:
        return True
    success = await bulk_delete(bot, channel_id, msg_ids, "mirrored message(s) in channel")
    record_deletions(channel_id, msg_ids, success)
    if success:
        delete_mirror_records(channel_id, msg_ids)
    return success


async def delete_mirrors(bot: Bot, chat_id: int, message_ids: list[int]) -> None:
    """Delete the channel mirrors of the given messages in any channel they were mirrored to."""
    by_channel: dict[int, list[int]] = {}
    for mirror in mirrors_of(chat_id, message_ids):
        by_channel.setdefault(mirror.channel_id, []).append(mirror.channel_message_id)
    for channel_id, channel_message_ids in by_channel.items():
        await delete_from_channel(bot, channel_id, channel_message_ids)


async def forward_to_channel(bot: Bot, msg: Message, parsed: ParsedMessage) -> None:
    """
    Forward a spam-checked SOURCE message to the CHANNEL, applying ignore and recency heuristics.
    """
    global recent_senders, recent_ignored

    sender = cast(User, msg.from_user)

    # Ignore messages outside SOURCE chats.
    if msg.chat_id not in cfg.channel_forwarding.source or not cfg.channel_forwarding.channel:
        return

    # Ignore messages that have no text and no media, as they are unlikely to be useful.
    if parsed.bare:
        return

    # Ignore messages that match ignore rules, and mark the user as a dibser.
    if next(
        (rule for rule in cfg.channel_forwarding.ignore_rules if parsed.matches(rule)),
        None,
    ):
        recent_ignored[sender.id] = time.time()
        return

    # Ignore short messages that have no media from users who haven't sent
    # anything useful in a while, as they are unlikely to be useful either.
    for user, ts in list(recent_senders.items()):
        if ts < time.time() - cfg.channel_forwarding.ignore_recent_seconds:
            del recent_senders[user]
    if (
        sender.id not in recent_senders
        and not parsed.media
        and len(parsed.text) <= cfg.channel_forwarding.ignore_length_min_from_silent
    ):
        return

    # Ignore short messages that have no media from recently ignored users,
    # as they are likely to be follow-ups to the original ignored message.
    for user, ts in list(recent_ignored.items()):
        if ts < time.time() - cfg.channel_forwarding.ignore_recent_seconds:
            del recent_ignored[user]
    if (
        sender.id in recent_ignored
        and not parsed.media
        and len(parsed.text) <= cfg.channel_forwarding.ignore_length_min_from_ignored
    ):
        return

    recent_senders[sender.id] = time.time()

    channel_id = cfg.channel_forwarding.channel
    new_msg_id: int | None = None
    try:
        # If this message is a reply, try to find the corresponding message in the channel and reply to it.
        if not msg.reply_to_message:
            raise ReplyNotFound
        replied = next(
            (
                mirror
                for mirror in mirrors_of(msg.chat.id, [msg.reply_to_message.message_id])
                if mirror.channel_id == channel_id
            ),
            None,
        )
        if not replied:
            raise ReplyNotFound

        result = await msg.copy(
            chat_id=channel_id,
            reply_markup=make_keyboard(msg),
            reply_to_message_id=replied.channel_message_id,
        )
        new_msg_id = result.message_id
    except Exception as ex:
        # If the message is not a reply, or if we can't find the replied message in the channel, just post it without replying.
        if isinstance(ex, ReplyNotFound) or (
            isinstance(ex, BadRequest) and "replied message not found" in str(ex).lower()
        ):
            result = await msg.copy(
                chat_id=channel_id,
                reply_markup=make_keyboard(msg),
            )
            new_msg_id = result.message_id

    if new_msg_id:
        add_mirror(Mirror(channel_id, new_msg_id, msg.chat.id, msg.message_id, sender.id))


async def edit_in_channel(bot: Bot, msg: Message, parsed: ParsedMessage) -> None:
    """
    Apply an edit of a spam-checked message to its forwarded copies in any channel, even if the
    chat is no longer a SOURCE or the CHANNEL changed.
    """
    for mirror in mirrors_of(msg.chat.id, [msg.message_id]):
        await _edit_mirror(bot, mirror, msg, parsed)


async def _edit_mirror(bot: Bot, mirror: Mirror, msg: Message, parsed: ParsedMessage) -> None:
    """Apply an edit of a spam-checked message to one forwarded copy."""
    # If the message now matches an ignore rule with delete=True, delete it from the channel.
    if any(rule.delete and parsed.matches(rule) for rule in cfg.channel_forwarding.ignore_rules):
        await delete_from_channel(bot, mirror.channel_id, [mirror.channel_message_id])
        return

    # Otherwise, update the message in the channel to reflect the edit.
    try:
        if msg.text is not None:
            await bot.edit_message_text(
                chat_id=mirror.channel_id,
                message_id=mirror.channel_message_id,
                text=msg.text,
                entities=msg.entities,
                reply_markup=make_keyboard(msg),
            )
        elif msg.caption is not None:
            await bot.edit_message_caption(
                chat_id=mirror.channel_id,
                message_id=mirror.channel_message_id,
                caption=msg.caption,
                caption_entities=msg.caption_entities,
                reply_markup=make_keyboard(msg),
            )
    except BadRequest as ex:
        # Ignore errors about the message not being modified.
        if "message is not modified" in str(ex).lower():
            return
        # If the message was deleted from the channel, remove it from the DB.
        if "message to edit not found" in str(ex).lower():
            delete_mirror_records(mirror.channel_id, [mirror.channel_message_id])
            return
        raise
