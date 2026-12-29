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

import asyncio, glob, importlib.util, os, sys, threading, time
from html import escape
from importlib.abc import Loader
from importlib.machinery import ModuleSpec
from typing import Any, cast

from pydantic import ValidationError
from telegram import Bot, Message, Update, User
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    filters,
)

from janitorbot.channel import delete_message, edit_in_channel, forward_to_channel
from janitorbot.commands import (
    AdminFilter,
    Context,
    handle_admin,
    handle_callback_query,
    handle_chats,
    handle_deletejoins,
    handle_hello,
    handle_help,
    handle_mode,
    handle_moderate,
    handle_purpose,
    handle_unadmin,
    handle_unmoderate,
    set_admin_commands,
)
from janitorbot.config import cfg
from janitorbot.db import (
    chat_deletes_join_leave,
    effective_admins,
    effective_member_chats,
    effective_moderated_chats,
    effective_spam_checked_chats,
    purge_old_reasonings,
    record_join,
)
from janitorbot.log import logger, message_logging
from janitorbot.messages import OverrideError, ParsedMessage, parse_message
from janitorbot.models import MessageSource
from janitorbot.state import (
    PENDING_TIMEOUT_MINUTES,
    clear_pending,
    get_pending,
    set_pending,
)
from janitorbot.search import search_forwarded, search_text
from janitorbot.spam import check_spam


async def process_admin_commands(context: Context, msg: Message) -> ParsedMessage | None:
    """
    Parse the message. In admin DMs, also handle its leading command lines and the admin's pending
    commands.

    Returns the parsed message with any evaluation overrides to spam check, or None if the message
    was fully handled.
    """
    parsed = parse_message(msg)

    # Commands only affect admin DMs.
    if msg.chat.type != "private" or msg.chat.id not in effective_admins():
        return parsed

    # Admin DMs always have user data present.
    user_data = cast(dict[Any, Any], context.user_data)

    # Forwarded content never contains commands.
    if not msg.forward_origin:
        try:
            parsed = parsed.parse_admin_commands()
        except OverrideError as e:
            await msg.reply_text(str(e), do_quote=True)
            return None

    parsed = parsed.combine(get_pending(user_data))

    clear_pending(user_data)
    if parsed.search:
        if parsed.bare:
            # Search without a message: store and wait for the next message to apply the search to.
            set_pending(user_data, parsed)
            await msg.reply_text(
                f"Send the message content to search for within {PENDING_TIMEOUT_MINUTES} minutes.",
                do_quote=True,
            )
        else:
            # Search with a message.
            await search_text(context.bot, msg, parsed)
        # With /search, never simulate. The admin clearly intends to only search previous verdicts.
        return None
    elif parsed.has_overrides and parsed.bare:
        # Overrides without a body: store and wait for the next message to apply them to.
        set_pending(user_data, parsed)
        await msg.reply_text(
            f"{parsed.describe_overrides()}\n"
            f"This will apply to your next message within {PENDING_TIMEOUT_MINUTES} minutes.",
            do_quote=True,
        )
        return None
    elif msg.forward_origin and not parsed.has_overrides:
        # With no overrides, search for forwarded messages. If no recorded verdict was found for
        # the forwarded message, fall back to simulation.
        if await search_forwarded(context.bot, msg, parsed):
            return None

    if parsed.has_overrides:
        await msg.reply_text(parsed.describe_overrides()[:4095], do_quote=True)
    return parsed


async def process_message(context: Context, msg: Message):
    """
    Route an incoming message: handle the bot being added to a chat, run spam checks, and
    forward the message to the CHANNEL only once it has passed all spam checks.
    """
    sender = cast(User, msg.from_user)

    # If the bot was just added to a new chat, check if it's a chat we want to be in.
    if msg.new_chat_members and any(user.id == context.bot.id for user in msg.new_chat_members):
        # If the chat is not known and the person who added the bot is not an admin, leave the chat.
        if msg.chat.id not in effective_member_chats() and sender.id not in effective_admins():
            await msg.chat.leave()
        elif sender.id in effective_admins():
            # Otherwise, send the chat id to the admins so they can add it to the config.
            monitor = cfg.chats.monitor or sender.id
            await context.bot.send_message(
                chat_id=monitor,
                text=f'{escape(sender.name)} added the bot to a new chat "{escape(msg.chat.effective_name or "")}" (ID <code>{msg.chat.id}</code>).',
                parse_mode="HTML",
            )
        return

    if msg.chat.id not in effective_spam_checked_chats():
        # If the source chat is a private chat, reply with instructions.
        if msg.chat.type == "private":
            await msg.reply_text(
                text=f"Hello! This bot is for moderating groups.\n\nPlease talk to {cfg.admin_name} if you want to use this instance.\n\nSource code: https://github.com/PurkkaKoodari/janitor",
            )
        # Ignore messages from unknown chats.
        return

    # Record joins for determining established users and optionally delete join/leave messages,
    # but don't process them further.
    if msg.new_chat_members or msg.left_chat_member:
        if msg.new_chat_members:
            record_join(
                MessageSource(msg.chat.id, msg.message_id, int(msg.date.timestamp()), sender.id),
                [member.id for member in msg.new_chat_members],
            )
        if msg.chat.id in effective_moderated_chats() and chat_deletes_join_leave(msg.chat.id):
            await delete_message(
                context.bot,
                msg.chat.id,
                msg.message_id,
                "join/leave message",
                detail="join/leave message",
            )
        return

    # Parse the message and handle commands in admin DMs.
    parsed = await process_admin_commands(context, msg)
    if parsed is None:
        return

    # Check for spam and react to it. If the message is likely spam, don't process it further.
    if not await check_spam(context.bot, msg, parsed):
        return

    # The message passed all spam checks; hand it off to the channel forwarding step.
    await forward_to_channel(context.bot, msg, parsed)


async def process_edit(context: Context, msg: Message):
    """
    Run spam checks on an edited message, then apply the edit to its CHANNEL copy.
    """
    # Ignore edits where we wouldn't have checked the original message for spam.
    if msg.chat.id not in effective_spam_checked_chats():
        return

    # Parse the message. No admin commands are handled in edits.
    parsed = parse_message(msg)

    if msg.chat.id in effective_admins():
        # Don't recheck admin edits, as it makes the conversation confusing.
        await msg.reply_text(
            "Edited messages in DMs are not rechecked. If you want to recheck, please send the message again.",
            do_quote=True,
        )
    else:
        # Check for spam and react to it. If the message is likely spam, don't process it further.
        if not await check_spam(context.bot, msg, parsed):
            return

    # The edit passed all spam checks; hand it off to the channel edit step.
    await edit_in_channel(context.bot, msg, parsed)


async def handle_message(update: Update, context: Context):
    try:
        msg = cast(Message, update.message)
        app = context.application  # fmt: skip # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        with message_logging(msg.chat.id, msg.message_id):
            app.create_task(process_message(context, msg))
    except Exception:
        logger.error("Error handling message", exc_info=True)


async def handle_edited_message(update: Update, context: Context):
    try:
        msg = cast(Message, update.edited_message)
        app = context.application  # fmt: skip # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        with message_logging(msg.chat.id, msg.message_id):
            app.create_task(process_edit(context, msg))
    except Exception:
        logger.error("Error handling edited message", exc_info=True)


async def purge_old_reasonings_loop() -> None:
    """Periodically delete expired LLM reasonings from the database."""
    while True:
        try:
            purge_old_reasonings()
        except Exception:
            logger.error("Failed to purge old reasonings", exc_info=True)
        await asyncio.sleep(3600)


async def post_init(app: Application[Bot, Any, Any, Any, Any, Any]) -> None:
    # Started here, as the watcher needs the initialized bot and the running event loop.
    threading.Thread(
        target=_watch_and_restart, args=(app.bot, asyncio.get_running_loop()), daemon=True
    ).start()
    for user_id in effective_admins():
        await set_admin_commands(app.bot, user_id)
    app.create_task(purge_old_reasonings_loop())


def _new_config_error() -> str | None:
    """
    Load the current config.toml with a fresh import of the config module, leaving the running
    config untouched. Returns a description of the problem, or None if the config is valid.
    """
    try:
        # The module is not added to sys.modules, so the rest of the bot keeps using the old one.
        spec = cast(ModuleSpec, importlib.util.find_spec("janitorbot.config"))
        cast(Loader, spec.loader).exec_module(importlib.util.module_from_spec(spec))
    except ValidationError as e:
        # The default message contains input values, which may include the bot token or API key.
        return "\n".join(
            f"{".".join(map(str, error["loc"]))}: {error["msg"]}"
            for error in e.errors(include_input=False)
        )
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def _watch_and_restart(bot: Bot, loop: asyncio.AbstractEventLoop) -> None:
    """
    Restart the bot when its files change, as long as the new config can be loaded. Runs in its own
    thread, using the bot on the given event loop to report config errors to the super admin.
    """
    # Watch the launcher, the config, and every package module so any code change restarts the bot.
    watched = ["janitor.py", "config.toml"] + glob.glob("janitorbot/*.py")
    mtimes = {f: os.path.getmtime(f) for f in watched}
    while True:
        time.sleep(1)
        changed: list[str] = []
        for f in watched:
            try:
                mtime = os.path.getmtime(f)
            except OSError:
                continue
            if mtime != mtimes[f]:
                mtimes[f] = mtime
                changed.append(f)
        if not changed:
            continue

        if (error := _new_config_error()) is None:
            logger.info("Files changed, restarting: %s", ", ".join(changed))
            os.execv(sys.executable, [sys.executable] + sys.argv)

        if set(changed) - {"config.toml"}:
            reason = f"Code files were updated, but the current config.toml failed to load with the new code"
        else:
            reason = "Failed to load the changed config.toml"
        logger.error("%s, not restarting: %s", reason, error)
        try:
            # Sent even in quiet mode, as the bot keeps running with outdated config or code.
            asyncio.run_coroutine_threadsafe(
                bot.send_message(
                    chat_id=cfg.admins[0],
                    text=f"{reason}. Not restarting.\n\n{error}"[:4095],
                ),
                loop,
            ).result(timeout=60)
        except Exception:
            logger.error("Failed to notify the super admin of the config error", exc_info=True)


def main():
    app = (
        Application.builder()
        .token(cfg.bot_token)
        .post_init(post_init)  # pyright: ignore[reportUnknownMemberType]
        .build()
    )
    app.add_handler(CommandHandler("moderate", handle_moderate))
    app.add_handler(CommandHandler("unmoderate", handle_unmoderate))
    app.add_handler(CommandHandler("purpose", handle_purpose))
    app.add_handler(CommandHandler("mode", handle_mode))
    app.add_handler(CommandHandler("deletejoins", handle_deletejoins))
    app.add_handler(CommandHandler("chats", handle_chats))
    app.add_handler(CommandHandler("hello", handle_hello))
    # Non-admins' /help falls through to handle_message, which treats it like /start.
    app.add_handler(CommandHandler("help", handle_help, filters=AdminFilter()))
    app.add_handler(CommandHandler("admin", handle_admin))
    app.add_handler(CommandHandler("unadmin", handle_unadmin))
    app.add_handler(MessageHandler(filters.UpdateType.MESSAGE, handle_message))
    app.add_handler(MessageHandler(filters.UpdateType.EDITED_MESSAGE, handle_edited_message))
    app.add_handler(CallbackQueryHandler(handle_callback_query))
    app.run_polling()
