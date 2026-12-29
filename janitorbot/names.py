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

import asyncio, time
from dataclasses import dataclass
from functools import wraps
from html import escape
from typing import Awaitable, Callable, Coroutine

from telegram import Bot, Chat, ChatFullInfo, User
from telegram.error import TelegramError
from telegram.helpers import mention_html

from janitorbot.log import logger


@dataclass(frozen=True)
class ChatName:
    """
    A chat's ID and its @handle or title (if known), formatted for display in replies and HTML
    messages. The handle is preferred, as Telegram makes it clickable.
    """

    id: int
    username: str | None
    title: str | None

    @classmethod
    def from_chat(cls, chat: Chat | ChatFullInfo) -> "ChatName":
        """Return the name of a known chat."""
        return cls(chat.id, chat.username, chat.effective_name)

    def __str__(self) -> str:
        if self.username:
            return f"@{self.username} ({self.id})"
        return f"{self.title} ({self.id})" if self.title else str(self.id)

    @property
    def html(self) -> str:
        """The chat name formatted as HTML."""
        if self.username:
            return f"@{escape(self.username)} (<code>{self.id}</code>)"
        if self.title:
            return f"<b>{escape(self.title)}</b> (<code>{self.id}</code>)"
        return f"<code>{self.id}</code>"


@dataclass(frozen=True)
class UserName:
    """
    A user's ID and their @handle or full name (if known), formatted for display in replies and
    reports. The handle is preferred, as Telegram makes it clickable.
    """

    id: int
    username: str | None
    full_name: str | None

    @classmethod
    def from_user(cls, user: User) -> "UserName":
        """Return the name of a known user."""
        return cls(user.id, user.username, user.full_name)

    def __str__(self) -> str:
        if self.username:
            return f"@{self.username} ({self.id})"
        return f"{self.full_name} ({self.id})" if self.full_name else str(self.id)

    @property
    def mention_html(self) -> str:
        """A mention of the user formatted as HTML, linking to the user if they have no handle."""
        if self.username:
            return f"@{escape(self.username)}"
        return mention_html(self.id, self.full_name or str(self.id))


# How long fetched names are reused, in seconds.
NAME_CACHE_SECONDS = 30


def _cached[V, *Ts](
    fn: Callable[[Bot, *Ts], Coroutine[None, None, V]],
) -> Callable[[Bot, *Ts], Awaitable[V]]:
    """Return the cached value if it has not expired, pruning expired entries."""

    cache = dict[tuple[*Ts], tuple[float, asyncio.Task[V]]]()

    @wraps(fn)
    async def _decorated(bot: Bot, *key: *Ts) -> V:
        now = time.monotonic()
        for expired in [k for k, (expiry, _) in cache.items() if expiry <= now]:
            del cache[expired]
        if entry := cache.get(key):
            task = entry[1]
        else:
            task = asyncio.create_task(fn(bot, *key))
            cache[key] = (now + NAME_CACHE_SECONDS, task)
        return await asyncio.shield(task)

    return _decorated


@_cached
async def fetch_chat_name(bot: Bot, chat_id: int) -> ChatName:
    """
    Fetch the chat's handle and title for display, falling back to just the ID on failure. Results
    are cached for a while.
    """
    try:
        return ChatName.from_chat(await bot.get_chat(chat_id))
    except TelegramError as ex:
        logger.warning("Failed to fetch chat %d: %s", chat_id, ex)
        return ChatName(chat_id, None, None)


@_cached
async def fetch_user_name(bot: Bot, chat_id: int, user_id: int) -> UserName:
    """
    Fetch the handle and name of the user, as a member of the chat, for display, falling back to
    just the ID on failure. Results are cached for a while.
    """
    try:
        return UserName.from_user((await bot.get_chat_member(chat_id, user_id)).user)
    except TelegramError as ex:
        logger.warning("Failed to fetch user %d in chat %d: %s", user_id, chat_id, ex)
        return UserName(user_id, None, None)
