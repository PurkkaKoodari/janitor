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

import asyncio
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from openrouter.components import GenerationResponseData
from telegram import ReplyParameters

from janitorbot.names import ChatName, UserName

type Method = Literal[
    "llm",
    "cached",
    "regex",
    "forwarded_story",
    "channel_keyboard",
    "channel_cyrillic",
    "via_bot_keyboard",
    "short",
    "guest_call",
    "unknown",
]
"""How a verdict was reached. "unknown" only appears in checks migrated from old databases."""


@dataclass(frozen=True, eq=False)
class SampleMeta:
    """Metadata of an LLM call, as far as known when it completed or failed."""

    latency_ms: int
    """Time from sending the request to receiving the response or failing."""
    generation_id: str | None = None
    """The OpenRouter generation ID."""
    model: str | None = None
    """The model that served the request."""
    provider: str | None = None
    """The upstream provider, if known when the call completed or failed."""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    finish_reason: str | None = None
    stats: "asyncio.Task[GenerationResponseData | None] | None" = field(default=None, repr=False)
    """The lookup of the generation stats, such as the provider and cost, if the call got a
    response. It resolves to None if the stats can't be looked up."""


@dataclass(frozen=True, eq=False)
class FailedSample:
    """An LLM call that failed to produce a sample, to be recorded with its check."""

    error: str
    meta: SampleMeta


@dataclass(frozen=True, eq=False)
class Sample:
    """A single LLM sample of a verdict."""

    prob: float
    """The spam probability, between 0.0 and 1.0."""
    reasoning: str
    """The LLM's reasoning."""
    sample_id: int | None = None
    """The ID of the recorded sample, or None if it wasn't recorded (e.g. outside the bot)."""


@dataclass(eq=False)
class Verdict:
    """A verdict for a user message and system prompt, with its LLM samples if any."""

    spam: bool
    """Whether the message is considered spam."""
    reasoning: str
    """The reasoning behind the verdict."""
    prob: float = 0.0
    """The spam probability of the message, between 0.0 and 1.0."""
    samples: Sequence[Sample] = ()
    """The LLM samples the verdict is the median of, sorted by probability."""
    method: Method = "llm"
    """How the verdict was reached. LLM verdicts whose samples were all recorded with other checks
    are recorded as "cached" regardless."""

    @classmethod
    def from_samples(
        cls,
        samples: Iterable[Sample],
        threshold: float,
        reasoning: str | None = None,
        method: Method = "llm",
    ) -> "Verdict":
        """
        Return the verdict of the median of the (non-empty) samples, with the median sample's
        reasoning unless overridden, reached by the given method.
        """
        ordered = sorted(samples, key=lambda sample: sample.prob)
        median = ordered[(len(ordered) - 1) // 2]
        return cls(
            spam=median.prob >= threshold,
            reasoning=median.reasoning if reasoning is None else reasoning,
            prob=median.prob,
            samples=ordered,
            method=method,
        )

    @classmethod
    def spam_by(cls, method: Method, reasoning: str) -> "Verdict":
        """Return a spam verdict reached without the LLM by the method, with the reasoning."""
        return cls(spam=True, reasoning=reasoning, method=method)

    @property
    def cached(self) -> bool:
        """Whether the verdict was entirely reused from recorded checks."""
        return self.method == "cached"

    @property
    def spam_str(self) -> str:
        """Return a string representation of the spam verdict."""
        return "spam" if self.spam else "not spam"

    @property
    def sample_range(self) -> str:
        """Return a string representation of the range of sample probabilities, or only the median if there are less than 2 samples."""
        if len(self.samples) < 2:
            return f"{self.prob:.2f}"
        return f"{self.prob:.2f} ({self.samples[0].prob:.2f}\u2026{self.samples[-1].prob:.2f})"


class ReplyArguments(TypedDict):
    """Arguments for sending a message as a reply, as returned by `MessageSource.reply_arguments`."""

    chat_id: int
    reply_parameters: ReplyParameters


@dataclass(frozen=True, eq=False)
class MessageSource:
    """
    The message metadata needed to record and act on spam, detached from Telegram objects so that
    recorded messages can be acted on later.
    """

    chat_id: int
    message_id: int
    timestamp: int
    """Send time of the message (of the original message for edits)."""
    sender_id: int
    caller_id: int | None = None
    """The user who called the guest bot that sent the message, if any."""
    mentions: Sequence[str] = ()
    """The users and URLs mentioned in the message, as returned by `messages.extract_mentions`."""
    edited_at: int | None = None
    """Edit time of the message version, or None for the original version."""
    check_id: int | None = None
    """The pending check started for recording the verdict of this message version, if any."""

    thread_id: int | None = None
    """The forum topic of the message, or None if not in a topic or not known."""
    chat_name: ChatName | None = None
    sender_name: UserName | None = None

    def reply_arguments(self, target_chat_id: int) -> ReplyArguments:
        """
        Return the chat_id and reply_parameters arguments for replying to the message in the target
        chat, even if the message was deleted, like `Message.build_reply_arguments`.
        """
        return {
            "chat_id": target_chat_id,
            "reply_parameters": ReplyParameters(
                message_id=self.message_id,
                chat_id=None if target_chat_id == self.chat_id else self.chat_id,
                allow_sending_without_reply=True,
            ),
        }
