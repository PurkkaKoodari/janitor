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

from telegram import Bot, Message, MessageOriginChannel, MessageOriginUser

from janitorbot.db import (
    RecordedCheck,
    checks_by_id,
    find_checks,
    find_mirror,
    find_mirrored_checks,
    latest_check,
    text_hash,
)
from janitorbot.describe import describe_sample, hidden_samples, pack_parts
from janitorbot.messages import ParsedMessage
from janitorbot.names import fetch_chat_name, fetch_user_name
from janitorbot.spam import prepare_llm_content


def _format_time(timestamp: int) -> str:
    """Format a timestamp for display."""
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def _describe_actions(check: RecordedCheck) -> list[str]:
    """Describe the actions taken on the checked message and its sender due to the check."""
    descriptions: list[str] = []
    others = {"done": 0, "failed": 0}
    for action in check.actions:
        if action.kind == "delete" and action.message_id != check.message_id:
            # Bulk deletions of other messages, such as those of a banned new user.
            if action.result in others:
                others[action.result] += 1
            continue
        if action.kind == "report" and action.result != "failed":
            continue
        if action.result == "done":
            if action.kind == "ban" and action.user_id == check.caller_id:
                descriptions.append(f"Banned guest bot caller {action.user_id}")
            else:
                what = {
                    "report": "Reported to monitor chat",
                    "delete": "Deleted message",
                    "ban": "Banned sender",
                }[action.kind]
                descriptions.append(what)
            continue
        if action.kind == "ban" and action.user_id == check.caller_id:
            what = f"Ban of guest bot caller {action.user_id}"
        else:
            what = {"report": "Report to monitor chat", "delete": "Deletion", "ban": "Ban"}[
                action.kind
            ]
        result = {"skipped": "skipped", "failed": "failed"}[action.result]
        detail = f" ({action.detail})" if action.detail else ""
        descriptions.append(f"{what}: {result}{detail}")
    if others["done"] or others["failed"]:
        failed = f", {others["failed"]} failed" if others["failed"] else ""
        descriptions.append(f"Deleted {others["done"]} other messages{failed}")
    return descriptions


async def _describe_message(bot: Bot, check: RecordedCheck) -> str:
    """Describe the checked message: its ID, sender, chat and send time."""
    chat = await fetch_chat_name(bot, check.chat_id)
    sender = await fetch_user_name(bot, check.chat_id, check.sender_id)
    return f"{check.message_id} sent by {sender} in {chat} at {_format_time(check.sent_at)}"


async def describe_check(bot: Bot, check: RecordedCheck) -> list[str]:
    """
    Describe a recorded check: a header with the message, verdict and actions, and each LLM sample
    with its reasoning. Reused samples include the message they were originally taken for, unless
    it is the same as for the previous sample. Some are left out if there are many.
    """
    kind = "A/B test for message" if check.kind == "a_b_test" else "Message"
    header = f"{kind} {await _describe_message(bot, check)}: "
    if check.edited_at:
        header += f"\nEdited at {_format_time(check.edited_at)}"
    if check.kind == "resample":
        header += "\nReevaluated after a similar message was flagged as spam."

    if check.status == "pending":
        header += "\nCheck in progress"
    elif check.status == "failed":
        header += "\nCheck failed"
    else:
        header += f"\nVerdict: {"spam" if check.spam else "not spam"}"
        if check.prob is not None:
            header += f", probability {check.prob:.2f}"

    for action in _describe_actions(check):
        header += f"\n{action}"

    label = "Error" if check.status == "failed" else "Reasoning"
    if check.reasoning:
        header += f"\n{label}: {check.reasoning}"
    elif check.cached and not check.samples:
        header += "\nCached reasoning used, original not found."
    elif check.purged:
        header += f"\n{label} has been purged due to age."
    elif not check.samples:
        header += f"\n{label} not available."

    parts = [header]
    origins = {origin.check_id: origin for origin in checks_by_id(check.origin_check_ids)}
    hidden, hidden_desc = hidden_samples(check)
    previous: RecordedCheck | None = None
    for index, sample in enumerate(check.samples, 1):
        if sample in hidden:
            continue
        origin = None if sample.origin_check_id is None else origins[sample.origin_check_id]
        reasoning = sample.reasoning
        if not reasoning and origin and origin.purged and not check.purged:
            # The header only mentions purging if the check itself has been purged.
            reasoning = "purged due to age"
        parts.append(
            describe_sample(
                index,
                len(check.samples),
                prob=sample.prob,
                reasoning=reasoning,
                error=sample.error,
                origin=(
                    f"message {await _describe_message(bot, origin)}"
                    if origin and origin is not previous
                    else None
                ),
            )
        )
        previous = origin

    return parts + hidden_desc


async def reply_checks(bot: Bot, msg: Message, checks: list[RecordedCheck]) -> None:
    """
    Reply with the description of each check as separate messages.

    Cached verdicts are dropped if their message also has an uncached LLM verdict (besides A/B
    tests), otherwise described with the messages their samples are from.
    """
    messages_with_useful_checks = set(
        (check.chat_id, check.message_id)
        for check in checks
        if any(sample.prob is not None for sample in check.samples)
        and not check.purged
        and not check.cached
        and check.kind != "a_b_test"
    )
    parts: list[str] = []
    for check in checks:
        if check.cached and (check.chat_id, check.message_id) in messages_with_useful_checks:
            continue
        parts.extend(await describe_check(bot, check))
    for reply in pack_parts(parts):
        await msg.reply_text(reply)


def with_a_b_test(check: RecordedCheck) -> list[RecordedCheck]:
    """Return the check, followed by the latest A/B test of the same content, if any."""
    a_b_test = latest_check(c_hash=check.c_hash, a_b_test=True) if check.c_hash else None
    return [check, a_b_test] if a_b_test else [check]


async def search_forwarded(bot: Bot, msg: Message, parsed: ParsedMessage) -> bool:
    """
    Reply to a message forwarded by an admin with the recorded checks of the original message.

    Forwards of channel mirrors are resolved to the mirrored source message. Others are matched on
    sender, send date and content, then without content in case the message was edited. Returns
    False if nothing matched, so the message should be simulated instead.
    """
    origin = msg.forward_origin
    assert origin is not None
    c_hash = (await prepare_llm_content(parsed)).c_hash

    if isinstance(origin, MessageOriginChannel) and find_mirror(origin.chat.id, origin.message_id):
        # The sender and date are the channel's, so only the mirrored message or content can match.
        checks = find_mirrored_checks(origin.chat.id, origin.message_id)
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
        check = latest_check(c_hash=c_hash)
        if check:
            checks = with_a_b_test(check)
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
    Reply to a ``/search`` message with the latest LLM check of the same content, or of the same
    text if the attachments differ, or failing that, the latest non-LLM verdict of the same text.
    The latest A/B test of the found check's content is also included.
    """
    c_hash = (await prepare_llm_content(parsed)).c_hash
    check = latest_check(c_hash=c_hash)
    if check is None and parsed.text.strip():
        # No match with the same attachments, but perhaps the query is missing some or
        # a link description changed.
        t_hash = text_hash(parsed.text)
        check = latest_check(c_hash=t_hash, text_only=True)
        if check is None:
            # No LLM verdict, but the message may have been handled without the LLM.
            # If so, it will have no c_hash stored (as creating it may require fetching attachments).
            check = latest_check(c_hash=t_hash, text_only=True, llm_only=False)
    if check is None:
        await msg.reply_text("No matching spam checks found.")
        return
    await reply_checks(bot, msg, with_a_b_test(check))
