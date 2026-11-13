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

import asyncio, random, re, time
from dataclasses import dataclass, replace

from telegram import Bot, Message
from telegram.error import TelegramError

from janitorbot.channel import bulk_delete, delete_mirrors
from janitorbot.config import LLMConfig, cfg
from janitorbot.db import (
    RecordedCheck,
    cached_verdict,
    chat_mode,
    chat_purpose,
    content_hash,
    effective_admins,
    effective_moderated_chats,
    effective_spam_checked_chats,
    is_established_user,
    is_new_user,
    mentioning_messages,
    missed_spam_candidates,
    recent_spam_count,
    record_message_check,
    reserve_check,
    system_prompt_hash,
    text_hash,
    user_message_ids,
)
from janitorbot.llm import DeferredLLMError, LLMError, Verdict, llm_check, llm_multisample
from janitorbot.log import logger, message_logging
from janitorbot.messages import (
    CYRILLIC_WORD_REGEX,
    ParsedMessage,
    llm_user_message,
    message_source,
)
from janitorbot.models import MessageSource
from janitorbot.names import fetch_chat_name, fetch_user_name
from janitorbot.util import spawn_task

# How far back the messages of a guest bot's caller are acted on when the bot sends spam.
GUEST_CALL_MAX_AGE = 86400


@dataclass
class LLMContent:
    """A message prepared for LLM checking, with the user message and its content hash."""

    text: str
    user_message: str
    c_hash: bytes
    llm_viable: bool


async def prepare_llm_content(parsed: ParsedMessage) -> LLMContent:
    """Prepare the message for LLM checking."""
    user_message, llm_viable = await llm_user_message(parsed)
    return LLMContent(
        text=parsed.text,
        user_message=user_message,
        c_hash=content_hash(user_message),
        llm_viable=llm_viable,
    )


@dataclass
class LLMInput(LLMContent):
    """A message prepared for LLM checking, with the user/system prompts and hashes."""

    system_prompt: str
    sp_hash: bytes


def prepare_llm_input(content: LLMContent, purpose: str, llm_cfg: LLMConfig) -> LLMInput:
    """Prepare the message for LLM checking, with the system prompt and its hash."""
    system_prompt = llm_cfg.system_prompt.format(purpose=purpose)
    return LLMInput(
        text=content.text,
        user_message=content.user_message,
        c_hash=content.c_hash,
        llm_viable=content.llm_viable,
        system_prompt=system_prompt,
        sp_hash=system_prompt_hash(system_prompt, llm_cfg),
    )


def record_checked_message(
    source: MessageSource,
    content: ParsedMessage | LLMContent | None,
    verdict: Verdict,
    *,
    primary: bool = True,
    keep_samples: bool = False,
) -> bool:
    """
    Store the result of spam checking the message in the database, with either the LLM samples or
    the non-LLM reasoning. Non-primary checks don't affect the message's verdict. If keep_samples,
    a fully cached verdict stores each reused sample instead of only the median.

    Return whether any previous verdict of the message was spam, i.e. it was already acted on.

    Content is None for earlier messages acted on without their content, recorded without hashes.
    """
    return record_message_check(
        source=source,
        verdict=verdict,
        t_hash=text_hash(content.text) if content else None,
        sp_hash=content.sp_hash if isinstance(content, LLMInput) else None,
        c_hash=content.c_hash if isinstance(content, LLMContent) else None,
        primary=primary,
        keep_samples=keep_samples,
    )


async def run_a_b_test(
    bot: Bot,
    source: MessageSource,
    content: LLMInput,
    b_cfg: LLMConfig,
    a_verdict: Verdict,
    reevaluate: bool,
    target: int,
) -> None:
    """
    Check the message with the B side LLM config, reusing cached verdicts like the A side, and
    report to the target if the verdict differs from the A side verdict.
    """

    async def report_error(error: LLMError) -> None:
        # Report to the super admin if configured.
        if error.should_report and not cfg.quiet:
            await bot.send_message(
                **source.reply_arguments(cfg.admins[0]),
                text=f"A/B test: {error}"[:4095],
            )

    b_verdict = (
        None if reevaluate else cached_verdict(content.sp_hash, content.c_hash, b_cfg.threshold)
    )

    if a_verdict.cached and b_verdict:
        # Both verdicts come from earlier checks, so this is likely a repeat of an earlier report.
        logger.info("Both verdicts of A/B test verdict cached, not reporting")
        return
    elif b_verdict:
        logger.info("Using cached A/B test verdict, spam probability: %.2f", b_verdict.prob)
    else:
        try:
            logger.info("LLM checking message with A/B test config...")
            with message_logging(source.chat_id, source.message_id, extra="a_b_test"):
                b_verdict = await llm_check(
                    content.user_message,
                    content.system_prompt,
                    llm_cfg=b_cfg,
                    report_error=report_error,
                )
        except DeferredLLMError:
            # Will be reported asynchronously by report_error.
            return
        record_checked_message(source, content, b_verdict, primary=False)

    logger.info(
        "A/B test: A spam probability %.2f (%s), B spam probability %.2f (%s)",
        a_verdict.prob,
        a_verdict.spam_str,
        b_verdict.prob,
        b_verdict.spam_str,
    )
    if b_verdict.spam == a_verdict.spam:
        return

    await bot.send_message(
        **source.reply_arguments(target),
        text=f"A/B test verdicts differ:\n"
        f"A: {a_verdict.spam_str}, probability {a_verdict.sample_range}\n"
        f"B: {b_verdict.spam_str}, probability {b_verdict.sample_range}\n"
        f"B reasoning: {b_verdict.reasoning}"[:4095],
    )


# Check IDs of earlier messages currently being resampled, to avoid resampling them concurrently.
_resampling = dict[int, asyncio.Task[None]]()


def resample_missed_spam(bot: Bot, content: LLMContent) -> None:
    """
    If multisampling is enabled, resample earlier messages in moderated chats with the same content
    hash that were deemed not spam by fewer samples than the multisample count (including cached
    verdicts from too few samples), and delete/ban them if
    they now turn out to be spam.
    """
    if cfg.llm.multisample_count < 2 or cfg.llm.missed_resample_days <= 0:
        return

    # Clean up the resampling tasks of earlier messages that have completed.
    for check_id, task in list(_resampling.items()):
        if task.done():
            del _resampling[check_id]

    since = int(time.time() - cfg.llm.missed_resample_days * 86400)
    moderated = effective_moderated_chats()
    # Messages outside moderated chats (including evaluations by admins) are not worth resampling.
    # Also skip messages that are already being resampled.
    candidates = [
        check
        for check in missed_spam_candidates(content.c_hash, since, cfg.llm.multisample_count)
        if check.chat_id in moderated and not _resampling.get(check.check_id)
    ]
    if not candidates:
        return

    # Group the messages by current system prompt, as each group has identical LLM input.
    groups: dict[bytes, tuple[LLMInput, list[RecordedCheck]]] = {}
    for check in candidates:
        llm_input = prepare_llm_input(content, chat_purpose(check.chat_id), cfg.llm)
        groups.setdefault(llm_input.sp_hash, (llm_input, []))[1].append(check)

    logger.info(
        "Resampling %d earlier verdicts with only one non-spam sample in %d group(s)",
        len(candidates),
        len(groups),
    )
    for llm_input, checks in groups.values():
        task = spawn_task(resample_group(bot, llm_input, checks), "spam resampling")
        for check in checks:
            _resampling[check.check_id] = task


async def resample_group(bot: Bot, content: LLMInput, checks: list[RecordedCheck]) -> None:
    """
    Resample earlier messages with identical LLM input deemed not spam by too few LLM samples, in
    case it was a fluke. Recorded samples are reused, and new samples are only
    taken (and recorded for the first message) if there are not enough. The resulting verdict
    applies to all messages: spam is acted on, and non-spam is recorded with each sample, so the
    messages are no longer resampling candidates.
    """
    first = checks[0].source

    async def report_error(error: LLMError) -> None:
        # Report to the super admin if configured.
        if error.should_report and not cfg.quiet:
            await bot.send_message(
                **first.reply_arguments(cfg.admins[0]),
                text=f"Error in resampling: {error}"[:4095],
            )

    with message_logging(first.chat_id, first.message_id, extra="resample"):
        recorded = cached_verdict(content.sp_hash, content.c_hash, cfg.llm.threshold)
        logger.info(
            "Resampling LLM (%d recorded sample(s), median %.2f)...",
            len(recorded.samples) if recorded else 0,
            recorded.prob if recorded else 0.0,
        )
        try:
            verdict = await llm_multisample(
                content.user_message,
                content.system_prompt,
                recorded,
                cfg.llm.multisample_count,
                report_error=report_error,
            )
        except DeferredLLMError:
            # Will be reported asynchronously by report_error.
            return

    # Any new samples are recorded for the first message, so the rest reuse them.
    reused = replace(verdict, samples=[replace(sample, fresh=False) for sample in verdict.samples])

    if not verdict.spam:
        # Store the verdict for every message; attempt_delete_ban stores spam verdicts.
        record_checked_message(first, content, verdict, keep_samples=True)
        for check in checks[1:]:
            record_checked_message(check.source, content, reused, keep_samples=True)
        return

    with message_logging(first.chat_id, first.message_id, extra="resample"):
        logger.info("Earlier message(s) are spam after resampling!")
        note = "(reevaluated after a similar message was flagged as spam)"
        await attempt_delete_ban(bot, first, content, verdict, note=note)

    for check in checks[1:]:
        with message_logging(check.chat_id, check.message_id, extra="resample"):
            await attempt_delete_ban(bot, check.source, content, reused, note=note)


async def check_spam(bot: Bot, msg: Message, parsed: ParsedMessage) -> bool:
    """
    Check the message for spam and react to spam. A placeholder check is recorded while checking,
    so that the message can be acted on (e.g. as a guest bot call) before the check completes.

    Returns True if the message is likely not spam, False if it is likely spam.
    """
    source = message_source(msg)
    # Debug mode records no verdict to fill in the placeholder with.
    if not parsed.debug:
        source = replace(source, check_id=reserve_check(source))
    chat_id = source.chat_id
    is_evaluation = chat_id in effective_admins()

    # Check for forwarded special cases of spam, and react to them.
    # If the message is likely spam, don't process it further.
    if (
        cfg.spam.forwarded_story
        and chat_id in effective_spam_checked_chats()
        and msg.story
        and msg.story.chat.id != source.sender_id
    ):
        await attempt_delete_ban(bot, source, parsed, reasoning="Forwarded story")
        return False

    fwd_from_channel = msg.forward_origin and msg.forward_origin.type == "channel"
    if chat_id in effective_spam_checked_chats() and fwd_from_channel:
        if cfg.spam.channel_forwarded_with_keyboard and msg.reply_markup:
            await attempt_delete_ban(
                bot,
                source,
                parsed,
                reasoning="Forwarded message from channel with inline keyboard",
            )
            return False
        if (
            cfg.spam.channel_forwarded_cyrillic_and_links
            and parsed.text
            and re.search(cfg.spam.suspicious_link_regex, parsed.text)
            and CYRILLIC_WORD_REGEX.search(parsed.text)
        ):
            await attempt_delete_ban(
                bot,
                source,
                parsed,
                reasoning="Forwarded message from channel with Cyrillic and suspicious links",
            )
            return False

    # Also check for spam regexes. These can save cost and time by avoiding LLM checks for obvious spam.
    if (
        not parsed.debug
        and chat_id in effective_spam_checked_chats()
        and parsed.text
        and re.search(cfg.spam_pattern, parsed.text, re.I)
    ):
        logger.info("Message matches spam regex, banning without LLM check!")
        matching_regex = next(
            (regex for regex in cfg.spam.regex if re.search(regex, parsed.text, re.I)), None
        )
        await attempt_delete_ban(
            bot, source, parsed, reasoning=f"Matched spam regex: {matching_regex}"
        )
        return False

    # For other messages, run the LLM check and then process them in the after function.
    if parsed.purpose is not None:
        purpose = parsed.purpose
        logger.info("Using custom purpose from admin: %s", purpose)
    else:
        purpose = chat_purpose(chat_id)

    prepared = prepare_llm_input(await prepare_llm_content(parsed), purpose, cfg.llm)

    if parsed.debug:
        logger.info("Debug mode, sending system prompt to admin.")
        await bot.send_message(
            **source.reply_arguments(chat_id),
            text=f"System prompt:\n{prepared.system_prompt}\n\nMessage:\n{prepared.user_message}"[
                :4095
            ],
        )
        return True

    # If the message has too little data to check, skip the LLM and assume it's not spam.
    if not prepared.llm_viable:
        logger.info("Short message, skipping LLM check!")
        # A message already acted on as spam (e.g. as a guest bot call) must not be forwarded.
        already_spam = record_checked_message(
            source, prepared, Verdict(spam=False, reasoning="Short message, skipped LLM check")
        )
        if is_evaluation:
            await bot.send_message(
                **source.reply_arguments(chat_id),
                text=f"The message is short enough (< {cfg.llm.min_length} characters) to be assumed not spam.",
            )
        return not already_spam

    # Reuse the verdict of an identical earlier message checked with the same system prompt.
    if parsed.reevaluate:
        logger.info("Reevaluation requested, bypassing verdict cache.")
        verdict = None
    else:
        verdict = cached_verdict(prepared.sp_hash, prepared.c_hash, cfg.llm.threshold)

    # Now run the LLM check and react to the result.
    try:
        if verdict:
            logger.info("Using cached verdict, spam probability: %.2f", verdict.prob)
        else:

            async def report_error(error: LLMError) -> None:
                # Record fatal errors in the database.
                if error.fatal:
                    record_checked_message(
                        source, prepared, Verdict(spam=False, reasoning=str(error))
                    )
                # Report to the super admin if configured.
                reported_to = None
                if error.should_report and not cfg.quiet:
                    reported_to = cfg.admins[0]
                    await bot.send_message(
                        **source.reply_arguments(cfg.admins[0]),
                        text=str(error)[:4095],
                    )
                # Always report fatal errors in evaluations to the evaluating admin.
                if error.fatal and is_evaluation and source.sender_id != reported_to:
                    await bot.send_message(
                        **source.reply_arguments(source.sender_id),
                        text=str(error)[:4095],
                    )

            logger.info("LLM checking message...")
            verdict = await llm_check(
                prepared.user_message, prepared.system_prompt, report_error=report_error
            )

        already_spam = False
        if verdict.spam:
            # Likely spam, delete and ban, and send the reasoning to the monitor chat for review.
            await attempt_delete_ban(bot, source, prepared, verdict)
        else:
            # Store the verdict; attempt_delete_ban stores spam verdicts. A message already acted
            # on as spam (e.g. as a guest bot call) must not be forwarded.
            already_spam = record_checked_message(source, prepared, verdict)
            if is_evaluation or cfg.debug:
                # Not spam, but still send the reasoning to the admin(s) for debugging/evaluation.
                # Reply to the sender if in DMs, otherwise send to the super admin.
                target = source.sender_id if is_evaluation else cfg.admins[0]
                await bot.send_message(
                    **source.reply_arguments(target),
                    text=f"Spam probability: {verdict.sample_range}"
                    f"\nReasoning: {verdict.reasoning}"[:4095],
                )

        if verdict.spam and not verdict.cached:
            # Resample earlier identical messages that may have received a false negative and not resampled.
            resample_missed_spam(bot, prepared)

        if (
            not cfg.quiet
            and cfg.llm.outlier_threshold < 1.0
            and not verdict.cached
            and len(verdict.samples) >= 2
        ):
            # Attempt to detect outliers in the sampling in case there's room for improvement in the system prompt.
            for sample in (verdict.samples[0], verdict.samples[-1]):
                if abs(sample.prob - verdict.prob) >= cfg.llm.outlier_threshold:
                    await bot.send_message(
                        **source.reply_arguments(cfg.admins[0]),
                        text=f"Outlier in sampling: {sample.prob:.2f} vs median {verdict.prob:.2f}\n"
                        f"Reasoning: {sample.reasoning}"[:4095],
                    )

        # Run an A/B test in the background if configured. Report to the evaluating admin if
        # this is an evaluation, otherwise to the super admin.
        if a_b_llm_cfg := cfg.llm.a_b_test_config():
            sample_rate = (
                cfg.llm.a_b_test.spam_sample_rate
                if verdict.spam
                else cfg.llm.a_b_test.nonspam_sample_rate
            )
            if is_evaluation or random.random() < sample_rate:
                spawn_task(
                    run_a_b_test(
                        bot,
                        source,
                        prepare_llm_input(prepared, purpose, a_b_llm_cfg),
                        a_b_llm_cfg,
                        a_verdict=verdict,
                        reevaluate=parsed.reevaluate,
                        target=source.sender_id if is_evaluation else cfg.admins[0],
                    ),
                    "A/B test",
                )

        return not verdict.spam and not already_spam
    except DeferredLLMError:
        # Fail open to avoid false positives. Will be reported asynchronously by report_error.
        return True


async def delete_messages(bot: Bot, chat_id: int, message_ids: list[int], what: str) -> None:
    """Delete the given messages in the chat and their channel mirrors."""
    await bulk_delete(bot, chat_id, message_ids, what)
    await delete_mirrors(bot, chat_id, message_ids)


async def ban_user(bot: Bot, chat_id: int, user_id: int) -> None:
    """
    Ban the user from the chat and delete their join messages there, or all their messages there
    if they are a new user.
    """
    await bot.ban_chat_member(chat_id=chat_id, user_id=user_id)
    if is_new_user(chat_id, user_id):
        await delete_messages(
            bot,
            chat_id,
            user_message_ids(chat_id, user_id),
            "message(s) of banned new user",
        )
    else:
        await delete_messages(
            bot,
            chat_id,
            user_message_ids(chat_id, user_id, joins_only=True),
            "join message(s) of banned user",
        )


async def ban_unless_established(bot: Bot, chat_id: int, user_id: int) -> str | None:
    """
    Ban the user from the chat unless they are an established user without recent repeated spam.
    Return the reason the user was not banned, or None if they were banned.
    """
    if (
        is_established_user(user_id)
        and recent_spam_count(user_id) < cfg.established_user.ban_threshold_messages
    ):
        # TODO: Once python-telegram-bot supports ephemeral messages
        # (bot API 10.3), send one to warn the user and contact cfg.admin_name.
        return "(established user, not banned)"
    try:
        await ban_user(bot, chat_id, user_id)
    except TelegramError as ex:
        return f"Failed to ban: {ex}"
    return None


async def attempt_delete_ban(
    bot: Bot,
    source: MessageSource,
    content: ParsedMessage | LLMContent | None,
    reasoning: str | Verdict,
    *,
    note: str | None = None,
) -> None:
    """
    Attempt to delete the message and ban the sender, and forward the message to the monitor chat
    with the reasoning and the optional note. If the message was sent by a guest bot, also act on
    the caller's messages calling the bot, or ban the caller directly if there are none.

    The spam verdict, or the non-LLM reasoning, is recorded first. If any previous verdict of the
    message was spam, it was already acted on (or reported in test mode), so nothing else
    is done.
    """
    verdict = Verdict(spam=True, reasoning=reasoning) if isinstance(reasoning, str) else reasoning
    if record_checked_message(source, content, verdict):
        logger.info("Message was already acted on, not acting again.")
        return

    chat_id = source.chat_id
    caller_id = source.caller_id
    from_admin = (
        source.sender_id
        if source.sender_id in effective_admins()
        else caller_id if caller_id in effective_admins() else None
    )
    monitor = from_admin or cfg.chats.monitor
    is_admin_dm = bool(from_admin) and chat_id == monitor

    reply_to = None
    if is_admin_dm:
        # Evaluations are replied to directly, no need to forward the message to the admin.
        reply_to = source.message_id
    elif monitor:
        try:
            fwd_msg = await bot.forward_message(
                chat_id=monitor, from_chat_id=chat_id, message_id=source.message_id
            )
            reply_to = fwd_msg.message_id
        except TelegramError:
            logger.warning("Failed to forward message to monitor chat", exc_info=True)

    no_delete = ""
    no_ban = ""
    if is_admin_dm:
        mode = "test"
        no_ban = "(would have been deleted/banned)"
    elif chat_id not in effective_spam_checked_chats():
        mode = "test"
        no_ban = "(moderation disabled for this chat)"
    elif from_admin:
        mode = "test"
        no_ban = "(from an admin, would have been deleted/banned)"
    else:
        mode = chat_mode(chat_id)
        if mode == "test":
            no_ban = "(test mode, no action taken)"
        elif mode == "delete":
            no_ban = "(banning disabled for this chat)"

    if mode != "test":
        try:
            await bot.delete_message(chat_id=chat_id, message_id=source.message_id)
        except TelegramError as ex:
            no_delete = f"Failed to delete: {ex}"
        # The message may have been mirrored before being edited into spam.
        await delete_mirrors(bot, chat_id, [source.message_id])

    if mode == "ban":
        no_ban = await ban_unless_established(bot, chat_id, source.sender_id) or ""

    # Fetch user and chat names if acting on an older message.
    chat_name = source.chat_name or await fetch_chat_name(bot, chat_id)
    sender_name = source.sender_name or await fetch_user_name(bot, chat_id, source.sender_id)

    if monitor:
        parts: list[str] = []
        if not is_admin_dm:
            parts.append(f"Posted by {sender_name} in {chat_name}")
        if note:
            parts.append(note)
        if verdict.samples:
            parts.append(f"Spam probability: {verdict.sample_range}")
        if no_delete:
            parts.append(no_delete)
        if no_ban:
            parts.append(no_ban)
        if verdict.reasoning:
            parts.append(f"Reasoning: {verdict.reasoning}")
        await bot.send_message(
            chat_id=monitor,
            reply_to_message_id=reply_to,
            text="\n".join(parts)[:4095],
        )

    if caller_id is not None:
        # Also act on the caller's messages calling the bot.
        calls = []
        if sender_name.username is not None:
            since = source.timestamp - GUEST_CALL_MAX_AGE
            calls = mentioning_messages(chat_id, caller_id, sender_name.username.lower(), since)
            for call in calls:
                await attempt_delete_ban(
                    bot, call, None, f"Called guest bot {sender_name} that sent spam"
                )
        if not calls and mode == "ban":
            # No calling messages to act on, so ban the caller directly.
            caller_name = await fetch_user_name(bot, chat_id, caller_id)
            no_ban = await ban_unless_established(bot, chat_id, caller_id)
            if monitor:
                await bot.send_message(
                    chat_id=monitor,
                    reply_to_message_id=reply_to,
                    text=(
                        f"Failed to ban {caller_name} for calling the bot: {no_ban}"
                        if no_ban
                        else f"Also banned {caller_name} for calling the bot!"
                    ),
                )
