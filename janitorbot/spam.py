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
from collections.abc import Iterable
from dataclasses import dataclass, replace
from html import escape
from typing import Literal

from openrouter.components import GenerationResponseData
from telegram import Bot, EphemeralMessageParameters, Message
from telegram.constants import ParseMode
from telegram.error import TelegramError

from janitorbot.channel import bulk_delete, delete_message, delete_mirrors
from janitorbot.config import LLMConfig, cfg
from janitorbot.db import (
    CheckInput,
    CheckKind,
    RecordedCheck,
    RecordResult,
    cached_verdict,
    chat_mode,
    chat_purpose,
    content_hash,
    effective_admins,
    effective_moderated_chats,
    effective_spam_checked_chats,
    fail_check,
    is_established_user,
    is_new_user,
    mentioning_messages,
    missed_spam_candidates,
    recent_spam_count,
    record_action,
    record_check,
    record_sample,
    record_deletions,
    record_failed_call,
    record_generation_stats,
    start_check,
    system_prompt_hash,
    text_hash,
    user_message_ids,
)
from janitorbot.describe import (
    describe_probability,
    describe_samples,
    pack_parts,
    reasoning_line,
)
from janitorbot.llm import (
    DeferredLLMError,
    LLMError,
    RecordSample,
    Verdict,
    llm_check,
    llm_multisample,
)
from janitorbot.log import logger, message_logging
from janitorbot.messages import (
    CYRILLIC_WORD_REGEX,
    ParsedMessage,
    llm_user_message,
    message_source,
)
from janitorbot.models import MessageSource, SampleMeta
from janitorbot.names import fetch_chat_name, fetch_user_name
from janitorbot.util import spawn_task

# How far back the messages of a guest bot's caller are acted on when the bot sends spam.
GUEST_CALL_MAX_AGE = 86400


@dataclass(eq=False)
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


@dataclass(eq=False)
class LLMInput(LLMContent):
    """A message prepared for LLM checking, with the user/system prompts and hashes."""

    system_prompt: str
    sp_hash: bytes
    llm_cfg: LLMConfig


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
        llm_cfg=llm_cfg,
    )


def check_input(content: ParsedMessage | LLMContent | None) -> CheckInput:
    """
    Return what is known of the checked input for recording. Content is None for earlier messages
    acted on without their content.
    """
    if isinstance(content, LLMInput):
        return CheckInput(
            t_hash=text_hash(content.text),
            c_hash=content.c_hash,
            sp_hash=content.sp_hash,
            system_prompt=content.system_prompt,
            llm_cfg=content.llm_cfg,
        )
    if isinstance(content, LLMContent):
        return CheckInput(t_hash=text_hash(content.text), c_hash=content.c_hash)
    return CheckInput(t_hash=text_hash(content.text) if content else None)


def record_checked_message(
    source: MessageSource,
    content: ParsedMessage | LLMContent | None,
    verdict: Verdict,
    kind: CheckKind = "primary",
) -> RecordResult:
    """
    Store the result of spam checking the message in the database. Its LLM samples are either
    recorded with the check by sample_recorder as they came in, or reused from other checks. A/B
    test checks don't affect the message's verdict.
    """
    return record_check(source, verdict, check_input(content), kind)


def sample_recorder(source: MessageSource, content: LLMContent) -> RecordSample:
    """Return a hook recording LLM samples of the content with the source's pending check."""

    def record(prob: float, reasoning: str, meta: SampleMeta) -> int | None:
        if source.check_id is None:
            return None
        record_generation_stats_later([meta])
        return record_sample(source.check_id, check_input(content), prob, reasoning, meta)

    return record


def record_failed_check(
    source: MessageSource,
    content: LLMContent,
    error: DeferredLLMError,
    kind: CheckKind = "primary",
) -> None:
    """Store a spam check of the message whose LLM calls all failed."""
    fail_check(source, str(error), check_input(content), kind)


def record_llm_error(source: MessageSource, error: LLMError) -> None:
    """Store the failed LLM call of the error, if any, with the source's check."""
    if error.failed_sample is None or source.check_id is None:
        return
    record_generation_stats_later([error.failed_sample.meta])
    record_failed_call(source.check_id, error.failed_sample)


def error_reporter(bot: Bot, source: MessageSource, is_evaluation: bool, prefix: str = ""):

    async def report_error(error: LLMError) -> None:
        record_llm_error(source, error)
        # Report to the super admin if configured.
        reported_to = None
        if error.should_report and not cfg.quiet:
            reported_to = cfg.admins[0]
            await bot.send_message(
                **source.reply_arguments(cfg.admins[0]),
                text=f"{prefix}{error}"[:4095],
            )
        # Always report fatal errors in evaluations to the evaluating admin.
        if error.fatal and is_evaluation and source.sender_id != reported_to:
            await bot.send_message(
                **source.reply_arguments(source.sender_id),
                text=f"{prefix}{error}"[:4095],
            )

    return report_error


def record_generation_stats_later(metas: Iterable[SampleMeta]) -> None:
    """Store the generation stats of the LLM calls once their lookups complete."""
    for meta in metas:
        if meta.generation_id and meta.stats:
            spawn_task(_record_generation_stats(meta.generation_id, meta.stats), "generation stats")


async def _record_generation_stats(
    generation_id: str, stats: asyncio.Task[GenerationResponseData | None]
) -> None:
    """Store the generation stats once looked up, if found."""
    if generation := await stats:
        record_generation_stats(generation_id, generation.provider_name, generation.total_cost)


async def run_a_b_test(
    bot: Bot,
    source: MessageSource,
    content: LLMInput,
    b_cfg: LLMConfig,
    a_verdict: Verdict,
    reevaluate: bool,
    is_evaluation: bool,
) -> None:
    """
    Check the message with the B side LLM config, reusing cached verdicts like the A side.

    For evaluations, always reply to the evaluating admin with the verdict and all samples.
    Otherwise, report to the super admin if the verdict differs from the A side verdict.
    """

    b_verdict = (
        None if reevaluate else cached_verdict(content.sp_hash, content.c_hash, b_cfg.threshold)
    )

    if a_verdict.cached and b_verdict and not is_evaluation:
        # Both verdicts come from earlier checks, so this is likely a repeat of an earlier report.
        logger.info("Both verdicts of A/B test verdict cached, not reporting")
        return
    elif b_verdict:
        logger.info("Using cached A/B test verdict, spam probability: %.2f", b_verdict.prob)
    else:
        logger.info("LLM checking message with A/B test config...")
        b_source = replace(source, check_id=start_check(source, "a_b_test"))

        try:
            with message_logging(source.chat_id, source.message_id, extra="a_b_test"):
                b_verdict = await llm_check(
                    content.user_message,
                    content.system_prompt,
                    llm_cfg=b_cfg,
                    record_sample=sample_recorder(b_source, content),
                    report_error=error_reporter(
                        bot, b_source, is_evaluation=is_evaluation, prefix="Error in A/B test: "
                    ),
                )
        except DeferredLLMError as error:
            # Will be reported to the monitor asynchronously by report_error.
            record_failed_check(b_source, content, error, kind="a_b_test")
            return
        record_checked_message(b_source, content, b_verdict, kind="a_b_test")

    logger.info(
        "A/B test: A spam probability %.2f (%s), B spam probability %.2f (%s)",
        a_verdict.prob,
        a_verdict.spam_str,
        b_verdict.prob,
        b_verdict.spam_str,
    )
    if b_verdict.spam == a_verdict.spam and not is_evaluation:
        return

    summary = (
        f"A/B test verdicts {"agree" if b_verdict.spam == a_verdict.spam else "differ"}:\n"
        f"A: {a_verdict.spam_str}, probability {describe_probability(a_verdict)}\n"
        f"B: {b_verdict.spam_str}, probability {describe_probability(b_verdict)}"
    )
    if is_evaluation:
        # The A side samples were already sent with its verdict.
        for text in pack_parts([f"{summary}\n\nB samples:", *describe_samples(b_verdict)]):
            await bot.send_message(**source.reply_arguments(source.sender_id), text=text)
    else:
        await bot.send_message(
            **source.reply_arguments(cfg.admins[0]),
            text=f"{summary}{reasoning_line(b_verdict.reasoning, "B reasoning")}"[:4095],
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
    # The new samples are recorded with a resample check of the first message.
    first = replace(checks[0].source, check_id=start_check(checks[0].source, "resample"))
    sources = [first, *(check.source for check in checks[1:])]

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
                record_sample=sample_recorder(first, content),
                report_error=error_reporter(
                    bot, first, is_evaluation=False, prefix="Error resampling message: "
                ),
            )
        except DeferredLLMError as error:
            # Will be reported to the monitor asynchronously by report_error.
            record_failed_check(first, content, error, kind="resample")
            return

    if not verdict.spam:
        # Store the verdict for every message; attempt_delete_ban stores spam verdicts. Any new
        # samples were recorded with the first message, so the rest reuse them.
        for source in sources:
            record_checked_message(source, content, verdict, kind="resample")
        return

    for i, source in enumerate(sources):
        with message_logging(source.chat_id, source.message_id, extra="resample"):
            if i == 0:
                logger.info("Earlier message(s) are spam after resampling!")
            await attempt_delete_ban(bot, source, content, verdict, kind="resample")


async def check_spam(bot: Bot, msg: Message, parsed: ParsedMessage) -> bool:
    """
    Check the message for spam and react to spam. A placeholder check is recorded while checking,
    so that the message can be acted on (e.g. as a guest bot call) before the check completes.

    Returns True if the message is likely not spam, False if it is likely spam.
    """
    source = message_source(msg)
    # Debug mode records no verdict to fill in the pending check with.
    if not parsed.debug:
        source = replace(source, check_id=start_check(source))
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
        await attempt_delete_ban(
            bot, source, parsed, Verdict.spam_by("forwarded_story", "Forwarded story")
        )
        return False

    fwd_from_channel = msg.forward_origin and msg.forward_origin.type == "channel"
    if chat_id in effective_spam_checked_chats() and fwd_from_channel:
        if cfg.spam.channel_forwarded_with_keyboard and msg.reply_markup:
            await attempt_delete_ban(
                bot,
                source,
                parsed,
                Verdict.spam_by(
                    "channel_keyboard", "Forwarded message from channel with inline keyboard"
                ),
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
                Verdict.spam_by(
                    "channel_cyrillic",
                    "Forwarded message from channel with Cyrillic and suspicious links",
                ),
            )
            return False

    if (
        cfg.spam.via_bot_forwarded_with_keyboard
        and chat_id in effective_spam_checked_chats()
        and msg.forward_origin
        and msg.via_bot
        and msg.reply_markup
    ):
        await attempt_delete_ban(
            bot,
            source,
            parsed,
            Verdict.spam_by(
                "via_bot_keyboard",
                f"Forwarded message via bot @{msg.via_bot.username} with inline keyboard",
            ),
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
            bot, source, parsed, Verdict.spam_by("regex", f"Matched spam regex: {matching_regex}")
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
            source,
            prepared,
            Verdict(spam=False, reasoning="Short message, skipped LLM check", method="short"),
        ).already_spam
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
                record_llm_error(source, error)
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
                prepared.user_message,
                prepared.system_prompt,
                record_sample=sample_recorder(source, prepared),
                report_error=report_error,
            )

        already_spam = False
        if verdict.spam:
            # Likely spam, delete and ban, and send the reasoning to the monitor chat for review.
            await attempt_delete_ban(bot, source, prepared, verdict)
        else:
            # Store the verdict; attempt_delete_ban stores spam verdicts. A message already acted
            # on as spam (e.g. as a guest bot call) must not be forwarded.
            already_spam = record_checked_message(source, prepared, verdict).already_spam
            # Not spam, but still send the reasoning to the admin(s) for debugging/evaluation.
            if is_evaluation:
                # Reply to the evaluating admin with all samples.
                summary = f"Spam probability: {describe_probability(verdict)}"
                for text in pack_parts([summary, *describe_samples(verdict)]):
                    await bot.send_message(**source.reply_arguments(chat_id), text=text)
            elif cfg.debug:
                await bot.send_message(
                    **source.reply_arguments(cfg.admins[0]),
                    text=f"Spam probability: {verdict.sample_range}"
                    f"{reasoning_line(verdict.reasoning)}"[:4095],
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
                        text=f"Outlier in sampling: {sample.prob:.2f} vs median {verdict.prob:.2f}"
                        f"{reasoning_line(sample.reasoning)}"[:4095],
                    )

        # Run an A/B test in the background if configured.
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
                        is_evaluation=is_evaluation,
                    ),
                    "A/B test",
                )

        return not verdict.spam and not already_spam
    except DeferredLLMError as error:
        # Fail open to avoid false positives. Will be reported asynchronously by report_error.
        record_failed_check(source, prepared, error)
        return True


async def delete_messages(
    bot: Bot, chat_id: int, message_ids: list[int], what: str, check_id: int
) -> None:
    """Delete the given messages in the chat and their channel mirrors, recording the result."""
    success = await bulk_delete(bot, chat_id, message_ids, what)
    record_deletions(chat_id, message_ids, success, check_id, detail=what)
    await delete_mirrors(bot, chat_id, message_ids)


async def ban_user(bot: Bot, chat_id: int, user_id: int, check_id: int) -> None:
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
            check_id,
        )
    else:
        await delete_messages(
            bot,
            chat_id,
            user_message_ids(chat_id, user_id, joins_only=True),
            "join message(s) of banned user",
            check_id,
        )


async def warn_established_user(bot: Bot, source: MessageSource, user_id: int) -> str:
    """
    Warn the user, who sent or caused the spam message, with an ephemeral message in the chat that
    only they can see, if configured. Return a description of the result.
    """
    template = cfg.established_user.warning_message
    if not template:
        return ""
    user = (
        source.sender_name
        if user_id == source.sender_id and source.sender_name is not None
        else await fetch_user_name(bot, source.chat_id, user_id)
    )
    try:
        await bot.send_message(
            chat_id=source.chat_id,
            message_thread_id=source.thread_id,
            text=template.format(user=user.mention_html, admin_name=escape(cfg.admin_name)),
            parse_mode=ParseMode.HTML,
            ephemeral_message_parameters=EphemeralMessageParameters(receiver_user_id=user_id),
        )
    except TelegramError as ex:
        logger.warning("Failed to warn user %d in chat %d: %s", user_id, source.chat_id, ex)
        return f", failed to warn: {ex}"
    return ", warned"


async def ban_unless_established(
    bot: Bot, source: MessageSource, user_id: int, check_id: int
) -> str | None:
    """
    Ban the user, who sent or caused the spam message, from the chat, recording the result.
    Established users without recent repeated spam are warned instead. Return the reason the user
    was not banned, or None if they were banned.
    """
    chat_id = source.chat_id
    if (
        is_established_user(user_id)
        and recent_spam_count(user_id) < cfg.established_user.ban_threshold_messages
    ):
        warning = await warn_established_user(bot, source, user_id)
        record_action(
            "ban",
            "skipped",
            chat_id,
            user_id=user_id,
            check_id=check_id,
            detail=f"established{warning}",
        )
        return f"(established user, not banned{warning})"
    try:
        await ban_user(bot, chat_id, user_id, check_id)
    except TelegramError as ex:
        record_action("ban", "failed", chat_id, user_id=user_id, check_id=check_id, detail=str(ex))
        return f"Failed to ban: {ex}"
    record_action("ban", "done", chat_id, user_id=user_id, check_id=check_id)
    return None


async def attempt_delete_ban(
    bot: Bot,
    source: MessageSource,
    content: ParsedMessage | LLMContent | None,
    verdict: Verdict,
    *,
    kind: CheckKind = "primary",
) -> None:
    """
    Attempt to delete the message and ban the sender, and forward the message to the monitor chat
    with the reasoning. If the message was sent by a guest bot, also act on the caller's messages
    calling the bot, or ban the caller directly if there are none. The results of all actions are
    recorded.

    The spam verdict is recorded first. If any previous verdict of the message was spam, it was
    already acted on (or reported in test mode), so nothing else is done.
    """
    result = record_checked_message(source, content, verdict, kind)
    if result.already_spam:
        logger.info("Message was already acted on, not acting again.")
        return
    check_id = result.check_id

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
    forwarded = False
    if is_admin_dm:
        # Evaluations are replied to directly, no need to forward the message to the admin.
        reply_to = source.message_id
    elif monitor:
        try:
            fwd_msg = await bot.forward_message(
                chat_id=monitor, from_chat_id=chat_id, message_id=source.message_id
            )
            reply_to = fwd_msg.message_id
            forwarded = True
        except TelegramError:
            logger.warning("Failed to forward message to monitor chat", exc_info=True)

    no_delete = ""
    no_ban = ""
    # Why no action is taken, for recording.
    skip_reason = ""
    if is_admin_dm:
        mode, skip_reason = "test", "evaluation"
        no_ban = "(would have been deleted/banned)"
    elif chat_id not in effective_spam_checked_chats():
        mode, skip_reason = "test", "unmoderated"
        no_ban = "(moderation disabled for this chat)"
    elif from_admin:
        mode, skip_reason = "test", "admin"
        no_ban = "(from an admin, would have been deleted/banned)"
    else:
        mode = chat_mode(chat_id)
        if mode == "test":
            skip_reason = "test mode"
            no_ban = "(test mode, no action taken)"
        elif mode == "delete":
            no_ban = "(banning disabled for this chat)"

    def record_skip(kind: Literal["delete", "ban"], detail: str | None) -> None:
        record_action(
            kind,
            "skipped",
            chat_id,
            message_id=source.message_id if kind == "delete" else None,
            user_id=source.sender_id if kind == "ban" else None,
            check_id=check_id,
            detail=detail,
        )

    if mode == "test":
        record_skip("delete", skip_reason)
        record_skip("ban", skip_reason)
    else:
        if error := await delete_message(
            bot, chat_id, source.message_id, "spam message", check_id=check_id
        ):
            no_delete = f"Failed to delete: {error}"
        # The message may have been mirrored before being edited into spam.
        await delete_mirrors(bot, chat_id, [source.message_id])

    if mode == "ban":
        no_ban = await ban_unless_established(bot, source, source.sender_id, check_id) or ""
    elif mode == "delete":
        record_skip("ban", "delete mode")

    # Fetch user and chat names if acting on an older message.
    chat_name = source.chat_name or await fetch_chat_name(bot, chat_id)
    sender_name = source.sender_name or await fetch_user_name(bot, chat_id, source.sender_id)

    if monitor:
        parts: list[str] = []
        if not is_admin_dm:
            parts.append(f"Posted by {sender_name} in {chat_name}")
        if kind == "resample":
            parts.append("Reevaluated after a similar message was flagged as spam")
        if verdict.samples:
            parts.append(f"Spam probability: {describe_probability(verdict)}")
        if no_delete:
            parts.append(no_delete)
        if no_ban:
            parts.append(no_ban)
        # Evaluations show all samples, others only the median sample's reasoning.
        samples = describe_samples(verdict) if is_admin_dm else []
        if verdict.reasoning and not samples:
            parts.append(f"Reasoning: {verdict.reasoning}")

        report_messages = [
            await bot.send_message(chat_id=monitor, reply_to_message_id=reply_to, text=text)
            for text in pack_parts(["\n".join(parts), *samples])
        ]
        record_action(
            "report",
            "done",
            chat_id,
            message_id=source.message_id,
            check_id=check_id,
            detail="forwarded" if forwarded else None,
            report_chat_id=monitor,
            report_message_id=report_messages[0].message_id,
        )

    if caller_id is not None:
        # Also act on the caller's messages calling the bot.
        calls = []
        if sender_name.username is not None:
            since = source.timestamp - GUEST_CALL_MAX_AGE
            calls = mentioning_messages(chat_id, caller_id, sender_name.username.lower(), since)
            for call in calls:
                await attempt_delete_ban(
                    bot,
                    call,
                    None,
                    Verdict.spam_by("guest_call", f"Called guest bot {sender_name} that sent spam"),
                )
        if not calls and mode == "ban":
            # No calling messages to act on, so ban the caller directly.
            caller_name = await fetch_user_name(bot, chat_id, caller_id)
            no_ban = await ban_unless_established(bot, source, caller_id, check_id)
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
