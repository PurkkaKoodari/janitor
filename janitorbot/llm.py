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

import asyncio, json, time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, cast

import httpx

import openrouter
from openrouter.components import (
    ChatFormatJSONSchemaConfig,
    ChatJSONSchemaConfig,
    ChatRequestReasoning,
    ChatResult,
    DecisionsNoulAnswer,
    DecisionsNoulQuestion,
    DecisionsV1Response,
    GenerationResponseData,
)
from openrouter.errors import (
    BadRequestResponseErrorData,
    UnauthorizedResponseError,
    PaymentRequiredResponseError,
    OpenRouterError,
)

from janitorbot.config import LLMConfig, cfg
from janitorbot.log import logger
from janitorbot.models import FailedSample, Sample, SampleMeta, Verdict
from janitorbot.util import spawn_task

or_client = openrouter.OpenRouter(api_key=cfg.llm.openrouter_key)

type LLMResponse = ChatResult | DecisionsV1Response
"""
A response from either API, depending on the output modality of the model.
"""

type ReportError = Callable[[LLMError], Awaitable[None]]
"""
An async hook storing an LLM error and reporting it to admins.
"""

type RecordSample = Callable[[float, str, SampleMeta], int | None]
"""
A hook storing a successful LLM sample (probability, reasoning and metadata) as it comes in,
returning its sample ID.
"""

# Errors that are generally fatal and the bot operator's fault.
OPERATOR_ERRORS = (
    UnauthorizedResponseError,
    PaymentRequiredResponseError,
)


def _extract_provider(e: Exception, generation: GenerationResponseData | None) -> str | None:
    """
    Extract the name of the upstream provider that caused an OpenRouter error, if available: from
    the generation stats of the response if looked up, otherwise from the error.

    OpenRouter reports the provider responsible for many upstream failures (e.g. 502/503/429s
    from the provider itself) in the ``provider_name`` key of the error's ``metadata``.
    """
    if generation and generation.provider_name:
        return generation.provider_name
    if not isinstance(e, OpenRouterError):
        return None
    data = cast(BadRequestResponseErrorData | None, getattr(e, "data", None))
    if not data:
        return None
    if data.error.metadata:
        return data.error.metadata.get("provider_name")
    return None


# Delays before each attempt to look up generation stats, which OpenRouter provides with a delay.
GENERATION_STATS_DELAYS = (2, 5, 10, 30, 60)
# How long error reports wait for the generation stats before being sent without them.
GENERATION_STATS_REPORT_TIMEOUT = 15


async def _lookup_generation_stats(generation_id: str) -> GenerationResponseData | None:
    """Look up the stats of a generation, retrying with delays. Return None if not found."""
    for delay in GENERATION_STATS_DELAYS:
        await asyncio.sleep(delay)
        try:
            generation = await or_client.generations.get_generation_async(id=generation_id)
            return generation.data
        except Exception:
            logger.debug("Generation stats of %s not available yet", generation_id, exc_info=True)
    logger.warning("Failed to look up stats of generation %s", generation_id)
    return None


def _start_stats_lookup(
    response: LLMResponse | None,
) -> asyncio.Task[GenerationResponseData | None] | None:
    """Start looking up the generation stats of the response, if any, in the background."""
    if response is None or response.id is None:
        return None
    return spawn_task(_lookup_generation_stats(response.id), "generation stats lookup")


def _sample_meta(
    timings: tuple[float, float],
    response: LLMResponse | None,
    stats: asyncio.Task[GenerationResponseData | None] | None,
    provider: str | None = None,
) -> SampleMeta:
    """Return the metadata of an LLM call, from its response if any."""
    started, finished = timings
    latency_ms = round((finished - started) * 1000)
    meta = SampleMeta(latency_ms=latency_ms, provider=provider, stats=stats)
    if response is None:
        return meta
    try:
        if isinstance(response, DecisionsV1Response):
            return replace(
                meta,
                generation_id=response.id,
                model=response.model,
                provider=provider or response.provider,
                prompt_tokens=response.usage.input_tokens,
                completion_tokens=response.usage.output_tokens,
            )
        usage = response.usage
        details = usage.completion_tokens_details if usage else None
        return replace(
            meta,
            generation_id=response.id,
            model=response.model,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            reasoning_tokens=details.reasoning_tokens if details else None,
            finish_reason=response.choices[0].finish_reason if response.choices else None,
        )
    except Exception:
        logger.warning("Failed to extract metadata from LLM response", exc_info=True)
        return meta


def _output_schema(llm_cfg: LLMConfig) -> dict[str, Any]:
    """Return the JSON schema of the LLM output, including reasoning if the config requests it."""
    properties: dict[str, Any] = {}
    if llm_cfg.reasoning_source == "output":
        properties["reasoning"] = {
            "type": "string",
            "description": "Brief reasoning about why the message is spam or not",
        }
    properties["prob"] = {
        "type": "number",
        "description": "Probability that the message is spam",
        "minimum": 0,
        "maximum": 1,
    }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


# The key of the only question asked from decision models.
DECISION_KEY = "spam"


async def decisions_api(
    user_message: str, system_prompt: str, llm_cfg: LLMConfig
) -> DecisionsV1Response:
    """
    Ask a decision model whether the user message is spam, with the system prompt as the
    instructions, and return the response.
    """
    return await or_client.decisions.create_async(
        model=llm_cfg.model,
        # The models that return evidence only accept conversations, but some others reject them.
        state=(
            [{"role": "user", "content": user_message}]
            if llm_cfg.reasoning_source == "evidence"
            else user_message
        ),
        questions={DECISION_KEY: DecisionsNoulQuestion(type="noul", instructions=system_prompt)},
    )


async def llm_api(user_message: str, system_prompt: str, llm_cfg: LLMConfig) -> LLMResponse:
    """
    Call the API for the output modality of the model with the given user message, system prompt
    and LLM config, and return the response.
    """
    if llm_cfg.output_modality == "decisions":
        return await decisions_api(user_message, system_prompt, llm_cfg)
    return await or_client.chat.send_async(
        model=llm_cfg.model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=3000,
        temperature=llm_cfg.temperature,
        reasoning=ChatRequestReasoning(
            effort=llm_cfg.reasoning_effort,
            summary="auto",
        ),
        response_format=ChatFormatJSONSchemaConfig(
            type="json_schema",
            json_schema=ChatJSONSchemaConfig(
                name="spam_prob",
                strict=True,
                schema_=_output_schema(llm_cfg),
            ),
        ),
    )


def _parse_decision(response: DecisionsV1Response) -> tuple[float, str, int]:
    """
    Parse the response of a decision model and return (probability, reasoning, usage). The
    reasoning consists of the excerpts of the message cited as evidence, if any.
    """
    answer = response.answers[DECISION_KEY]
    if not isinstance(answer, DecisionsNoulAnswer):
        # Notably, providers may refuse to answer.
        raise ValueError(f"Invalid answer type: {answer.type}")
    # Excerpts from the start of the message include the label of its role.
    excerpts = [evidence.text.removeprefix("USER: ") for evidence in answer.evidence or []]
    reasoning = "\n".join(f"Evidence: {excerpt}" for excerpt in excerpts)
    return answer.noul, reasoning, response.usage.input_tokens + response.usage.output_tokens


def _parse_llm_response(response: LLMResponse) -> tuple[float, str, int | None]:
    """
    Parse the LLM response and return (probability, reasoning, usage).

    Reasoning in the JSON output, if requested, is preferred over the model's reasoning trace.

    This should pass for any valid responses.
    """
    if isinstance(response, DecisionsV1Response):
        return _parse_decision(response)

    content = cast(str, response.choices[0].message.content)
    output = json.loads(content)
    prob = output["prob"]
    if not isinstance(prob, (float, int)):
        raise ValueError(f"Invalid prob value: {type(prob).__name__}: {prob}")

    reasoning = output.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        reasoning = response.choices[0].message.reasoning or ""
    usage = response.usage.total_tokens if response.usage else None

    return float(prob), reasoning, usage


@dataclass(eq=False)
class LLMError(Exception):
    """An error occurred while checking a message with the LLM."""

    causes: list[Exception]
    fatal: bool
    should_report: bool
    provider: str | None
    usage: int | None
    finish_reason: str | None
    content: str | None
    reasoning: str | None
    failed_sample: FailedSample | None
    """The failed LLM sample to record, or None if a valid sample was produced anyway."""

    def __str__(self) -> str:
        provider_info = f" (provider: {self.provider})" if self.provider else ""
        usage_info = f" after {self.usage} tokens" if self.usage is not None else ""
        finish_info = f" (finish reason: {self.finish_reason})" if self.finish_reason else ""
        result = f"LLM check{provider_info} failed{usage_info}{finish_info}"
        for exc in self.causes:
            result += f"\n{type(exc).__name__}: {exc}"
        if self.content is not None:
            result += f"\nContent: {self.content}"
        if self.reasoning is not None:
            result += f"\nReasoning: {self.reasoning}"
        return result


class DeferredLLMError(Exception):
    """An LLM error that will be enriched asynchronously and reported once ready."""

    def __init__(self, message: str, enriched: asyncio.Task[LLMError]) -> None:
        super().__init__(message)
        self.enriched = enriched


async def _handle_llm_error(
    fetch: asyncio.Task[LLMResponse],
    exc: Exception,
    fatal: bool,
    report: ReportError | None,
    llm_cfg: LLMConfig,
    timings: tuple[float, float] | None,
    stats: asyncio.Task[GenerationResponseData | None] | None,
) -> LLMError:
    """
    Handle an LLM error, reporting it to the super admin if configured.

    ``timings`` being set implies the LLM did not produce a useful sample and this call is
    responsible for recording the failed sample.
    """
    # The successful response.
    response: LLMResponse | None = None
    # All errors to be reported on this request.
    errors: list[Exception] = []
    # The exception that might be an OpenRouterError with provider info.
    err_response = exc
    if isinstance(exc, TimeoutError):
        # Timeout. Ditch the original stack trace, those are ugly with asyncio.
        exc = TimeoutError(
            f"LLM check timed out after {llm_cfg.timeout} seconds "
            f"- slow provider or too low max tokens?"
        )
        try:
            # Wait a while longer to get a response.
            response = await asyncio.wait_for(fetch, timeout=20 * llm_cfg.timeout)
            _parse_llm_response(response)
        except httpx.HTTPError as later_exc:
            # The fetch failed on the HTTP layer. Ignore the timeout which is likely a side effect.
            errors = [later_exc]
        except TimeoutError:
            # Timed out even with the longer wait. Report that as a provider issue.
            errors = [
                TimeoutError(
                    f"LLM check timed out, no response within {20 * llm_cfg.timeout} seconds "
                    f"- slow provider or too low max tokens?"
                )
            ]
        except Exception as later_exc:
            # The fetch or parse failed for some reason other than a timeout.
            # Report both the timeout and that error.
            errors = [exc, later_exc]
            err_response = later_exc
        else:
            # The result was valid but came in way too late.
            # Only report the timeout and hope that a retry or another multisample handled it.
            errors = [exc]
        finally:
            # If the call completed late (with a response or an error), and did not get
            # cancelled by a further timeout, update the final latency from OpenRouter.
            if timings is not None and fetch.done() and not fetch.cancelled():
                timings = (timings[0], time.monotonic())
    else:
        # The fetch or parsing didn't time out and returned another error in exc.
        errors = [exc]
        # Try getting the response for extra info if we have one.
        try:
            response = fetch.result()
        except Exception:
            # The fetch failed, exception is already in exc.
            pass

    # If fetch failed on the HTTP layer, that may be a network or OpenRouter issue.
    # Log these and obvious operator problems, but don't report as a provider issue.
    is_provider_issue = not all(
        isinstance(e, httpx.HTTPError) or isinstance(e, OPERATOR_ERRORS) for e in errors
    )

    # Attempt to determine which OpenRouter provider served the failure.
    if stats is None:
        # If the response arrived after initially timing out, look up the provider and cost now.
        stats = _start_stats_lookup(response)
    stats_result = None
    if stats:
        try:
            # Wait for a limited time before reporting the error. Shield so the database record can appear even later.
            stats_result = await asyncio.wait_for(
                asyncio.shield(stats), GENERATION_STATS_REPORT_TIMEOUT
            )
        except TimeoutError:
            logger.info("Generation stats not available in time for the error report")
    provider = _extract_provider(err_response, stats_result)
    if provider is None and isinstance(response, DecisionsV1Response):
        provider = response.provider

    # Attempt to extract as much useful information as possible from what we have.
    usage = None
    finish_reason = None
    content = None
    reasoning = None
    if response is not None:
        try:
            if isinstance(response, DecisionsV1Response):
                usage = response.usage.input_tokens + response.usage.output_tokens
                content = json.dumps(
                    {key: answer.model_dump() for key, answer in response.answers.items()}
                )
            else:
                if response.usage:
                    usage = response.usage.total_tokens
                if response.choices:
                    first = response.choices[0]
                    reasoning = first.message.reasoning or None
                    finish_reason = first.finish_reason
                    if isinstance(first.message.content, str):
                        content = first.message.content
                    elif first.message.content is not None:
                        content = first.message.model_dump_json(
                            exclude={"reasoning", "reasoning_details"} if reasoning else None
                        )
        except Exception:
            logger.warning("Failed to extract info from LLM response", exc_info=True)

    error = LLMError(
        causes=errors,
        fatal=fatal,
        should_report=fatal or (is_provider_issue and llm_cfg.report_provider_issues),
        provider=provider,
        usage=usage,
        finish_reason=finish_reason,
        content=content,
        reasoning=reasoning,
        failed_sample=(
            None
            if timings is None
            else FailedSample(
                "\n".join(f"{type(e).__name__}: {e}" for e in errors),
                _sample_meta(timings, response, stats, provider),
            )
        ),
    )
    error.__cause__ = exc
    logger.error("LLM error occurred", exc_info=error)
    if callable(report):
        try:
            await report(error)
        except Exception:
            logger.error("Error reporting LLM error", exc_info=True)
    return error


def _handle_llm_error_async(
    fetch: asyncio.Task[LLMResponse],
    exc: Exception,
    fatal: bool,
    report: ReportError | None,
    llm_cfg: LLMConfig,
    timings: tuple[float, float] | None,
    stats: asyncio.Task[GenerationResponseData | None] | None,
) -> asyncio.Task[LLMError]:
    """
    Handle an LLM error asynchronously, reporting it to the super admin if configured.

    This is a fire-and-forget wrapper around ``handle_llm_error`` that runs in the background.

    ``timings`` being set implies the LLM did not produce a useful sample and this call is
    responsible for recording the failed sample.
    """
    return spawn_task(
        _handle_llm_error(
            fetch,
            exc,
            fatal=fatal,
            report=report,
            llm_cfg=llm_cfg,
            timings=timings,
            stats=stats,
        ),
        "LLM error handling",
    )


async def llm_check(
    user_message: str,
    system_prompt: str,
    *,
    llm_cfg: LLMConfig = cfg.llm,
    attempt: int = 1,
    recursive: bool = False,
    record_sample: RecordSample | None = None,
    report_error: ReportError | None = None,
) -> Verdict:
    """
    Check the message with the LLM using the given LLM config.

    If the result reaches the multisample threshold and this is not itself a recursive
    (multisample) call, the check is repeated in parallel and the median result is used.

    Each successful sample is passed to record_sample as it comes in, and each failed LLM call
    (including retries) to report_error as the failed_sample of the error, for recording.
    """
    # Wrap the call in a task so we can await it multiple times.
    task = asyncio.create_task(llm_api(user_message, system_prompt, llm_cfg))
    started = time.monotonic()
    timings = None
    result = None
    stats = None
    try:
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=llm_cfg.timeout)
        finally:
            timings = (started, time.monotonic())
            # Look up the generation stats if we got any generation, valid or not.
            stats = _start_stats_lookup(result)
        assert result is not None
        prob, reasoning, usage = _parse_llm_response(result)
        logger.info("LLM result: %s tokens, spam probability: %.2f", usage or "?", prob)
    except Exception as exc:
        assert timings is not None
        # If the error is obviously the operator's problem, don't bother retrying.
        retry = attempt <= llm_cfg.retry_count and not isinstance(exc, OPERATOR_ERRORS)

        # Process the error further asynchronously.
        handle = _handle_llm_error_async(
            task,
            exc,
            fatal=not retry and not recursive,
            report=report_error,
            llm_cfg=llm_cfg,
            timings=timings,
            stats=stats,
        )

        if not retry:
            raise DeferredLLMError(f"{type(exc).__name__}: {exc}", handle) from exc
        await asyncio.sleep(llm_cfg.retry_delay)
        return await llm_check(
            user_message,
            system_prompt,
            llm_cfg=llm_cfg,
            attempt=attempt + 1,
            recursive=recursive,
            record_sample=record_sample,
            report_error=report_error,
        )

    # Complain if the provider returned no reasoning, unless none is expected.
    if llm_cfg.report_no_reasoning and llm_cfg.reasoning_source != "none" and not reasoning.strip():
        exc = ValueError("No reasoning returned by the LLM")
        _handle_llm_error_async(
            task,
            exc,
            fatal=False,
            report=report_error,
            llm_cfg=llm_cfg,
            timings=None,  # The sample is still used, so don't record it as a failure.
            stats=stats,
        )

    sample_id = (
        record_sample(prob, reasoning, _sample_meta(timings, result, stats))
        if record_sample
        else None
    )
    verdict = Verdict.from_samples([Sample(prob, reasoning, sample_id)], llm_cfg.threshold)

    # Multisample if the probability is above the threshold and this is the initial call.
    if not recursive and llm_cfg.multisample_count >= 2 and prob >= llm_cfg.multisample_threshold:
        logger.info(
            "Spam probability %.2f reached multisample threshold, sampling %d more time(s)...",
            prob,
            llm_cfg.multisample_count - 1,
        )
        return await llm_multisample(
            user_message,
            system_prompt,
            verdict,
            llm_cfg.multisample_count,
            llm_cfg=llm_cfg,
            record_sample=record_sample,
            report_error=report_error,
        )

    return verdict


async def llm_multisample(
    user_message: str,
    system_prompt: str,
    original_verdict: Verdict | None,
    count: int,
    *,
    llm_cfg: LLMConfig = cfg.llm,
    record_sample: RecordSample | None = None,
    report_error: ReportError | None = None,
) -> Verdict:
    """
    Extend the samples of the original verdict (which may have none) to the given total count by
    checking the message with the LLM in parallel, and return the verdict of their median.
    """
    samples = list(original_verdict.samples) if original_verdict else []
    count -= len(samples)

    if original_verdict and count < 1:
        return original_verdict

    verdicts = await asyncio.gather(
        *(
            llm_check(
                user_message,
                system_prompt,
                llm_cfg=llm_cfg,
                recursive=True,
                record_sample=record_sample,
                report_error=report_error,
            )
            for _ in range(count)
        ),
        return_exceptions=True,
    )
    samples += [
        sample for result in verdicts if isinstance(result, Verdict) for sample in result.samples
    ]
    if not samples:
        # Every sample failed and there were none to begin with.
        raise next(result for result in verdicts if isinstance(result, BaseException))
    verdict = Verdict.from_samples(samples, llm_cfg.threshold)
    logger.info("Median spam probability: %.2f (%d sample(s))", verdict.prob, len(samples))
    return verdict
