"""Tests for LLM sampling, sample metadata and failed calls, against a fake OpenRouter API."""

import asyncio
from collections.abc import Iterator
from itertools import count
from types import SimpleNamespace
from typing import Any, cast

import pytest
from openrouter.components import ChatResult, DecisionsV1Response
from pydantic import ValidationError

from janitorbot import llm, util
from janitorbot.config import ABTestConfig, LLMConfig, cfg
from janitorbot.llm import DeferredLLMError, LLMError, llm_check, llm_multisample
from janitorbot.models import SampleMeta, Verdict

LLM_CFG = cfg.llm.model_copy(update={"retry_delay": 0.0, "retry_count": 2, "multisample_count": 3})


def response(content: str, generation_id: str) -> ChatResult:
    """Return a fake chat completion with the content, and no reasoning if the content says so."""
    reasoning = "" if "no reasoning" in content else "because"
    return cast(
        ChatResult,
        SimpleNamespace(
            id=generation_id,
            model="test/model-served",
            usage=SimpleNamespace(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=15),
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=content, reasoning=reasoning),
                )
            ],
        ),
    )


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """
    Replace the OpenRouter API with one answering each call with the next queued content, as
    generations gen-1, gen-2, etc. Content containing "slow" is answered after 100 ms.
    Generation stats are found immediately, with the provider "provider of gen-N", except for
    generations listed in MISSING_STATS (never found) and SLOW_STATS (found after 50 ms).
    """
    contents: list[str] = []
    generation_ids = count(1)

    async def fake_api(user_message: str, system_prompt: str, llm_cfg: LLMConfig) -> ChatResult:
        content = contents.pop(0)
        generation_id = f"gen-{next(generation_ids)}"
        if "slow" in content:
            await asyncio.sleep(0.1)
        return response(content, generation_id)

    async def fake_stats(id: str) -> SimpleNamespace:
        if id in MISSING_STATS:
            raise RuntimeError("not found")
        if id in SLOW_STATS:
            await asyncio.sleep(0.05)
        return SimpleNamespace(data=SimpleNamespace(provider_name=f"provider of {id}"))

    monkeypatch.setattr(llm, "llm_api", fake_api)
    monkeypatch.setattr(llm.or_client.generations, "get_generation_async", fake_stats)
    monkeypatch.setattr(llm, "GENERATION_STATS_DELAYS", (0, 0))
    yield contents


MISSING_STATS = {"gen-404"}
SLOW_STATS = {"gen-408"}


async def drain_background_tasks() -> None:
    """Wait for the background tasks, such as error handling, to finish."""
    while tasks := list(util._background_tasks):  # pyright: ignore[reportPrivateUsage]
        await asyncio.gather(*tasks, return_exceptions=True)
        # Awaiting finished tasks doesn't yield, so yield to let their done callbacks remove them.
        await asyncio.sleep(0)


type Recorded = list[tuple[float, str, SampleMeta]]


def check(
    errors: list[LLMError],
    *,
    multisample: int | None = None,
    llm_cfg: LLMConfig = LLM_CFG,
    recorded: Recorded | None = None,
) -> Verdict:
    """
    Run an LLM check of a test message (or only multisample it the given number of times),
    collecting the reported errors once their handling finishes, and the recorded samples, whose
    sample IDs are 1, 2, etc. in recording order.
    """
    samples: Recorded = [] if recorded is None else recorded

    async def report(error: LLMError) -> None:
        errors.append(error)

    def record(prob: float, reasoning: str, meta: SampleMeta) -> int:
        samples.append((prob, reasoning, meta))
        return len(samples)

    async def run() -> Verdict:
        try:
            if multisample is not None:
                return await llm_multisample(
                    "message",
                    "prompt",
                    None,
                    multisample,
                    llm_cfg=llm_cfg,
                    report_error=report,
                    record_sample=record,
                )
            return await llm_check(
                "message", "prompt", llm_cfg=llm_cfg, report_error=report, record_sample=record
            )
        finally:
            await drain_background_tasks()

    return asyncio.run(run())


def failed_generations(errors: list[LLMError]) -> list[str | None]:
    """Return the generation IDs of the failed calls of the errors, in order."""
    return sorted(
        (error.failed_sample.meta.generation_id for error in errors if error.failed_sample),
        key=str,
    )


def test_samples_recorded_as_they_come_in(api: list[str]) -> None:
    api.append('{"prob": 0.1}')
    errors: list[LLMError] = []
    recorded: Recorded = []
    verdict = check(errors, recorded=recorded)
    assert errors == []
    (sample,) = verdict.samples
    assert (sample.prob, sample.reasoning, sample.sample_id) == (0.1, "because", 1)
    ((prob, reasoning, meta),) = recorded
    assert (prob, reasoning) == (0.1, "because")
    assert (
        meta.generation_id,
        meta.model,
        meta.prompt_tokens,
        meta.completion_tokens,
        meta.reasoning_tokens,
        meta.finish_reason,
    ) == ("gen-1", "test/model-served", 100, 20, 15, "stop")
    assert meta.latency_ms >= 0


def test_multisamples_recorded_as_they_come_in(api: list[str]) -> None:
    api.extend(['{"prob": 0.9}', '{"prob": 0.8}', '{"prob": 0.7}'])
    recorded: Recorded = []
    verdict = check([], recorded=recorded)
    assert sorted(meta.generation_id or "" for _, _, meta in recorded) == [
        "gen-1",
        "gen-2",
        "gen-3",
    ]
    assert {sample.sample_id for sample in verdict.samples} == {1, 2, 3}
    assert not verdict.cached


def test_failed_attempt_is_reported_with_retry(api: list[str]) -> None:
    api.extend(["not json", '{"prob": 0.1}'])
    errors: list[LLMError] = []
    verdict = check(errors)
    assert [sample.prob for sample in verdict.samples] == [0.1]
    (error,) = errors
    assert not error.fatal
    assert error.failed_sample is not None
    assert error.failed_sample.error.startswith("JSONDecodeError: ")
    assert error.failed_sample.meta.generation_id == "gen-1"
    assert error.failed_sample.meta.prompt_tokens == 100


def test_all_attempts_failing(api: list[str]) -> None:
    api.extend(["not json", '{"prob": "high"}', "{}"])
    errors: list[LLMError] = []
    with pytest.raises(DeferredLLMError) as raised:
        check(errors)
    assert str(raised.value) == "KeyError: 'prob'"
    assert failed_generations(errors) == ["gen-1", "gen-2", "gen-3"]
    assert [error.fatal for error in errors] == [False, False, True]
    assert errors[1].failed_sample is not None
    assert errors[1].failed_sample.error == "ValueError: Invalid prob value: str: high"


def test_multisample_reports_failures(api: list[str]) -> None:
    # The first sample triggers multisampling; of the two more, one fails every attempt.
    api.extend(['{"prob": 0.9}', '{"prob": 0.8}', "x", "x", "x"])
    errors: list[LLMError] = []
    verdict = check(errors)
    assert sorted(sample.prob for sample in verdict.samples) == [0.8, 0.9]
    assert verdict.spam
    assert failed_generations(errors) == ["gen-3", "gen-4", "gen-5"]


def test_multisample_all_failing(api: list[str]) -> None:
    api.extend(["x"] * 6)
    errors: list[LLMError] = []
    with pytest.raises(DeferredLLMError):
        check(errors, multisample=2)
    assert len(failed_generations(errors)) == 6


def test_missing_reasoning_is_not_a_failed_sample(api: list[str]) -> None:
    api.append('{"prob": 0.1, "x": "no reasoning"}')
    errors: list[LLMError] = []
    verdict = check(errors)
    assert len(verdict.samples) == 1
    (error,) = errors
    assert error.failed_sample is None


def test_generation_stats_looked_up_for_every_call(api: list[str]) -> None:
    api.extend(["not json", '{"prob": 0.1}'])
    errors: list[LLMError] = []

    recorded: Recorded = []

    async def run() -> str | None:
        async def report(error: LLMError) -> None:
            errors.append(error)

        def record(prob: float, reasoning: str, meta: SampleMeta) -> int:
            recorded.append((prob, reasoning, meta))
            return len(recorded)

        await llm_check(
            "message", "prompt", llm_cfg=LLM_CFG, report_error=report, record_sample=record
        )
        await drain_background_tasks()
        ((_, _, meta),) = recorded
        assert meta.stats is not None
        stats = await meta.stats
        return stats.provider_name if stats else None

    sample_provider = asyncio.run(run())
    # The successful sample's lookup is available for recording.
    assert sample_provider == "provider of gen-2"
    # The report of the failed call waits for its lookup and includes the provider.
    (error,) = errors
    assert error.provider == "provider of gen-1"
    assert error.failed_sample is not None
    assert error.failed_sample.meta.provider == "provider of gen-1"
    assert error.failed_sample.meta.stats is not None


def test_report_without_generation_stats(api: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "MISSING_STATS", {"gen-1"})
    api.extend(["not json", '{"prob": 0.1}'])
    errors: list[LLMError] = []
    check(errors)
    (error,) = errors
    assert error.provider is None
    assert error.failed_sample is not None and error.failed_sample.meta.generation_id == "gen-1"


def test_report_does_not_wait_for_slow_stats(
    api: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(globals(), "SLOW_STATS", {"gen-1"})
    monkeypatch.setattr(llm, "GENERATION_STATS_REPORT_TIMEOUT", 0.01)
    api.extend(["not json", '{"prob": 0.1}'])
    errors: list[LLMError] = []

    async def run() -> str | None:
        async def report(error: LLMError) -> None:
            errors.append(error)

        await llm_check("message", "prompt", llm_cfg=LLM_CFG, report_error=report)
        await drain_background_tasks()
        (error,) = errors
        assert error.failed_sample is not None and error.failed_sample.meta.stats is not None
        # The lookup still completes for recording.
        stats = await error.failed_sample.meta.stats
        return stats.provider_name if stats else None

    assert asyncio.run(run()) == "provider of gen-1"
    assert errors[0].provider is None


def test_late_response_latency(api: list[str]) -> None:
    # The first call times out but its response arrives later; the retry succeeds in time.
    api.extend(['{"prob": 0.1, "x": "slow"}', '{"prob": 0.2}'])
    errors: list[LLMError] = []
    verdict = check(errors, llm_cfg=LLM_CFG.model_copy(update={"timeout": 0.05}))
    assert [sample.prob for sample in verdict.samples] == [0.2]
    (error,) = errors
    assert error.failed_sample is not None
    meta = error.failed_sample.meta
    # The late response's metadata and latency are recorded, not those at the timeout.
    assert meta.generation_id == "gen-1"
    assert meta.latency_ms >= 95
    assert error.failed_sample.error.startswith("TimeoutError: ")


def test_timeout_without_response_latency(api: list[str]) -> None:
    # The response doesn't arrive even within the longer wait, so the timeout is recorded.
    api.extend(['{"prob": 0.1, "x": "slow"}', '{"prob": 0.2}'])
    errors: list[LLMError] = []
    check(errors, llm_cfg=LLM_CFG.model_copy(update={"timeout": 0.002}))
    (error,) = errors
    assert error.failed_sample is not None
    meta = error.failed_sample.meta
    assert meta.generation_id is None
    assert meta.latency_ms < 95


def test_output_reasoning_is_preferred(api: list[str]) -> None:
    api.append('{"reasoning": "from output", "prob": 0.1}')
    recorded: Recorded = []
    verdict = check([], recorded=recorded)
    assert [sample.reasoning for sample in verdict.samples] == ["from output"]
    assert recorded[0][1] == "from output"


@pytest.mark.parametrize("reasoning", ['""', "null"])
def test_empty_output_reasoning_falls_back_to_trace(api: list[str], reasoning: str) -> None:
    api.append(f'{{"reasoning": {reasoning}, "prob": 0.1}}')
    verdict = check([])
    assert [sample.reasoning for sample in verdict.samples] == ["because"]


def test_reasoning_requested_before_prob(monkeypatch: pytest.MonkeyPatch) -> None:
    requests: list[dict[str, Any]] = []

    async def fake_send(**kwargs: Any) -> ChatResult:
        requests.append(kwargs)
        return response('{"prob": 0.1}', "gen-1")

    monkeypatch.setattr(llm.or_client.chat, "send_async", fake_send)
    for source in ("trace", "output"):
        llm_cfg = LLM_CFG.model_copy(update={"reasoning_source": source})
        asyncio.run(llm.llm_api("message", "prompt", llm_cfg))
    schemas = [request["response_format"].json_schema.schema_ for request in requests]
    assert [list(schema["properties"]) for schema in schemas] == [["prob"], ["reasoning", "prob"]]
    assert [schema["required"] for schema in schemas] == [["prob"], ["reasoning", "prob"]]


def test_a_b_test_reasoning_source() -> None:
    llm_cfg = LLM_CFG.model_copy(update={"reasoning_source": "output"})
    assert llm_cfg.a_b_test_config() is None
    a_b_test = ABTestConfig(reasoning_source="trace")
    b_cfg = llm_cfg.model_copy(update={"a_b_test": a_b_test}).a_b_test_config()
    assert b_cfg is not None and b_cfg.reasoning_source == "trace"


def test_no_reasoning_expected(api: list[str]) -> None:
    api.append('{"prob": 0.1, "x": "no reasoning"}')
    errors: list[LLMError] = []
    check(errors, llm_cfg=LLM_CFG.model_copy(update={"reasoning_source": "none"}))
    assert errors == []


DECISIONS_CFG = LLM_CFG.model_copy(
    update={"output_modality": "decisions", "reasoning_source": "none"}
)
EVIDENCE_CFG = DECISIONS_CFG.model_copy(update={"reasoning_source": "evidence"})


def evidence(text: str) -> dict[str, Any]:
    """Return an evidence excerpt as in a decisions response."""
    return {"start": 0, "end": 1, "text": text, "score": 0.9, "sources": []}


@pytest.fixture
def decisions(api: list[str], monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], list[Any]]:
    """
    Replace the Decisions API with one answering each call with the next queued answer. Return the
    queue and the list where the arguments of each call are added.
    """
    answers: list[Any] = []
    requests: list[Any] = []

    async def fake_create(**kwargs: Any) -> DecisionsV1Response:
        requests.append(kwargs)
        return DecisionsV1Response.model_validate(
            {
                "id": f"gen-dec-{len(requests)}",
                "model": "test/decider-served",
                "provider": "Decider",
                "answers": {"spam": answers.pop(0)},
                "usage": {"input_tokens": 100, "output_tokens": 2},
            }
        )

    # Undo the replacement of llm_api by the api fixture, whose generation stats are still used.
    monkeypatch.setattr(llm, "llm_api", REAL_LLM_API)
    monkeypatch.setattr(llm.or_client.decisions, "create_async", fake_create)
    return answers, requests


REAL_LLM_API = llm.llm_api


def test_decision(decisions: tuple[list[Any], list[Any]]) -> None:
    answers, requests = decisions
    answers.append({"type": "noul", "noul": 0.1})
    errors: list[LLMError] = []
    recorded: Recorded = []
    verdict = check(errors, llm_cfg=DECISIONS_CFG, recorded=recorded)
    assert errors == []
    assert (verdict.prob, verdict.reasoning) == (0.1, "")
    ((_, _, meta),) = recorded
    assert (meta.generation_id, meta.model, meta.provider) == (
        "gen-dec-1",
        "test/decider-served",
        "Decider",
    )
    assert (meta.prompt_tokens, meta.completion_tokens) == (100, 2)
    (request,) = requests
    assert (request["model"], request["state"]) == ("test/model", "message")
    assert request["questions"]["spam"].instructions == "prompt"


def test_decision_evidence(decisions: tuple[list[Any], list[Any]]) -> None:
    answers, requests = decisions
    excerpts = [evidence("USER: Hi all"), evidence("Buy crypto")]
    answers.append({"type": "noul", "noul": 0.1, "evidence": excerpts})
    errors: list[LLMError] = []
    verdict = check(errors, llm_cfg=EVIDENCE_CFG)
    assert errors == []
    assert verdict.reasoning == "Evidence: Hi all\nEvidence: Buy crypto"
    assert requests[0]["state"] == [{"role": "user", "content": "message"}]


def test_missing_decision_evidence_is_reported(decisions: tuple[list[Any], list[Any]]) -> None:
    answers, _ = decisions
    answers.append({"type": "noul", "noul": 0.1})
    errors: list[LLMError] = []
    check(errors, llm_cfg=EVIDENCE_CFG)
    (error,) = errors
    assert "No reasoning returned" in str(error)
    assert error.failed_sample is None


def test_refused_decision_is_retried(decisions: tuple[list[Any], list[Any]]) -> None:
    answers, _ = decisions
    answers.extend([{"type": "refusal"}, {"type": "noul", "noul": 0.2}])
    errors: list[LLMError] = []
    verdict = check(errors, llm_cfg=DECISIONS_CFG)
    assert verdict.prob == 0.2
    (error,) = errors
    assert error.usage == 102
    assert error.content is not None and "refusal" in error.content
    assert error.failed_sample is not None
    assert error.failed_sample.error == "ValueError: Invalid answer type: refusal"
    assert error.failed_sample.meta.generation_id == "gen-dec-1"


@pytest.mark.parametrize(
    ("overrides", "valid"),
    [
        ({"output_modality": "decisions"}, False),
        ({"output_modality": "decisions", "reasoning_source": "output"}, False),
        ({"output_modality": "decisions", "reasoning_source": "evidence"}, True),
        ({"output_modality": "decisions", "reasoning_source": "none"}, True),
        ({"reasoning_source": "evidence"}, False),
        ({"reasoning_source": "none"}, True),
    ],
)
def test_reasoning_source_must_match_modality(overrides: dict[str, str], valid: bool) -> None:
    base = LLM_CFG.model_dump()
    for config in (base | overrides, base | {"a_b_test": overrides}):
        if valid:
            LLMConfig.model_validate(config)
        else:
            with pytest.raises(ValidationError, match="reasoning_source must be one of"):
                LLMConfig.model_validate(config)
