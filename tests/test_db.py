"""Tests for recording and querying messages, checks, samples, actions and mirrors."""

import hashlib, time
from dataclasses import replace
from pathlib import Path

import pytest

from janitorbot import db as D
from janitorbot.config import cfg
from janitorbot.models import FailedSample, MessageSource, Method, Sample, SampleMeta, Verdict
from janitorbot.schema import INTERRUPTED_REASONING

CHAT, OTHER_CHAT = -1, -2
DAY = 86400
NOW = int(time.time())


def source(
    message_id: int,
    sender_id: int = 5,
    *,
    chat_id: int = CHAT,
    age_days: float = 0,
    check_id: int | None = None,
    mentions: tuple[str, ...] = (),
    edited_at: int | None = None,
) -> MessageSource:
    """Return the source of a test message sent the given number of days ago."""
    return MessageSource(
        chat_id=chat_id,
        message_id=message_id,
        timestamp=int(NOW - age_days * DAY),
        sender_id=sender_id,
        mentions=mentions,
        edited_at=edited_at,
        check_id=check_id,
    )


def llm_input(text: str = "hello") -> D.CheckInput:
    """Return the input of an LLM check of the text with the configured LLM."""
    system_prompt = cfg.llm.system_prompt.format(purpose="testing")
    return D.CheckInput(
        t_hash=D.text_hash(text),
        c_hash=D.content_hash(text),
        sp_hash=D.system_prompt_hash(system_prompt, cfg.llm),
        system_prompt=system_prompt,
        llm_cfg=cfg.llm,
    )


def llm_verdict(*probs: float, reasoning: str = "r") -> Verdict:
    """Return an LLM verdict of fresh samples."""
    return Verdict.from_samples((Sample(prob, reasoning) for prob in probs), cfg.llm.threshold)


def rule_verdict(spam: bool, method: Method = "regex") -> Verdict:
    """Return a non-LLM verdict."""
    return Verdict(spam=spam, reasoning=f"{method} reasoning", method=method)


def record(
    src: MessageSource,
    verdict: Verdict,
    check_input: D.CheckInput | None = None,
    kind: D.CheckKind = "primary",
) -> D.RecordResult:
    """Record the verdict, as an LLM check of "hello" if it has samples."""
    if check_input is None:
        check_input = llm_input() if verdict.samples else D.CheckInput()
    return D.record_check(src, verdict, check_input, kind)


def cached_verdict() -> Verdict | None:
    """Return the cached verdict of "hello" with the configured LLM."""
    check_input = llm_input()
    assert check_input.sp_hash and check_input.c_hash
    return D.cached_verdict(check_input.sp_hash, check_input.c_hash, cfg.llm.threshold)


def check(check_id: int) -> D.RecordedCheck:
    """Return the recorded check."""
    (recorded,) = D.checks_by_id([check_id])
    return recorded


def nonspam_messages(count: int, sender_id: int, *, age_days: float, chat_id: int = CHAT) -> None:
    """Record the given number of non-spam messages from the sender."""
    for message_id in range(1000, 1000 + count):
        record(
            source(message_id, sender_id, chat_id=chat_id, age_days=age_days),
            rule_verdict(False, "short"),
        )


class TestChecks:
    def test_pending_check_is_filled_in(self) -> None:
        check_id = D.start_check(source(1, mentions=("@a",)))
        assert check(check_id).status == "pending"

        result = record(source(1, check_id=check_id), llm_verdict(0.1))
        assert result.check_id == check_id
        assert not result.already_spam
        recorded = check(check_id)
        assert (recorded.status, recorded.method, recorded.spam, recorded.prob) == (
            "done",
            "llm",
            False,
            0.1,
        )
        assert [sample.reasoning for sample in recorded.samples] == ["r"]

    def test_filled_check_is_not_overwritten(self) -> None:
        check_id = D.start_check(source(1))
        record(source(1, check_id=check_id), rule_verdict(True))
        second = record(source(1, check_id=check_id), rule_verdict(False, "short"))
        assert second.check_id != check_id
        assert second.already_spam
        assert check(check_id).spam is True

    def test_a_b_test_check_does_not_fill_pending(self) -> None:
        check_id = D.start_check(source(1))
        result = record(source(1, check_id=check_id), llm_verdict(0.9), kind="a_b_test")
        assert result.check_id != check_id
        assert check(check_id).status == "pending"
        assert check(result.check_id).kind == "a_b_test"

    def test_already_spam_ignores_a_b_tests(self) -> None:
        record(source(1), llm_verdict(0.9), kind="a_b_test")
        assert not record(source(1), llm_verdict(0.1)).already_spam
        record(source(1), rule_verdict(True))
        assert record(source(1), rule_verdict(False, "short")).already_spam

    def test_failed_check(self) -> None:
        check_id = D.start_check(source(1))
        D.fail_check(source(1, check_id=check_id), "boom", llm_input())
        recorded = check(check_id)
        assert (recorded.status, recorded.method, recorded.spam, recorded.reasoning) == (
            "failed",
            None,
            None,
            "boom",
        )
        assert recorded.c_hash == D.content_hash("hello")

    def test_interrupted_checks_fail(self) -> None:
        check_id = D.start_check(source(1))
        D.fail_interrupted_checks()
        recorded = check(check_id)
        assert (recorded.status, recorded.reasoning) == ("failed", INTERRUPTED_REASONING)

    def test_edit_updates_message(self) -> None:
        D.start_check(source(1, mentions=("@a",)))
        D.start_check(source(1, mentions=("@b",), edited_at=NOW + 10))
        D.cursor.execute("SELECT mentions FROM messages WHERE message_id = 1")
        assert D.cursor.fetchall() == [("@b",)]
        assert [c.edited_at for c in D.find_checks(5, NOW, None)] == [None, NOW + 10]

    def test_llm_config_recorded_once(self) -> None:
        record(source(1), llm_verdict(0.1))
        record(source(2), llm_verdict(0.2))
        D.cursor.execute("SELECT model, system_prompt FROM llm_configs")
        assert D.cursor.fetchall() == [("test/model", "Purpose: testing")]

    def test_reasoning_source_is_part_of_llm_config(self) -> None:
        output_cfg = cfg.llm.model_copy(update={"reasoning_source": "output"})
        prompt = "Purpose: testing"
        trace_hash = D.system_prompt_hash(prompt, cfg.llm)
        output_hash = D.system_prompt_hash(prompt, output_cfg)
        assert trace_hash != output_hash
        # The default must keep the hashes from before the setting existed.
        key = f"test/model\n0.5\nmedium\n{prompt}"
        assert trace_hash == hashlib.blake2b(key.encode(), digest_size=8).digest()

        check_input = replace(llm_input(), sp_hash=output_hash, llm_cfg=output_cfg)
        D.record_check(source(1), llm_verdict(0.1), check_input)
        D.cursor.execute("SELECT system_prompt_hash, reasoning_source FROM llm_configs")
        assert D.cursor.fetchall() == [(output_hash, "output")]

    def test_output_modality_is_part_of_llm_config(self) -> None:
        decisions_cfg = cfg.llm.model_copy(
            update={"output_modality": "decisions", "reasoning_source": "none"}
        )
        none_cfg = cfg.llm.model_copy(update={"reasoning_source": "none"})
        prompt = "Purpose: testing"
        decisions_hash = D.system_prompt_hash(prompt, decisions_cfg)
        assert decisions_hash != D.system_prompt_hash(prompt, none_cfg)

        check_input = replace(llm_input(), sp_hash=decisions_hash, llm_cfg=decisions_cfg)
        D.record_check(source(1), llm_verdict(0.1), check_input)
        D.cursor.execute("SELECT reasoning_source, output_modality FROM llm_configs")
        assert D.cursor.fetchall() == [("none", "decisions")]


class TestCache:
    def test_cached_verdict_is_median_of_originals(self) -> None:
        assert cached_verdict() is None
        record(source(1), llm_verdict(0.1))
        record(source(2), llm_verdict(0.6, 0.7))
        cached = cached_verdict()
        assert cached is not None and cached.cached
        assert sorted(sample.prob for sample in cached.samples) == [0.1, 0.6, 0.7]
        assert cached.prob == 0.6 and cached.spam

    def test_cached_check_references_originals(self) -> None:
        first = record(source(1), llm_verdict(0.1))
        cached = cached_verdict()
        assert cached is not None
        reused = record(source(2), cached)
        recorded = check(reused.check_id)
        assert recorded.method == "cached" and recorded.cached
        assert recorded.origin_check_ids == [first.check_id]
        assert recorded.samples[0].reasoning == "r"  # From the original sample.
        # Reused samples don't count again.
        again = cached_verdict()
        assert again is not None and len(again.samples) == 1

    def test_partly_reused_verdict_is_llm(self) -> None:
        record(source(1), llm_verdict(0.1))
        cached = cached_verdict()
        assert cached is not None
        extended = Verdict.from_samples([*cached.samples, Sample(0.2, "new")], 0.5)
        recorded = check(record(source(2), extended, kind="resample").check_id)
        assert recorded.method == "llm"
        assert [(s.reasoning, s.origin_check_id is not None) for s in recorded.samples] == [
            ("r", True),
            ("new", False),
        ]


class TestMissedSpam:
    def candidates(self) -> list[int]:
        return [
            c.message_id for c in D.missed_spam_candidates(D.content_hash("hello"), NOW - DAY, 3)
        ]

    def test_candidates(self) -> None:
        record(source(1), llm_verdict(0.1))  # Single sample: candidate.
        record(source(2), llm_verdict(0.1, 0.2, 0.3))  # Enough samples.
        record(source(3), llm_verdict(0.9, 0.8, 0.95))  # Spam.
        record(source(4, age_days=2), llm_verdict(0.1))  # Too old.
        record(source(5), llm_verdict(0.1), kind="a_b_test")  # Not a verdict.
        record(source(6), rule_verdict(False, "short"), llm_input())  # Not an LLM verdict.
        # A/B test samples with the same LLM config count towards the cache.
        cached = cached_verdict()
        assert cached is not None and len(cached.samples) == 9
        record(source(7), cached)  # Cached from enough samples.
        assert self.candidates() == [1]

    def test_later_check_excludes_message(self) -> None:
        record(source(1), llm_verdict(0.1))
        record(source(2), llm_verdict(0.1))
        record(source(1), llm_verdict(0.1, 0.2, 0.3), kind="resample")
        D.start_check(source(2))  # Edited and being checked.
        assert self.candidates() == []

    def test_cached_from_few_samples(self) -> None:
        record(source(1), llm_verdict(0.1))
        cached = cached_verdict()
        assert cached is not None
        record(source(2), cached)
        assert self.candidates() == [1, 2]


class TestUsers:
    def test_established_user(self) -> None:
        nonspam_messages(10, 5, age_days=8)
        assert D.is_established_user(5)

    def test_not_established_without_enough_messages(self) -> None:
        nonspam_messages(9, 5, age_days=8)
        record(source(1, age_days=8), rule_verdict(True))
        D.start_check(source(2, age_days=8))  # Pending checks don't count.
        D.record_join(source(3, age_days=8), [5])  # Joins don't count.
        assert not D.is_established_user(5)

    def test_not_established_when_new(self) -> None:
        nonspam_messages(10, 5, age_days=1)
        assert not D.is_established_user(5)
        D.record_join(source(1, sender_id=6, age_days=8), [5])  # An old join counts as seen.
        assert D.is_established_user(5)

    def test_spam_after_nonspam_counts_as_spam(self) -> None:
        nonspam_messages(10, 5, age_days=8)
        record(source(1000, age_days=8), rule_verdict(True))
        assert not D.is_established_user(5)

    def test_new_user(self) -> None:
        assert not D.is_new_user(CHAT, 5)  # Never seen joining.
        D.record_join(source(1, sender_id=5), [5])
        nonspam_messages(2, 5, age_days=0)
        assert D.is_new_user(CHAT, 5)
        assert not D.is_new_user(OTHER_CHAT, 5)
        nonspam_messages(3, 5, age_days=0)
        assert not D.is_new_user(CHAT, 5)

    def test_old_join_is_not_new(self) -> None:
        D.record_join(source(1, sender_id=5, age_days=3), [5])
        assert not D.is_new_user(CHAT, 5)

    def test_recent_spam_count(self) -> None:
        record(source(1), rule_verdict(True))
        record(source(1), rule_verdict(True))  # Same message.
        record(source(2), rule_verdict(True))
        record(source(3, age_days=2), rule_verdict(True))  # Too old.
        record(source(4), rule_verdict(False, "short"))
        record(source(5), llm_verdict(0.9), kind="a_b_test")  # Not a verdict.
        assert D.recent_spam_count(5) == 2

    def test_user_message_ids(self) -> None:
        D.record_join(source(1, sender_id=6), [5, 6])
        record(source(2), rule_verdict(False, "short"))
        record(source(3), rule_verdict(False, "short"))
        record(source(4, sender_id=6), rule_verdict(False, "short"))
        record(source(5, chat_id=OTHER_CHAT), rule_verdict(False, "short"))
        D.record_deletions(CHAT, [3], True)
        D.record_deletions(CHAT, [2], False)
        assert sorted(D.user_message_ids(CHAT, 5)) == [1, 2]
        assert D.user_message_ids(CHAT, 5, joins_only=True) == [1]
        D.record_deletions(CHAT, [1], True)
        assert D.user_message_ids(CHAT, 5, joins_only=True) == []

    def test_mentioning_messages(self) -> None:
        D.start_check(source(1, mentions=("@bot",)))  # Pending checks count.
        record(source(2, mentions=("@bot", "@other")), rule_verdict(False, "short"))
        record(source(3, mentions=("@botty",)), rule_verdict(False, "short"))
        record(source(4, mentions=("@bot",), age_days=2), rule_verdict(False, "short"))
        D.start_check(source(5, mentions=("@bot",)))
        D.start_check(source(5, mentions=(), edited_at=NOW))  # Edited to not mention.
        assert [m.message_id for m in D.mentioning_messages(CHAT, 5, "@bot", NOW - DAY)] == [1, 2]


class TestSearch:
    def test_find_checks(self) -> None:
        record(source(1), llm_verdict(0.1))
        record(source(2, sender_id=6), llm_verdict(0.1))
        record(source(3, age_days=1), llm_verdict(0.1))
        record(source(4), rule_verdict(False, "short"), D.CheckInput(t_hash=D.text_hash("hi")))
        assert [c.message_id for c in D.find_checks(5, NOW, None)] == [1, 4]
        assert [c.message_id for c in D.find_checks(None, NOW, D.content_hash("hello"))] == [1, 2]
        assert [c.message_id for c in D.find_checks(5, NOW, D.text_hash("hi"), text_only=True)] == [
            4
        ]

    def test_latest_check(self) -> None:
        c_hash = D.content_hash("hello")
        assert D.latest_check(c_hash=c_hash) is None
        first = record(source(1), llm_verdict(0.1))
        cached = cached_verdict()
        assert cached is not None
        record(source(2), cached)
        rule = record(source(3), rule_verdict(True), D.CheckInput(c_hash=c_hash))
        latest = D.latest_check(c_hash=c_hash)
        assert latest is not None and latest.check_id == first.check_id
        latest = D.latest_check(c_hash=c_hash, llm_only=False)
        assert latest is not None and latest.check_id == rule.check_id

    def test_latest_check_kinds(self) -> None:
        c_hash = D.content_hash("hello")
        old_test = record(source(1), llm_verdict(0.1), kind="a_b_test")
        assert D.latest_check(c_hash=c_hash) is None
        # A cached verdict is found if there is nothing else, e.g. reusing A/B test samples.
        verdict = cached_verdict()
        assert verdict is not None
        cached = record(source(2), verdict)
        latest = D.latest_check(c_hash=c_hash)
        assert latest is not None and latest.check_id == cached.check_id
        resample = record(source(1), llm_verdict(0.1), kind="resample")
        new_test = record(source(3), llm_verdict(0.1), kind="a_b_test")
        assert new_test.check_id > old_test.check_id
        latest = D.latest_check(c_hash=c_hash)
        assert latest is not None and latest.check_id == resample.check_id
        latest = D.latest_check(c_hash=c_hash, a_b_test=True)
        assert latest is not None and latest.check_id == new_test.check_id

    def test_actions_attached_to_check(self) -> None:
        result = record(source(1), rule_verdict(True))
        D.record_action("delete", "done", CHAT, message_id=1, check_id=result.check_id)
        D.record_action(
            "ban", "skipped", CHAT, user_id=5, check_id=result.check_id, detail="established"
        )
        D.record_action("delete", "done", CHAT, message_id=2)  # Unrelated.
        assert [(a.kind, a.result, a.detail) for a in check(result.check_id).actions] == [
            ("delete", "done", None),
            ("ban", "skipped", "established"),
        ]


class TestMirrors:
    def test_mirrors(self) -> None:
        D.add_mirror(D.Mirror(-999, 100, CHAT, 1, 5))
        D.add_mirror(D.Mirror(-998, 200, CHAT, 1, 5))  # Another channel.
        D.add_mirror(D.Mirror(-999, 101, OTHER_CHAT, 1, 6))  # Same ID in another chat.
        assert D.find_mirror(-999, 100) == D.Mirror(-999, 100, CHAT, 1, 5)
        assert D.find_mirror(-998, 100) is None
        assert {m.channel_id for m in D.mirrors_of(CHAT, [1])} == {-999, -998}
        D.delete_mirror_records(-999, [100])
        assert [m.channel_id for m in D.mirrors_of(CHAT, [1])] == [-998]

    def test_find_mirrored_checks(self) -> None:
        record(source(1), rule_verdict(True))
        record(source(1, sender_id=6, chat_id=OTHER_CHAT), rule_verdict(False, "short"))
        D.add_mirror(D.Mirror(-999, 100, CHAT, 1, 5))
        assert [c.chat_id for c in D.find_mirrored_checks(-999, 100)] == [CHAT]
        # Migrated mirrors without a source chat match the sender in any chat.
        D.add_mirror(D.Mirror(-999, 101, None, 1, 6))
        assert [c.chat_id for c in D.find_mirrored_checks(-999, 101)] == [OTHER_CHAT]
        assert D.find_mirrored_checks(-999, 102) == []


class TestPurge:
    def test_purge_old_reasonings(self, monkeypatch: pytest.MonkeyPatch) -> None:
        old_llm = record(source(1), llm_verdict(0.1, reasoning="content")).check_id
        old_rule = record(source(2), rule_verdict(True)).check_id
        old_failed = D.start_check(source(3))
        D.fail_check(source(3, check_id=old_failed), "error with content", D.CheckInput())
        # Make the checks old, then record a recent one.
        cutoff_days = cfg.llm.reasoning_retention_days + 1
        D.cursor.execute("UPDATE checks SET checked_at = ?", [NOW - cutoff_days * DAY])
        recent = record(source(4), llm_verdict(0.1, reasoning="recent")).check_id

        D.purge_old_reasonings()

        llm = check(old_llm)
        assert llm.purged and [s.reasoning for s in llm.samples] == [None]
        rule = check(old_rule)
        assert rule.purged and rule.reasoning == "regex reasoning"
        failed = check(old_failed)
        assert failed.purged and failed.reasoning is None
        kept = check(recent)
        assert not kept.purged and [s.reasoning for s in kept.samples] == ["recent"]


class TestChats:
    def test_chat_settings(self) -> None:
        assert D.chat_mode(-2) == cfg.spam.mode
        D.set_chat_setting(-2, "mode", "test")
        assert D.chat_mode(-2) == "test"
        with pytest.raises(ValueError):
            D.set_chat_setting(-3, "mode", "test")
        D.add_chat(-3)
        assert -3 in D.effective_moderated_chats()
        D.remove_chat(-3)
        assert -3 not in D.effective_moderated_chats()

    def test_admins(self) -> None:
        D.add_admin(7)
        assert 7 in D.effective_admins()
        D.remove_admin(7)
        assert 7 not in D.effective_admins()


def meta(generation_id: str | None = None, provider: str | None = None) -> SampleMeta:
    """Return the metadata of a test LLM call."""
    return SampleMeta(
        latency_ms=1200,
        generation_id=generation_id,
        model="test/model",
        provider=provider,
        prompt_tokens=100,
        completion_tokens=20,
        reasoning_tokens=15,
        finish_reason="stop",
    )


def sample_rows(check_id: int) -> list[tuple[object, ...]]:
    """Return the recorded samples of the check as (prob, error, generation_id, provider, cost)."""
    D.cursor.execute(
        """
        SELECT prob, error, generation_id, provider, cost FROM samples
        WHERE check_id = ? ORDER BY sample_id
        """,
        [check_id],
    )
    return D.cursor.fetchall()


def take_sample(check_id: int, prob: float, generation_id: str | None = None) -> Sample:
    """Record a sample of "hello" with the check as it comes in, as the LLM hook does."""
    sample_id = D.record_sample(check_id, llm_input(), prob, "r", meta(generation_id))
    return Sample(prob, "r", sample_id)


class TestRecordSample:
    def test_samples_recorded_as_they_come_in(self) -> None:
        check_id = D.start_check(source(1))
        samples = [take_sample(check_id, 0.6, "gen-1"), take_sample(check_id, 0.8, "gen-2")]
        # The pending check's samples are reused right away.
        cached = cached_verdict()
        assert cached is not None and sorted(s.prob for s in cached.samples) == [0.6, 0.8]
        record(source(1, check_id=check_id), Verdict.from_samples(samples, 0.5))
        recorded = check(check_id)
        assert (recorded.status, recorded.method, recorded.spam) == ("done", "llm", True)
        # The samples aren't recorded again.
        assert sample_rows(check_id) == [
            (0.6, None, "gen-1", None, None),
            (0.8, None, "gen-2", None, None),
        ]

    def test_interrupted_check_samples_are_reused(self) -> None:
        check_id = D.start_check(source(1))
        take_sample(check_id, 0.3)
        D.fail_interrupted_checks()
        assert check(check_id).status == "failed"
        cached = cached_verdict()
        assert cached is not None and [s.prob for s in cached.samples] == [0.3]

    def test_verdict_from_other_checks_is_cached(self) -> None:
        first_id = D.start_check(source(1))
        sample = take_sample(first_id, 0.3)
        # E.g. a resample of another message reusing the samples without taking new ones.
        verdict = Verdict.from_samples([sample], 0.5)
        result = record(source(2), verdict, kind="resample")
        recorded = check(result.check_id)
        assert recorded.method == "cached"
        assert recorded.origin_check_ids == [first_id]

    def test_partly_reused_verdict_is_llm(self) -> None:
        first_id = D.start_check(source(1))
        old = take_sample(first_id, 0.3)
        resample_id = D.start_check(source(1), "resample")
        new = take_sample(resample_id, 0.7)
        verdict = Verdict.from_samples([old, new], 0.5)
        record(source(1, check_id=resample_id), verdict, kind="resample")
        recorded = check(resample_id)
        assert recorded.method == "llm"
        assert [(s.prob, s.origin_check_id) for s in recorded.samples] == [
            (0.7, None),
            (0.3, first_id),
        ]


class TestSampleMetadata:
    def test_metadata_recorded_for_original_samples_only(self) -> None:
        check_id = D.start_check(source(1))
        take_sample(check_id, 0.1, "gen-1")
        D.cursor.execute(
            """
            SELECT latency_ms, generation_id, model, prompt_tokens, completion_tokens,
                reasoning_tokens, finish_reason
            FROM samples WHERE check_id = ?
            """,
            [check_id],
        )
        assert D.cursor.fetchall() == [(1200, "gen-1", "test/model", 100, 20, 15, "stop")]
        cached = cached_verdict()
        assert cached is not None
        reused = record(source(2), cached)
        assert sample_rows(reused.check_id) == [(0.1, None, None, None, None)]

    def test_generation_stats(self) -> None:
        check_id = D.start_check(source(1))
        D.record_sample(check_id, llm_input(), 0.1, "r", meta("gen-1", "early"))
        D.record_generation_stats("gen-1", None, 0.002)
        assert sample_rows(check_id) == [(0.1, None, "gen-1", "early", 0.002)]
        D.record_generation_stats("gen-1", "Provider", 0.003)
        assert sample_rows(check_id) == [(0.1, None, "gen-1", "Provider", 0.003)]


class TestFailedSamples:
    def test_failed_calls_recorded_during_check(self) -> None:
        check_id = D.start_check(source(1))
        D.record_failed_call(check_id, FailedSample("ValueError: bad", meta("gen-1", "Flaky")))
        sample = take_sample(check_id, 0.1, "gen-2")
        record(source(1, check_id=check_id), Verdict.from_samples([sample], 0.5))
        assert sample_rows(check_id) == [
            (None, "ValueError: bad", "gen-1", "Flaky", None),
            (0.1, None, "gen-2", None, None),
        ]
        failed = check(check_id).samples[0]
        assert (failed.prob, failed.error) == (None, "ValueError: bad")

    def test_failed_calls_recorded_after_check(self) -> None:
        # Error handling may finish after the check has failed (or even succeeded).
        check_id = D.start_check(source(1))
        D.fail_check(source(1, check_id=check_id), "error 2", llm_input())
        for i in range(3):
            D.record_failed_call(check_id, FailedSample(f"error {i}", meta()))
        assert [row[1] for row in sample_rows(check_id)] == ["error 0", "error 1", "error 2"]
        assert check(check_id).status == "failed"

    def test_failed_calls_are_not_reused(self) -> None:
        check_id = record(source(1), llm_verdict(0.1)).check_id
        D.record_failed_call(check_id, FailedSample("bad", meta()))
        failed_id = D.start_check(source(2))
        D.record_failed_call(failed_id, FailedSample("bad", meta()))
        D.fail_check(source(2, check_id=failed_id), "boom", llm_input())
        cached = cached_verdict()
        assert cached is not None and [sample.prob for sample in cached.samples] == [0.1]

    def test_failed_calls_do_not_count_as_samples(self) -> None:
        check_id = record(source(1), llm_verdict(0.1)).check_id
        for _ in range(2):
            D.record_failed_call(check_id, FailedSample("bad", meta()))
        assert [
            c.message_id for c in D.missed_spam_candidates(D.content_hash("hello"), NOW - DAY, 3)
        ] == [1]

    def test_failed_resample_is_retried(self) -> None:
        record(source(1), llm_verdict(0.1))
        resample_id = D.start_check(source(1), "resample")
        D.fail_check(source(1, check_id=resample_id), "boom", llm_input(), kind="resample")
        assert check(resample_id).kind == "resample"
        assert [
            c.message_id for c in D.missed_spam_candidates(D.content_hash("hello"), NOW - DAY, 3)
        ] == [1]


class TestPendingCheckKinds:
    def test_a_b_test_check_fills_own_pending_check(self) -> None:
        primary_id = D.start_check(source(1, mentions=("@a",)))
        record(source(1, check_id=primary_id), llm_verdict(0.1))
        a_b_id = D.start_check(source(1), "a_b_test")
        # Starting a non-primary check doesn't change the message.
        D.cursor.execute("SELECT mentions FROM messages WHERE message_id = 1")
        assert D.cursor.fetchall() == [("@a",)]
        result = record(source(1, check_id=a_b_id), llm_verdict(0.9), kind="a_b_test")
        assert result.check_id == a_b_id
        assert (check(a_b_id).kind, check(a_b_id).spam) == ("a_b_test", True)

    def test_pending_check_of_other_kind_is_not_filled(self) -> None:
        primary_id = D.start_check(source(1))
        result = record(source(1, check_id=primary_id), llm_verdict(0.9), kind="a_b_test")
        assert result.check_id != primary_id
        assert check(primary_id).status == "pending"

    def test_failed_a_b_test(self) -> None:
        a_b_id = D.start_check(source(1), "a_b_test")
        D.fail_check(source(1, check_id=a_b_id), "boom", llm_input(), kind="a_b_test")
        (recorded,) = D.find_checks(5, NOW, None)
        assert (recorded.check_id, recorded.kind, recorded.status) == (a_b_id, "a_b_test", "failed")

    def test_interrupted_checks_of_any_kind_fail(self) -> None:
        ids = [D.start_check(source(1), kind) for kind in ("primary", "resample", "a_b_test")]
        D.fail_interrupted_checks()
        assert [check(check_id).status for check_id in ids] == ["failed"] * 3


def test_init_db_loads_existing_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reopening a database file loads its chats and admins and fails its pending checks."""
    # Registers the shared in-memory connection to be restored after the test.
    monkeypatch.setattr(D, "db", D.db)
    monkeypatch.setattr(D, "cursor", D.cursor)
    monkeypatch.setattr(cfg, "db_name", str(tmp_path / "bot.db"))
    D.init_db()
    first = D.db
    D.cursor.execute(
        "INSERT INTO chats (id, purpose, mode, delete_join_leave) VALUES (-7, 'memes', 'test', 1)"
    )
    D.cursor.execute("INSERT INTO admins (id) VALUES (42)")
    check_id = D.start_check(source(1))
    first.commit()
    first.close()
    D.db_chats.clear()
    D.db_admins.clear()

    D.init_db()
    try:
        assert D.db_chats == {-7: D.ChatSettings("memes", "test", True)}
        assert D.db_admins == {42}
        D.cursor.execute("SELECT status FROM checks WHERE check_id = ?", [check_id])
        assert D.cursor.fetchall() == [("failed",)]
    finally:
        D.db.close()
