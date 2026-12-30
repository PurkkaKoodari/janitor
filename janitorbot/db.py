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


import hashlib, sqlite3, time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from janitorbot.config import LLMConfig, Mode, cfg
from janitorbot.models import FailedSample, MessageSource, Method, Sample, SampleMeta, Verdict
from janitorbot.schema import INTERRUPTED_REASONING, migrate

type CheckKind = Literal["primary", "resample", "a_b_test"]
type CheckStatus = Literal["pending", "done", "failed"]
type ActionKind = Literal["report", "delete", "ban"]
type ActionResult = Literal["done", "skipped", "failed"]

# Assigned by init_db(), so that importing this module doesn't touch the database.
db: sqlite3.Connection
cursor: sqlite3.Cursor


def fail_interrupted_checks() -> None:
    """Mark checks still pending as failed, as they were interrupted by a restart."""
    cursor.execute(
        "UPDATE checks SET status = 'failed', reasoning = ? WHERE status = 'pending'",
        [INTERRUPTED_REASONING],
    )
    db.commit()


@dataclass
class ChatSettings:
    """Per-chat settings stored in the chats table. None means the config default."""

    purpose: str | None = None
    mode: Mode | None = None
    delete_join_leave: bool | None = None


# In-memory copies of the chats and admins tables, loaded by init_db().
db_chats: dict[int, ChatSettings] = {}
db_admins: set[int] = set()


def init_db() -> None:
    """
    Open and migrate the configured database, fail checks interrupted by a restart, and load the
    in-memory chats and admins. Must be called once before using anything else in this module.
    """
    global db, cursor
    db = sqlite3.connect(cfg.db_name)
    cursor = db.cursor()
    migrate(
        db,
        channel=cfg.channel_forwarding.channel,
        source_chats=cfg.channel_forwarding.source,
        a_b_threshold=(cfg.llm.a_b_test_config() or cfg.llm).threshold,
    )
    cursor.execute("PRAGMA foreign_keys = ON")
    fail_interrupted_checks()

    cursor.execute("SELECT id, purpose, mode, delete_join_leave FROM chats")
    for chat_id, purpose, mode, delete_join_leave in cursor.fetchall():
        db_chats[chat_id] = ChatSettings(
            purpose=purpose,
            mode=mode,
            delete_join_leave=None if delete_join_leave is None else bool(delete_join_leave),
        )
    cursor.execute("SELECT id FROM admins")
    db_admins.update(user_id for (user_id,) in cursor.fetchall())


type SQLValue = int | float | str | bytes | None


def _inserted_id() -> int:
    """Return the ID of the row just inserted with the cursor."""
    row_id = cursor.lastrowid
    assert row_id, "No row was inserted"
    return row_id


def effective_admins() -> frozenset[int]:
    return frozenset(cfg.admins) | db_admins


def effective_moderated_chats() -> frozenset[int]:
    return cfg.moderated_chats | frozenset(db_chats.keys())


def effective_spam_checked_chats() -> frozenset[int]:
    return effective_moderated_chats() | effective_admins()


def effective_member_chats() -> frozenset[int]:
    return effective_moderated_chats() | {cfg.channel_forwarding.channel}


def chat_settings(chat_id: int) -> ChatSettings:
    """Return the chat's setting overrides from the database (all None if there are none)."""
    return db_chats.get(chat_id) or ChatSettings()


def chat_purpose(chat_id: int) -> str:
    """Return the chat's purpose for the LLM, falling back to the config."""
    return chat_settings(chat_id).purpose or cfg.llm.chat_purposes.get(
        str(chat_id), cfg.llm.chat_purposes["default"]
    )


def chat_mode(chat_id: int) -> Mode:
    """Return the chat's moderation mode, falling back to the config."""
    return chat_settings(chat_id).mode or cfg.spam.mode


def chat_deletes_join_leave(chat_id: int) -> bool:
    """Return whether join/leave system messages are deleted in the chat."""
    delete_join_leave = chat_settings(chat_id).delete_join_leave
    return cfg.chats.delete_join_leave if delete_join_leave is None else delete_join_leave


def add_chat(chat_id: int) -> None:
    """Add a chat to the chats table with default settings, if not already present."""
    cursor.execute("INSERT OR IGNORE INTO chats (id) VALUES (?)", [chat_id])
    db.commit()
    db_chats.setdefault(chat_id, ChatSettings())


def remove_chat(chat_id: int) -> None:
    """Remove a chat and its settings from the chats table."""
    cursor.execute("DELETE FROM chats WHERE id = ?", [chat_id])
    db.commit()
    db_chats.pop(chat_id, None)


def set_chat_setting(
    chat_id: int, setting: Literal["purpose", "mode", "delete_join_leave"], value: object
) -> None:
    """
    Set a setting (None for the config default) for a moderated chat. Chats moderated via the
    config get a row on their first override.
    """
    if chat_id not in effective_moderated_chats():
        raise ValueError(f"Chat {chat_id} is not moderated")
    cursor.execute(
        f"""
        INSERT INTO chats (id, {setting})
        VALUES (?, ?)
        ON CONFLICT(id) DO UPDATE
        SET {setting} = excluded.{setting}
        """,
        [chat_id, value],
    )
    db.commit()
    setattr(db_chats.setdefault(chat_id, ChatSettings()), setting, value)


def add_admin(user_id: int) -> None:
    """Add a dynamic admin."""
    cursor.execute("INSERT OR IGNORE INTO admins (id) VALUES (?)", [user_id])
    db.commit()
    db_admins.add(user_id)


def remove_admin(user_id: int) -> None:
    """Remove a dynamic admin."""
    cursor.execute("DELETE FROM admins WHERE id = ?", [user_id])
    db.commit()
    db_admins.discard(user_id)


def system_prompt_hash(system_prompt: str, llm_cfg: LLMConfig) -> bytes:
    """
    Hash the system prompt and the LLM settings affecting the verdict into a 64-bit verdict cache
    key component.
    """
    key = f"{llm_cfg.model}\n{llm_cfg.temperature}\n{llm_cfg.reasoning_effort}\n{system_prompt}"
    if llm_cfg.reasoning_source != "trace":
        # Only added when not the default, to keep verdicts cached before the setting existed.
        key = f"reasoning_source={llm_cfg.reasoning_source}\n{key}"
    if llm_cfg.output_modality != "text":
        key = f"output_modality={llm_cfg.output_modality}\n{key}"
    return hashlib.blake2b(key.encode(), digest_size=8).digest()


def content_hash(llm_user_message: str) -> bytes:
    """Hash the user message fed to the LLM into a 128-bit key."""
    return hashlib.blake2b(llm_user_message.encode(), digest_size=16).digest()


def text_hash(text: str) -> bytes:
    """Hash the message text into a 128-bit key."""
    return content_hash(text.strip())


@dataclass(frozen=True)
class CheckInput:
    """What a check evaluated: the hashes of the message and the LLM config, where known."""

    t_hash: bytes | None = None
    c_hash: bytes | None = None
    sp_hash: bytes | None = None
    system_prompt: str | None = None
    llm_cfg: LLMConfig | None = None


def _ensure_message(source: MessageSource, new_version: bool) -> None:
    """
    Store the message if not yet recorded. For a new version of the message, also update its
    mentions and caller.
    """
    cursor.execute(
        f"""
        INSERT INTO messages (chat_id, message_id, kind, sender_id, caller_id, sent_at, mentions)
        VALUES (?, ?, 'message', ?, ?, ?, ?)
        ON CONFLICT (chat_id, message_id) DO {"""UPDATE SET
            mentions = excluded.mentions,
            caller_id = COALESCE(excluded.caller_id, caller_id)
        """ if new_version else "NOTHING"}
        """,
        [
            source.chat_id,
            source.message_id,
            source.sender_id,
            source.caller_id,
            source.timestamp,
            " ".join(source.mentions) or None,
        ],
    )


def start_check(source: MessageSource, kind: CheckKind = "primary") -> int:
    """
    Store a pending check of the message, so that failed LLM calls can be recorded with it as they
    happen. A primary check is of a new message version, which is stored, so that the message can
    be acted on before the check completes. Return the check ID, which record_check or fail_check
    fills in when given a source with it.
    """
    _ensure_message(source, new_version=kind == "primary")
    cursor.execute(
        """
        INSERT INTO checks (chat_id, message_id, kind, status, checked_at, edited_at)
        VALUES (?, ?, ?, 'pending', ?, ?)
        """,
        [source.chat_id, source.message_id, kind, int(time.time()), source.edited_at],
    )
    db.commit()
    return _inserted_id()


def _store_llm_config(check_input: CheckInput) -> None:
    """Store the LLM config behind the system prompt hash of the check input, if known."""
    if check_input.sp_hash and check_input.system_prompt and check_input.llm_cfg:
        cursor.execute(
            """
            INSERT OR IGNORE INTO llm_configs (
                system_prompt_hash, model, temperature, reasoning_effort, system_prompt,
                reasoning_source, output_modality
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                check_input.sp_hash,
                check_input.llm_cfg.model,
                check_input.llm_cfg.temperature,
                check_input.llm_cfg.reasoning_effort,
                check_input.system_prompt,
                check_input.llm_cfg.reasoning_source,
                check_input.llm_cfg.output_modality,
            ],
        )


def _store_check(
    source: MessageSource,
    kind: CheckKind,
    check_input: CheckInput,
    *,
    status: CheckStatus,
    method: Method | None = None,
    spam: bool | None = None,
    prob: float | None = None,
    reasoning: str | None = None,
) -> int:
    """
    Store a finished check, filling in the source's pending check of the same kind, if any.
    Return the check ID.
    """
    _store_llm_config(check_input)
    result: dict[str, SQLValue] = {
        "status": status,
        "method": method,
        "spam": spam,
        "prob": prob,
        "reasoning": reasoning,
        "system_prompt_hash": check_input.sp_hash,
        "content_hash": check_input.c_hash,
        "text_hash": check_input.t_hash,
    }
    if source.check_id is not None:
        cursor.execute(
            f"""
            UPDATE checks SET {", ".join(f"{column} = ?" for column in result)}
            WHERE check_id = ? AND kind = ? AND status = 'pending'
            """,
            [*result.values(), source.check_id, kind],
        )
        if cursor.rowcount:
            return source.check_id
    _ensure_message(source, new_version=False)
    result |= {
        "chat_id": source.chat_id,
        "message_id": source.message_id,
        "kind": kind,
        "checked_at": int(time.time()),
        "edited_at": source.edited_at,
    }
    cursor.execute(
        f"""
        INSERT INTO checks ({", ".join(result)})
        VALUES ({", ".join("?" * len(result))})
        """,
        list(result.values()),
    )
    return _inserted_id()


@dataclass(frozen=True, eq=False)
class RecordResult:
    """The result of recording a verdict."""

    check_id: int
    already_spam: bool
    """Whether another check had already deemed the message spam, i.e. it was already acted on."""


def record_check(
    source: MessageSource,
    verdict: Verdict,
    check_input: CheckInput,
    kind: CheckKind = "primary",
) -> RecordResult:
    """
    Store a verdict of a message. The source's pending check of the same kind, if any, is filled
    in. Samples recorded with the check as they came in are kept, samples recorded with other
    checks are stored as references to them, and unrecorded samples are stored as new. An LLM
    verdict with no samples of its own is recorded as cached.

    A/B test checks don't affect the message's verdict, only verdict caching and searches.
    """
    already_spam = False
    if kind != "a_b_test":
        cursor.execute(
            """
            SELECT 1 FROM checks
            WHERE chat_id = ? AND message_id = ? AND status = 'done' AND spam
            AND kind != 'a_b_test'
            LIMIT 1
            """,
            [source.chat_id, source.message_id],
        )
        already_spam = cursor.fetchone() is not None
    check_id = _store_check(
        source,
        kind,
        check_input,
        status="done",
        method=verdict.method,
        spam=verdict.spam,
        prob=verdict.prob if verdict.samples else None,
        # LLM verdicts have their reasoning in the samples.
        reasoning=None if verdict.samples else verdict.reasoning,
    )
    cursor.execute("SELECT sample_id FROM samples WHERE check_id = ?", [check_id])
    own = {row[0] for row in cursor.fetchall()}
    reused = [sample for sample in verdict.samples if sample.sample_id not in own]
    for sample in reused:
        if sample.sample_id is None:
            _insert_sample(check_id, None, prob=sample.prob, reasoning=sample.reasoning)
        else:
            _insert_sample(check_id, None, prob=sample.prob, reused_sample_id=sample.sample_id)
    if (
        verdict.method == "llm"
        and verdict.samples
        and all(sample.sample_id is not None for sample in reused)
        and len(reused) == len(verdict.samples)
    ):
        cursor.execute("UPDATE checks SET method = 'cached' WHERE check_id = ?", [check_id])
    db.commit()
    return RecordResult(check_id, already_spam)


def record_sample(
    check_id: int, check_input: CheckInput, prob: float, reasoning: str, meta: SampleMeta
) -> int:
    """
    Store a successful LLM sample of the pending check as it comes in, and return its ID. The
    check's input is stored too, so the sample is reused for verdict caching right away.
    """
    _store_llm_config(check_input)
    cursor.execute(
        """
        UPDATE checks
        SET system_prompt_hash = ?, content_hash = ?, text_hash = COALESCE(?, text_hash)
        WHERE check_id = ? AND content_hash IS NULL
        """,
        [check_input.sp_hash, check_input.c_hash, check_input.t_hash, check_id],
    )
    sample_id = _insert_sample(check_id, meta, prob=prob, reasoning=reasoning)
    db.commit()
    return sample_id


def fail_check(
    source: MessageSource, error: str, check_input: CheckInput, kind: CheckKind = "primary"
) -> None:
    """
    Store a check of a message that failed, filling in the source's pending check of the same kind,
    if any.
    """
    _store_check(source, kind, check_input, status="failed", reasoning=error)
    db.commit()


def _insert_sample(
    check_id: int,
    meta: SampleMeta | None,
    *,
    prob: float | None = None,
    reasoning: str | None = None,
    error: str | None = None,
    reused_sample_id: int | None = None,
) -> int:
    """
    Insert a sample of the check, or a failed call with its error, with the LLM call metadata if
    any. Return its ID.
    """
    values: dict[str, SQLValue] = {
        "check_id": check_id,
        "prob": prob,
        "reasoning": reasoning,
        "error": error,
        "reused_sample_id": reused_sample_id,
        "latency_ms": meta.latency_ms if meta else None,
        "generation_id": meta.generation_id if meta else None,
        "model": meta.model if meta else None,
        "provider": meta.provider if meta else None,
        "prompt_tokens": meta.prompt_tokens if meta else None,
        "completion_tokens": meta.completion_tokens if meta else None,
        "reasoning_tokens": meta.reasoning_tokens if meta else None,
        "finish_reason": meta.finish_reason if meta else None,
    }
    cursor.execute(
        f"""
        INSERT INTO samples ({", ".join(values)})
        VALUES ({", ".join("?" * len(values))})
        """,
        list(values.values()),
    )
    return _inserted_id()


def record_failed_call(check_id: int, failure: FailedSample) -> None:
    """
    Store a failed LLM call of the check as a sample without a probability. Failed calls don't
    affect verdicts, so they can be recorded at any time, also after the check has completed.
    """
    _insert_sample(check_id, failure.meta, error=failure.error)
    db.commit()


def record_generation_stats(generation_id: str, provider: str | None, cost: float | None) -> None:
    """Store the provider and cost of the samples of the generation, looked up after recording."""
    cursor.execute(
        """
        UPDATE samples SET provider = COALESCE(?, provider), cost = ?
        WHERE generation_id = ?
        """,
        [provider, cost, generation_id],
    )
    db.commit()


def record_join(source: MessageSource, user_ids: Iterable[int]) -> None:
    """Store a join message with the joined users."""
    cursor.execute(
        """
        INSERT OR IGNORE INTO messages (chat_id, message_id, kind, sender_id, sent_at)
        VALUES (?, ?, 'join', ?, ?)
        """,
        [source.chat_id, source.message_id, source.sender_id, source.timestamp],
    )
    cursor.executemany(
        "INSERT OR IGNORE INTO joins VALUES (?, ?, ?)",
        [(source.chat_id, source.message_id, user_id) for user_id in user_ids],
    )
    db.commit()


def record_action(
    kind: ActionKind,
    result: ActionResult,
    chat_id: int,
    *,
    message_id: int | None = None,
    user_id: int | None = None,
    check_id: int | None = None,
    detail: str | None = None,
    report_chat_id: int | None = None,
    report_message_id: int | None = None,
) -> None:
    """
    Store an action taken (or skipped) on a message or user, optionally caused by a check. Reports
    also store where the report was sent.
    """
    cursor.execute(
        """
        INSERT INTO actions (
            kind, result, chat_id, message_id, user_id, check_id, detail, report_chat_id,
            report_message_id, timestamp
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            kind,
            result,
            chat_id,
            message_id,
            user_id,
            check_id,
            detail,
            report_chat_id,
            report_message_id,
            int(time.time()),
        ],
    )
    db.commit()


def record_deletions(
    chat_id: int,
    message_ids: Iterable[int],
    success: bool,
    check_id: int | None = None,
    detail: str | None = None,
) -> None:
    """Store the deletion (or failed deletion) of the given messages."""
    for message_id in message_ids:
        record_action(
            "delete",
            "done" if success else "failed",
            chat_id,
            message_id=message_id,
            check_id=check_id,
            detail=detail,
        )


def cached_verdict(sp_hash: bytes, c_hash: bytes, threshold: float) -> Verdict | None:
    """
    Return the median of all recorded original LLM samples for the same LLM user message and
    system prompt, including A/B test checks, as a cached verdict.
    """
    cursor.execute(
        """
        SELECT s.sample_id, s.prob, s.reasoning FROM samples s
        JOIN checks c USING (check_id)
        WHERE c.content_hash = ? AND c.system_prompt_hash = ? AND s.reused_sample_id IS NULL
        AND s.prob IS NOT NULL
        """,
        [c_hash, sp_hash],
    )
    samples = [
        Sample(prob, reasoning or "", sample_id) for sample_id, prob, reasoning in cursor.fetchall()
    ]
    if not samples:
        return None
    return Verdict.from_samples(
        samples,
        threshold,
        reasoning="Cached LLM verdict from previous message",
        method="cached",
    )


@dataclass(eq=False)
class RecordedSample:
    """A recorded LLM sample of a check, or a failed LLM call."""

    sample_id: int
    prob: float | None
    """The spam probability, None if the LLM call failed."""
    reasoning: str | None
    """The reasoning (of the original sample, if reused), None if purged or failed."""
    error: str | None
    """The error of a failed LLM call."""
    origin_check_id: int | None
    """The check the sample was originally taken in, if reused."""


@dataclass(eq=False)
class RecordedAction:
    """A recorded action caused by a check."""

    kind: ActionKind
    result: ActionResult
    message_id: int | None
    user_id: int | None
    detail: str | None


@dataclass(eq=False)
class RecordedCheck:
    """A recorded check of a message, with its message metadata and LLM samples."""

    check_id: int
    chat_id: int
    message_id: int
    sender_id: int
    caller_id: int | None
    sent_at: int
    kind: CheckKind
    status: CheckStatus
    method: Method | None
    spam: bool | None
    prob: float | None
    reasoning: str | None
    """The non-LLM reasoning or the error, None for LLM verdicts or if purged."""
    purged: bool
    checked_at: int
    edited_at: int | None
    sp_hash: bytes | None
    c_hash: bytes | None
    t_hash: bytes | None
    samples: list[RecordedSample] = field(default_factory=list[RecordedSample])
    actions: list[RecordedAction] = field(default_factory=list[RecordedAction])

    @property
    def source(self) -> MessageSource:
        """The source of the checked message version."""
        return MessageSource(
            chat_id=self.chat_id,
            message_id=self.message_id,
            timestamp=self.sent_at,
            sender_id=self.sender_id,
            caller_id=self.caller_id,
            edited_at=self.edited_at,
        )

    @property
    def cached(self) -> bool:
        """Whether the whole verdict was reused from earlier checks."""
        return self.method == "cached"

    @property
    def origin_check_ids(self) -> list[int]:
        """The checks the reused samples were originally taken in, in order."""
        return list(
            dict.fromkeys(s.origin_check_id for s in self.samples if s.origin_check_id is not None)
        )


_CHECK_COLUMNS = """
    c.check_id, c.chat_id, c.message_id, m.sender_id, m.caller_id, m.sent_at, c.kind, c.status,
    c.method, c.spam, c.prob, c.reasoning, c.purged, c.checked_at, c.edited_at,
    c.system_prompt_hash, c.content_hash, c.text_hash
"""


def _select_checks(conditions: str, params: Sequence[object]) -> list[RecordedCheck]:
    """
    Return the matching checks (as c, with their message as m) in order, with their samples.
    """
    cursor.execute(
        f"""
        SELECT {_CHECK_COLUMNS} FROM checks c JOIN messages m USING (chat_id, message_id)
        WHERE {conditions}
        ORDER BY c.check_id
        """,
        params,
    )
    checks = {
        row[0]: RecordedCheck(
            *row[:9],
            spam=None if row[9] is None else bool(row[9]),
            prob=row[10],
            reasoning=row[11],
            purged=bool(row[12]),
            checked_at=row[13],
            edited_at=row[14],
            sp_hash=row[15],
            c_hash=row[16],
            t_hash=row[17],
        )
        for row in cursor.fetchall()
    }
    if checks:
        cursor.execute(
            f"""
            SELECT
                s.check_id, s.sample_id, s.prob, COALESCE(s.reasoning, o.reasoning), s.error,
                o.check_id
            FROM samples s
            LEFT JOIN samples o ON o.sample_id = s.reused_sample_id
            WHERE s.check_id IN ({", ".join("?" * len(checks))})
            ORDER BY s.sample_id
            """,
            list(checks),
        )
        for check_id, *sample in cursor.fetchall():
            checks[check_id].samples.append(RecordedSample(*sample))
        cursor.execute(
            f"""
            SELECT check_id, kind, result, message_id, user_id, detail FROM actions
            WHERE check_id IN ({", ".join("?" * len(checks))})
            ORDER BY action_id
            """,
            list(checks),
        )
        for check_id, *action in cursor.fetchall():
            checks[check_id].actions.append(RecordedAction(*action))
    return list(checks.values())


def checks_by_id(check_ids: Sequence[int]) -> list[RecordedCheck]:
    """Return the checks with the given IDs."""
    if not check_ids:
        return []
    return _select_checks(f"c.check_id IN ({", ".join("?" * len(check_ids))})", check_ids)


def find_checks(
    user_id: int | None, timestamp: int, c_hash: bytes | None, text_only: bool = False
) -> list[RecordedCheck]:
    """
    Return the recorded checks of messages sent at the timestamp, optionally filtered by sender
    and LLM user message (or text) hash.
    """
    conditions = ["m.sent_at = ?"]
    params: list[object] = [timestamp]
    if user_id is not None:
        conditions.append("m.sender_id = ?")
        params.append(user_id)
    if c_hash is not None:
        conditions.append(f"c.{"text_hash" if text_only else "content_hash"} = ?")
        params.append(c_hash)
    return _select_checks(" AND ".join(conditions), params)


def find_mirrored_checks(channel_id: int, channel_message_id: int) -> list[RecordedCheck]:
    """Return the recorded checks of the source message mirrored as the channel message."""
    mirror = find_mirror(channel_id, channel_message_id)
    if mirror is None:
        return []
    if mirror.chat_id is None:
        # Migrated mirror with an unknown source chat, so match the sender in any chat.
        return _select_checks(
            "c.message_id = ? AND m.sender_id = ?", [mirror.message_id, mirror.sender_id]
        )
    return _select_checks("c.chat_id = ? AND c.message_id = ?", [mirror.chat_id, mirror.message_id])


def latest_check(
    *, c_hash: bytes, text_only: bool = False, llm_only: bool = True, a_b_test: bool = False
) -> RecordedCheck | None:
    """
    Return the latest primary or resample check, or the latest A/B test check if a_b_test, of
    either the LLM user message hash or the text hash. Cached verdicts are only returned if there
    are no others, e.g. if the samples are from an A/B test whose config has since been taken into
    use. Unless llm_only, checks with a non-LLM verdict or that failed also match.
    """
    hash_column = "text_hash" if text_only else "content_hash"
    kind = "kind = 'a_b_test'" if a_b_test else "kind != 'a_b_test'"
    method = "AND method IN ('llm', 'cached')" if llm_only else ""
    cursor.execute(
        f"""
        SELECT check_id FROM checks
        WHERE {hash_column} = ? AND status != 'pending' AND {kind} {method}
        ORDER BY method IS 'cached', check_id DESC
        LIMIT 1
        """,
        [c_hash],
    )
    row = cursor.fetchone()
    return checks_by_id(row)[0] if row else None


def missed_spam_candidates(c_hash: bytes, since: int, min_samples: int) -> list[RecordedCheck]:
    """
    Return the checks of messages sent since the timestamp with the LLM user message hash, which
    got a non-spam LLM verdict from fewer than min_samples samples and are their message's latest
    check (so messages edited or checked since are excluded). Failed resamples don't count as
    later checks, so the messages are resampled again.
    """
    return _select_checks(
        """
        c.content_hash = ? AND m.sent_at >= ? AND c.status = 'done' AND NOT c.spam
        AND c.method IN ('llm', 'cached') AND c.kind != 'a_b_test'
        AND NOT EXISTS (
            SELECT 1 FROM checks l
            WHERE l.chat_id = c.chat_id AND l.message_id = c.message_id
            AND l.kind != 'a_b_test' AND l.check_id > c.check_id
            AND NOT (l.kind = 'resample' AND l.status = 'failed')
        )
        AND (
            SELECT COUNT(*) FROM samples s WHERE s.check_id = c.check_id AND s.prob IS NOT NULL
        ) < ?
        """,
        [c_hash, since, min_samples],
    )


# Joins the checks giving a verdict (v) to messages (m). Grouped by message, a message has been
# deemed spam if any of them was spam (MAX(v.spam)), and messages without a verdict are left out.
_VERDICTS = """
    JOIN checks v ON v.chat_id = m.chat_id AND v.message_id = m.message_id
    AND v.status = 'done' AND v.kind != 'a_b_test'
"""


def is_established_user(user_id: int) -> bool:
    """
    Return whether the user has a recorded message or join older than ``min_days`` and at least
    ``min_nonspam_messages`` recorded messages never deemed spam, across all known chats.
    Messages without a finished check are not counted.
    """
    cursor.execute(
        f"""
        SELECT
            (
                SELECT MIN(sent_at) FROM (
                    SELECT sent_at FROM messages WHERE sender_id = ?
                    UNION ALL
                    SELECT m.sent_at FROM joins j JOIN messages m USING (chat_id, message_id)
                    WHERE j.user_id = ?
                )
            ),
            (
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM messages m {_VERDICTS}
                    WHERE m.sender_id = ? AND m.kind = 'message'
                    GROUP BY m.chat_id, m.message_id
                    HAVING NOT MAX(v.spam)
                )
            )
        """,
        [user_id, user_id, user_id],
    )
    first, nonspam = cursor.fetchone()
    cutoff = time.time() - cfg.established_user.min_days * 86400
    return (
        first is not None
        and first <= cutoff
        and nonspam >= cfg.established_user.min_nonspam_messages
    )


def is_new_user(chat_id: int, user_id: int) -> bool:
    """
    Return whether the user's first recorded join to the chat is at most ``max_days`` old, and
    they have sent at most ``max_nonspam_messages`` messages never deemed spam in the chat. Users
    never seen joining are not new. Messages without a finished check are not counted.
    """
    cursor.execute(
        f"""
        SELECT
            (
                SELECT MIN(m.sent_at) FROM joins j JOIN messages m USING (chat_id, message_id)
                WHERE j.user_id = ? AND j.chat_id = ?
            ),
            (
                SELECT COUNT(*) FROM (
                    SELECT 1 FROM messages m {_VERDICTS}
                    WHERE m.sender_id = ? AND m.chat_id = ? AND m.kind = 'message'
                    GROUP BY m.chat_id, m.message_id
                    HAVING NOT MAX(v.spam)
                )
            )
        """,
        [user_id, chat_id, user_id, chat_id],
    )
    joined, nonspam = cursor.fetchone()
    cutoff = time.time() - cfg.new_user.max_days * 86400
    return joined is not None and joined >= cutoff and nonspam <= cfg.new_user.max_nonspam_messages


def recent_spam_count(user_id: int) -> int:
    """Return the number of spam messages the user has sent within ``ban_threshold_days``."""
    cursor.execute(
        f"""
        SELECT COUNT(*) FROM (
            SELECT 1 FROM messages m {_VERDICTS}
            WHERE m.sender_id = ? AND m.sent_at >= ? AND v.spam
            GROUP BY m.chat_id, m.message_id
        )
        """,
        [user_id, int(time.time() - cfg.established_user.ban_threshold_days * 86400)],
    )
    return cursor.fetchone()[0]


def user_message_ids(chat_id: int, user_id: int, *, joins_only: bool = False) -> list[int]:
    """
    Return the IDs of the recorded messages (or only join messages) of the user in the chat that
    the bot has not deleted yet. Join messages count for the joined users.
    """
    cursor.execute(
        f"""
        SELECT message_id FROM (
            SELECT message_id FROM joins WHERE chat_id = ? AND user_id = ?
            {"" if joins_only else """
            UNION
            SELECT message_id FROM messages WHERE chat_id = ? AND sender_id = ? AND kind = 'message'
            """}
        ) u
        WHERE NOT EXISTS (
            SELECT 1 FROM actions a
            WHERE a.chat_id = ? AND a.message_id = u.message_id
            AND a.kind = 'delete' AND a.result = 'done'
        )
        """,
        [chat_id, user_id] + ([] if joins_only else [chat_id, user_id]) + [chat_id],
    )
    return [row[0] for row in cursor.fetchall()]


def mentioning_messages(
    chat_id: int, user_id: int, mention: str, since: int
) -> list[MessageSource]:
    """
    Return the recorded messages of the user in the chat sent since the timestamp whose latest
    version mentions the given lowercase username, including messages whose check is pending.
    """
    cursor.execute(
        """
        SELECT message_id, sent_at, caller_id, mentions FROM messages
        WHERE sender_id = ? AND chat_id = ? AND sent_at >= ? AND kind = 'message'
        AND instr(' ' || mentions || ' ', ?) > 0
        """,
        [user_id, chat_id, since, f" {mention} "],
    )
    return [
        MessageSource(
            chat_id=chat_id,
            message_id=message_id,
            timestamp=sent_at,
            sender_id=user_id,
            caller_id=caller_id,
            mentions=(mentions or "").split(),
        )
        for message_id, sent_at, caller_id, mentions in cursor.fetchall()
    ]


@dataclass(frozen=True)
class Mirror:
    """A copy of a source message in a channel."""

    channel_id: int
    channel_message_id: int
    chat_id: int | None
    """The source chat, None for some migrated mirrors whose source chat is unknown."""
    message_id: int
    sender_id: int


def add_mirror(mirror: Mirror) -> None:
    """Store a channel mirror of a source message."""
    cursor.execute(
        "INSERT INTO mirrors VALUES (?, ?, ?, ?, ?)",
        [
            mirror.channel_id,
            mirror.channel_message_id,
            mirror.chat_id,
            mirror.message_id,
            mirror.sender_id,
        ],
    )
    db.commit()


def find_mirror(channel_id: int, channel_message_id: int) -> Mirror | None:
    """Return the mirror stored for the channel message, if any."""
    cursor.execute(
        "SELECT * FROM mirrors WHERE channel_id = ? AND channel_message_id = ?",
        [channel_id, channel_message_id],
    )
    row = cursor.fetchone()
    return Mirror(*row) if row else None


def mirrors_of(chat_id: int, message_ids: Sequence[int]) -> list[Mirror]:
    """Return the mirrors of the given source messages, in any channel."""
    if not message_ids:
        return []
    cursor.execute(
        f"""
        SELECT * FROM mirrors
        WHERE chat_id = ? AND message_id IN ({", ".join("?" * len(message_ids))})
        """,
        [chat_id, *message_ids],
    )
    return [Mirror(*row) for row in cursor.fetchall()]


def delete_mirror_records(channel_id: int, channel_message_ids: Sequence[int]) -> None:
    """Remove the records of the given channel messages."""
    cursor.execute(
        f"""
        DELETE FROM mirrors
        WHERE channel_id = ? AND channel_message_id IN ({", ".join("?" * len(channel_message_ids))})
        """,
        [channel_id, *channel_message_ids],
    )
    db.commit()


def purge_old_reasonings() -> None:
    """
    Delete LLM reasonings and errors of checks older than the retention period, as they often
    contain the content.
    """
    cutoff = int(time.time()) - cfg.llm.reasoning_retention_days * 86400
    cursor.execute(
        """
        UPDATE samples SET reasoning = NULL
        WHERE reasoning IS NOT NULL AND check_id IN (
            SELECT check_id FROM checks WHERE NOT purged AND checked_at < ?
        )
        """,
        [cutoff],
    )
    cursor.execute(
        """
        UPDATE checks
        SET purged = TRUE, reasoning = CASE WHEN status = 'failed' THEN NULL ELSE reasoning END
        WHERE NOT purged AND checked_at < ?
        """,
        [cutoff],
    )
    db.commit()
