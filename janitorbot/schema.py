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

"""Database schema creation and migration from older versions and unversioned legacy schemas."""

import sqlite3
from typing import TypedDict

from janitorbot.log import logger

SCHEMA_VERSION = 3

INTERRUPTED_REASONING = "Interrupted by restart"

SCHEMA = """
CREATE TABLE messages (
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('message', 'join')),
    sender_id INTEGER NOT NULL,
    caller_id INTEGER,
    sent_at INTEGER NOT NULL,
    mentions TEXT,
    PRIMARY KEY (chat_id, message_id)
);
CREATE INDEX messages_sender ON messages (sender_id, chat_id, message_id);
CREATE INDEX messages_sent_at ON messages (sent_at);

CREATE TABLE joins (
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    user_id INTEGER NOT NULL,
    PRIMARY KEY (chat_id, message_id, user_id),
    FOREIGN KEY (chat_id, message_id) REFERENCES messages
);
CREATE INDEX joins_user ON joins (user_id, chat_id, message_id);

CREATE TABLE checks (
    check_id INTEGER PRIMARY KEY,
    chat_id INTEGER NOT NULL,
    message_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('primary', 'resample', 'a_b_test')),
    status TEXT NOT NULL CHECK (status IN ('pending', 'done', 'failed')),
    method TEXT CHECK ((status = 'done') = (method IS NOT NULL)),
    spam BOOLEAN CHECK ((status = 'done') = (spam IS NOT NULL)),
    prob REAL,
    reasoning TEXT,
    purged BOOLEAN NOT NULL DEFAULT FALSE,
    checked_at INTEGER NOT NULL,
    edited_at INTEGER,
    system_prompt_hash BLOB,
    content_hash BLOB,
    text_hash BLOB,
    FOREIGN KEY (chat_id, message_id) REFERENCES messages
);
CREATE INDEX checks_message ON checks (chat_id, message_id);
CREATE INDEX checks_content ON checks (content_hash, system_prompt_hash)
    WHERE content_hash IS NOT NULL;
CREATE INDEX checks_text ON checks (text_hash) WHERE text_hash IS NOT NULL;
CREATE INDEX checks_purgeable ON checks (checked_at) WHERE NOT purged;

CREATE TABLE llm_configs (
    system_prompt_hash BLOB PRIMARY KEY,
    model TEXT NOT NULL,
    temperature REAL,
    reasoning_effort TEXT,
    system_prompt TEXT NOT NULL,
    reasoning_source TEXT NOT NULL DEFAULT 'trace',
    output_modality TEXT NOT NULL DEFAULT 'text'
);

CREATE TABLE samples (
    sample_id INTEGER PRIMARY KEY,
    check_id INTEGER NOT NULL REFERENCES checks,
    prob REAL,
    reasoning TEXT,
    error TEXT,
    reused_sample_id INTEGER REFERENCES samples,
    latency_ms INTEGER,
    generation_id TEXT,
    model TEXT,
    provider TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    reasoning_tokens INTEGER,
    finish_reason TEXT,
    cost REAL,
    CHECK ((prob IS NULL) = (error IS NOT NULL)),
    CHECK (reused_sample_id IS NULL OR (prob IS NOT NULL AND reasoning IS NULL))
);
CREATE INDEX samples_check ON samples (check_id);
CREATE INDEX samples_generation ON samples (generation_id) WHERE generation_id IS NOT NULL;

CREATE TABLE actions (
    action_id INTEGER PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('report', 'delete', 'ban')),
    result TEXT NOT NULL CHECK (result IN ('done', 'skipped', 'failed')),
    chat_id INTEGER NOT NULL,
    message_id INTEGER,
    user_id INTEGER,
    check_id INTEGER REFERENCES checks,
    detail TEXT,
    report_chat_id INTEGER,
    report_message_id INTEGER,
    timestamp INTEGER NOT NULL
);
CREATE INDEX actions_message ON actions (chat_id, message_id) WHERE message_id IS NOT NULL;
CREATE INDEX actions_check ON actions (check_id) WHERE check_id IS NOT NULL;

CREATE TABLE mirrors (
    channel_id INTEGER NOT NULL,
    channel_message_id INTEGER NOT NULL,
    chat_id INTEGER,
    message_id INTEGER NOT NULL,
    sender_id INTEGER NOT NULL,
    PRIMARY KEY (channel_id, channel_message_id)
);
CREATE INDEX mirrors_source ON mirrors (chat_id, message_id);

CREATE TABLE chats (
    id INTEGER PRIMARY KEY,
    purpose TEXT,
    mode TEXT,
    delete_join_leave BOOLEAN
);

CREATE TABLE admins (
    id INTEGER PRIMARY KEY
);
"""

# Legacy data is first normalized into these temp tables (or views) by layout:
# - legacy_entries: a join of one user, or a primary check of a message (check_id), in rid order
# - legacy_checks: a row per LLM sample of a check, or a single row with NULL prob for non-LLM
#   verdicts and errors. A/B test checks have NULL spam and no entry.
_EMPTY_LEGACY = """
CREATE TEMP TABLE legacy_entries (
    rid, chat_id, message_id, user_id, timestamp, system, spam, mentions, caller_id, check_id
);
CREATE TEMP TABLE legacy_checks (
    check_id, sample, chat_id, message_id, timestamp, spam, prob, reasoning,
    system_prompt_hash, content_hash, text_hash
);
"""

# 4c2cea6..2d36222: spam_messages has a row per LLM sample, with a sample number of 0 or NULL
# starting each check of a non-system row.
_PER_SAMPLE_LEGACY = """
CREATE TEMP TABLE legacy_rows AS
SELECT
    rowid AS rid, *,
    SUM(NOT system AND NOT COALESCE(llm_sample, 0)) OVER (ORDER BY rowid) AS check_id
FROM spam_messages;

CREATE TEMP TABLE legacy_entries AS
SELECT
    rid, chat_id, message_id, user_id, timestamp, system, spam, mentions, NULL AS caller_id,
    CASE WHEN NOT system THEN check_id END AS check_id
FROM legacy_rows
WHERE system OR NOT COALESCE(llm_sample, 0);

CREATE TEMP TABLE legacy_checks AS
SELECT
    check_id, COALESCE(llm_sample, 0) AS sample, chat_id, message_id, timestamp, spam,
    llm_prob AS prob, llm_reasoning AS reasoning, system_prompt_hash, content_hash,
    {text_hash} AS text_hash
FROM legacy_rows
WHERE NOT system;

CREATE INDEX temp.legacy_checks_id ON legacy_checks (check_id, sample);
CREATE INDEX temp.legacy_checks_hashes ON legacy_checks (content_hash, system_prompt_hash);
DROP TABLE legacy_rows;
"""

# 2d36222..d98edb4: spam_messages has a row per primary check, and spam_checks per sample.
_CHECK_BASED_LEGACY = """
CREATE TEMP VIEW legacy_entries AS
SELECT
    rowid AS rid, chat_id, message_id, user_id, timestamp, system, spam, mentions,
    {caller_id} AS caller_id, check_id
FROM spam_messages;

CREATE TEMP VIEW legacy_checks AS
SELECT
    check_id, sample, chat_id, message_id, timestamp, spam, prob, reasoning,
    system_prompt_hash, content_hash, text_hash
FROM spam_checks;
"""

# Convert the normalized legacy data. Check IDs are kept. Reused samples were only recorded with
# their probability, so they are dropped rather than guessing their originals.
_CONVERT_LEGACY = """
INSERT INTO messages (chat_id, message_id, kind, sender_id, caller_id, sent_at, mentions)
SELECT
    chat_id, message_id,
    CASE WHEN MIN(system) THEN 'join' ELSE 'message' END,
    -- The sender of join messages was not recorded, so use a joined user.
    COALESCE(MAX(CASE WHEN NOT system THEN user_id END), MIN(user_id)),
    MAX(caller_id),
    MIN(timestamp),
    MAX(latest_mentions)
FROM (
    SELECT
        *,
        FIRST_VALUE(mentions) OVER (
            PARTITION BY chat_id, message_id ORDER BY system, rid DESC
        ) AS latest_mentions
    FROM legacy_entries
)
GROUP BY chat_id, message_id;

INSERT OR IGNORE INTO joins (chat_id, message_id, user_id)
SELECT chat_id, message_id, user_id FROM legacy_entries WHERE system;

CREATE TEMP TABLE legacy_checks_grouped AS
WITH ranked AS (
    SELECT
        *,
        FIRST_VALUE(reasoning) OVER (
            PARTITION BY check_id ORDER BY sample
        ) AS first_reasoning,
        ROW_NUMBER() OVER (
            PARTITION BY check_id ORDER BY prob IS NULL, prob
        ) AS prob_rank,
        COUNT(prob) OVER (PARTITION BY check_id) AS n_llm
    FROM legacy_checks
),
grouped AS (
    SELECT
        check_id, chat_id, message_id, timestamp,
        MAX(spam) AS spam,
        MAX(system_prompt_hash) AS sp_hash,
        MAX(content_hash) AS c_hash,
        MAX(text_hash) AS t_hash,
        MAX(n_llm) AS n_llm,
        -- Samples reused from earlier checks were recorded with the reasoning 'cached'.
        COUNT(CASE WHEN prob IS NOT NULL AND reasoning IS NOT 'cached' THEN 1 END) AS n_fresh,
        MAX(prob IS NOT NULL AND (reasoning IS NULL OR reasoning = 'purged')) AS llm_purged,
        MAX(CASE WHEN prob_rank = (n_llm - 1) / 2 + 1 THEN prob END) AS median,
        MAX(first_reasoning) AS first_reasoning,
        FALSE AS placeholder
    FROM ranked
    GROUP BY check_id
),
with_placeholders AS (
    SELECT * FROM grouped
    UNION ALL
    -- Placeholders of checks interrupted by a restart have no spam_checks rows.
    SELECT
        check_id, chat_id, message_id, timestamp, NULL, NULL, NULL, NULL, 0, 0, FALSE, NULL,
        NULL, TRUE
    FROM legacy_entries e
    WHERE NOT system AND check_id IS NOT NULL
    AND NOT EXISTS (SELECT 1 FROM legacy_checks c WHERE c.check_id = e.check_id)
)
SELECT
    g.*,
    e.rid IS NOT NULL AS has_entry,
    e.spam AS entry_spam,
    CASE
        WHEN g.placeholder THEN NULL
        WHEN g.n_llm > 0 THEN CASE
            WHEN g.n_fresh = 0 THEN 'cached'
            -- The earliest version recorded cached verdicts as a single sample without
            -- reasoning, like purged ones. The first check of an LLM input can't be cached.
            WHEN g.n_llm = 1 AND g.first_reasoning IS NULL AND EXISTS (
                SELECT 1 FROM legacy_checks o
                WHERE o.content_hash = g.c_hash AND o.system_prompt_hash = g.sp_hash
                AND o.check_id < g.check_id AND o.prob IS NOT NULL
            ) THEN 'cached'
            ELSE 'llm'
        END
        -- Early versions recorded no reasoning for any non-LLM verdict or error.
        WHEN g.first_reasoning IS NULL OR g.first_reasoning IN ('cached', 'purged') THEN 'unknown'
        WHEN g.first_reasoning = 'Forwarded story' THEN 'forwarded_story'
        WHEN g.first_reasoning = 'Forwarded message from channel with inline keyboard'
            THEN 'channel_keyboard'
        WHEN g.first_reasoning
            = 'Forwarded message from channel with Cyrillic and suspicious links'
            THEN 'channel_cyrillic'
        WHEN g.first_reasoning = 'Short message, skipped LLM check' THEN 'short'
        WHEN substr(g.first_reasoning, 1, 20) = 'Matched spam regex: ' THEN 'regex'
        WHEN substr(g.first_reasoning, 1, 17) = 'Called guest bot ' THEN 'guest_call'
        -- Other reasonings are LLM errors, recorded as non-spam verdicts.
    END AS method
FROM with_placeholders g
LEFT JOIN legacy_entries e ON e.check_id = g.check_id AND NOT e.system;

CREATE TEMP TABLE legacy_checks_kind AS
SELECT
    g.*,
    -- Later primary checks of the same LLM input are resamples, others are edits.
    s.check_rank > 1 AND NOT (
        g.method IN ('llm', 'cached') AND g.c_hash IS NOT NULL AND g.c_hash IS s.prev_c_hash
    ) AS is_edit,
    s.check_rank > 1 AND g.method IN ('llm', 'cached') AND g.c_hash IS NOT NULL
        AND g.c_hash IS s.prev_c_hash AS is_resample
FROM legacy_checks_grouped g
LEFT JOIN (
    SELECT
        check_id,
        ROW_NUMBER() OVER w AS check_rank,
        LAG(c_hash) OVER w AS prev_c_hash
    FROM legacy_checks_grouped
    WHERE has_entry AND method IS NOT 'guest_call'
    WINDOW w AS (PARTITION BY chat_id, message_id ORDER BY check_id)
) s USING (check_id);

INSERT INTO checks (
    check_id, chat_id, message_id, kind, status, method, spam, prob, reasoning, purged,
    checked_at, edited_at, system_prompt_hash, content_hash, text_hash
)
SELECT
    check_id, chat_id, message_id,
    CASE WHEN NOT has_entry THEN 'a_b_test' WHEN is_resample THEN 'resample' ELSE 'primary' END,
    CASE WHEN method IS NULL THEN 'failed' ELSE 'done' END,
    method,
    CASE
        WHEN method IS NULL THEN NULL
        WHEN has_entry THEN entry_spam
        WHEN spam IS NOT NULL THEN spam
        -- A/B test checks had no verdict recorded, so apply the current B threshold.
        ELSE COALESCE(median >= :a_b_threshold, FALSE)
    END,
    median,
    CASE
        WHEN placeholder THEN :interrupted
        WHEN n_llm > 0 OR method = 'unknown' THEN NULL
        ELSE first_reasoning
    END,
    CASE
        WHEN method = 'llm' THEN llm_purged
        WHEN method = 'unknown' THEN first_reasoning IS 'purged'
        ELSE FALSE
    END,
    -- The check and edit times were not recorded, so use the send time.
    timestamp,
    CASE WHEN is_edit THEN timestamp END,
    sp_hash, c_hash, t_hash
FROM legacy_checks_kind k
WHERE EXISTS (
    SELECT 1 FROM messages m WHERE m.chat_id = k.chat_id AND m.message_id = k.message_id
)
ORDER BY check_id;

INSERT INTO samples (check_id, prob, reasoning)
SELECT l.check_id, l.prob, CASE WHEN l.reasoning IS NOT 'purged' THEN l.reasoning END
FROM legacy_checks l
JOIN checks c USING (check_id)
WHERE c.method = 'llm' AND l.prob IS NOT NULL AND l.reasoning IS NOT 'cached'
ORDER BY l.check_id, l.sample;
"""

# The legacy messages table (channel message id -> source message id + author) recorded neither
# the channel nor the source chat. The channel is assumed to be the configured one. The source
# chat is found from the recorded messages of the author, or assumed if there is only one source
# chat. Mirrors predating message recording with multiple source chats get no chat.
_CONVERT_MIRRORS = """
INSERT INTO mirrors (channel_id, channel_message_id, chat_id, message_id, sender_id)
SELECT
    :channel, m.id,
    CASE WHEN s.chats = 1 THEN s.chat_id WHEN s.chats IS NULL THEN :single_source END,
    m.orig_id, m.author
FROM legacy_mirrors m
LEFT JOIN (
    SELECT message_id, user_id, COUNT(DISTINCT chat_id) AS chats, MIN(chat_id) AS chat_id
    FROM legacy_entries
    WHERE NOT system
    GROUP BY message_id, user_id
) s ON s.message_id = m.orig_id AND s.user_id = m.author
WHERE :channel != 0;
"""


def _columns(cursor: sqlite3.Cursor, table: str) -> set[str]:
    """Return the column names of the table, or an empty set if it doesn't exist."""
    cursor.execute(f"PRAGMA table_info({table})")
    return {row[1] for row in cursor.fetchall()}


class _ScriptParams(TypedDict, total=False):
    """The named parameters used by the migration scripts."""

    a_b_threshold: float
    interrupted: str
    channel: int
    single_source: int | None


def _execute_script(
    cursor: sqlite3.Cursor, script: str, params: _ScriptParams | None = None
) -> None:
    """
    Execute the statements of the script in the current transaction (unlike executescript),
    binding the named parameters each statement uses.
    """
    for statement in script.split(";"):
        if not statement.strip():
            continue
        used = {name: value for name, value in (params or {}).items() if f":{name}" in statement}
        cursor.execute(statement, used)


def _count(cursor: sqlite3.Cursor, query: str) -> int:
    """Return the result of a COUNT query."""
    cursor.execute(query)
    return cursor.fetchone()[0]


def _migrate_legacy(
    cursor: sqlite3.Cursor, channel: int, source_chats: list[int], a_b_threshold: float
) -> None:
    """Migrate any unversioned legacy schema to the current schema."""
    messages_columns = _columns(cursor, "messages")
    spam_columns = _columns(cursor, "spam_messages")
    chats_columns = _columns(cursor, "chats")
    admins_exist = bool(_columns(cursor, "admins"))

    # Move the legacy tables out of the way of the new ones.
    if messages_columns:
        cursor.execute("ALTER TABLE messages RENAME TO legacy_mirrors")
    if chats_columns:
        cursor.execute("ALTER TABLE chats RENAME TO legacy_chats")
    if admins_exist:
        cursor.execute("ALTER TABLE admins RENAME TO legacy_admins")
    _execute_script(cursor, SCHEMA)

    # Normalize the legacy layout, if any.
    if "llm_sample" in spam_columns:
        text_hash = "text_hash" if "text_hash" in spam_columns else "NULL"
        _execute_script(cursor, _PER_SAMPLE_LEGACY.format(text_hash=text_hash))
    elif spam_columns:
        caller_id = "caller_id" if "caller_id" in spam_columns else "NULL"
        _execute_script(cursor, _CHECK_BASED_LEGACY.format(caller_id=caller_id))
    else:
        _execute_script(cursor, _EMPTY_LEGACY)

    _execute_script(
        cursor,
        _CONVERT_LEGACY,
        {"a_b_threshold": a_b_threshold, "interrupted": INTERRUPTED_REASONING},
    )
    orphans = _count(
        cursor,
        """
        SELECT COUNT(*) FROM legacy_checks_kind k
        WHERE NOT EXISTS (
            SELECT 1 FROM messages m WHERE m.chat_id = k.chat_id AND m.message_id = k.message_id
        )
        """,
    )
    if orphans:
        logger.warning("Dropped %d legacy check(s) of unrecorded messages", orphans)

    if messages_columns:
        _execute_script(
            cursor,
            _CONVERT_MIRRORS,
            {
                "channel": channel,
                "single_source": source_chats[0] if len(source_chats) == 1 else None,
            },
        )
        if not channel:
            if dropped := _count(cursor, "SELECT COUNT(*) FROM legacy_mirrors"):
                logger.warning("Dropped %d channel mirror(s), as no channel is configured", dropped)
        elif unknown := _count(cursor, "SELECT COUNT(*) FROM mirrors WHERE chat_id IS NULL"):
            logger.warning("Migrated %d channel mirror(s) without a known source chat", unknown)

    if chats_columns:
        copied = ", ".join(
            column
            for column in ("id", "purpose", "mode", "delete_join_leave")
            if column in chats_columns
        )
        cursor.execute(f"INSERT INTO chats ({copied}) SELECT {copied} FROM legacy_chats")
    if admins_exist:
        cursor.execute("INSERT INTO admins (id) SELECT id FROM legacy_admins")

    cursor.execute("SELECT type, name FROM temp.sqlite_master WHERE type IN ('table', 'view')")
    for kind, name in cursor.fetchall():
        cursor.execute(f"DROP {kind.upper()} temp.{name}")
    for table in (
        "legacy_mirrors",
        "legacy_chats",
        "legacy_admins",
        "spam_messages",
        "spam_checks",
        "a_b_test_samples",
    ):
        cursor.execute(f"DROP TABLE IF EXISTS {table}")


def _migrate_v1(cursor: sqlite3.Cursor) -> None:
    """Migrate version 1 to 2: record the reasoning source, which was always the trace."""
    cursor.execute(
        "ALTER TABLE llm_configs ADD COLUMN reasoning_source TEXT NOT NULL DEFAULT 'trace'"
    )


def _migrate_v2(cursor: sqlite3.Cursor) -> None:
    """Migrate version 2 to 3: record the output modality, which was always text."""
    cursor.execute(
        "ALTER TABLE llm_configs ADD COLUMN output_modality TEXT NOT NULL DEFAULT 'text'"
    )


def migrate(
    db: sqlite3.Connection, channel: int, source_chats: list[int], a_b_threshold: float
) -> None:
    """
    Create the schema in a new database, or migrate an older one, atomically. Unversioned
    databases have a legacy schema (or none), which is converted to the current schema.

    Legacy data assumed the config doesn't change, so the current config fills in what it didn't
    record: the channel and source chats resolve legacy channel mirrors, and the A/B threshold
    gives legacy A/B test checks a verdict.
    """
    cursor = db.cursor()
    cursor.execute("PRAGMA user_version")
    (version,) = cursor.fetchone()
    if version == SCHEMA_VERSION:
        return
    if version > SCHEMA_VERSION:
        raise RuntimeError(f"Database schema version {version} is newer than supported")

    # The sqlite3 module doesn't open transactions for DDL, so open one explicitly.
    cursor.execute("BEGIN")
    try:
        logger.info("Migrating database from schema version %d to %d", version, SCHEMA_VERSION)
        if version == 0:
            # Creates the current schema directly.
            _migrate_legacy(cursor, channel, source_chats, a_b_threshold)
        else:
            if version < 2:
                _migrate_v1(cursor)
            if version < 3:
                _migrate_v2(cursor)
        cursor.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        cursor.execute("PRAGMA foreign_key_check")
        if violations := cursor.fetchall():
            raise RuntimeError(f"Foreign key violations after migration: {violations[:10]}")
        db.commit()
    except BaseException:
        db.rollback()
        raise
