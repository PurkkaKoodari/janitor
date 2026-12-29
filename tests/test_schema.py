"""Tests for schema creation and migration of every legacy database layout."""

import sqlite3
from collections.abc import Sequence

import pytest

from janitorbot import schema
from janitorbot.schema import INTERRUPTED_REASONING, SCHEMA_VERSION, migrate

SOURCE_1, SOURCE_2, CHANNEL = -100, -200, -999
SP_HASH = b"sp".ljust(8, b"\0")
SP_HASH_B = b"spB".ljust(8, b"\0")


def content(name: str) -> bytes:
    """Return a fake 128-bit content hash."""
    return name.encode().ljust(16, b"\0")


NEW_TABLES = {
    "messages",
    "joins",
    "checks",
    "llm_configs",
    "samples",
    "actions",
    "mirrors",
    "chats",
    "admins",
}


def tables(db: sqlite3.Connection) -> set[str]:
    """Return the names of the tables in the main and temp schemas."""
    return {
        row[0]
        for schema_name in ("main", "temp")
        for row in db.execute(f"SELECT name FROM {schema_name}.sqlite_master WHERE type = 'table'")
    }


def rows(db: sqlite3.Connection, query: str, params: Sequence[object] = ()) -> list[tuple]:
    """Return all rows of the query."""
    return db.execute(query, params).fetchall()


def checks(db: sqlite3.Connection) -> dict[int, dict[str, object]]:
    """Return the migrated checks by ID, as dicts of their columns."""
    cursor = db.execute("SELECT * FROM checks ORDER BY check_id")
    columns = [description[0] for description in cursor.description]
    return {row[0]: dict(zip(columns, row)) for row in cursor.fetchall()}


def matches(check: dict[str, object], expected: dict[str, object]) -> bool:
    """Return whether the check has the expected column values."""
    return {key: check[key] for key in expected} == expected


def samples(db: sqlite3.Connection, check_id: int) -> list[tuple]:
    """Return the (prob, reasoning, reused_sample_id) samples of the check in order."""
    return rows(
        db,
        "SELECT prob, reasoning, reused_sample_id FROM samples WHERE check_id = ? "
        "ORDER BY sample_id",
        [check_id],
    )


def create_legacy_base(db: sqlite3.Connection, chats_layout: str = "current") -> None:
    """
    Create the tables shared by all legacy layouts: the channel mirrors (named messages), chats
    and admins, with two mirrors: one of message 10 by user 7, and one of an unrecorded message.
    """
    db.execute("CREATE TABLE messages (id BIGINT PRIMARY KEY, orig_id BIGINT, author BIGINT)")
    chats_columns = {
        "oldest": "id BIGINT PRIMARY KEY, purpose TEXT",
        "mode": "id BIGINT PRIMARY KEY, purpose TEXT, mode TEXT NOT NULL DEFAULT 'ban'",
        "current": "id BIGINT PRIMARY KEY, purpose TEXT, mode TEXT, delete_join_leave BOOLEAN",
    }[chats_layout]
    db.execute(f"CREATE TABLE chats ({chats_columns})")
    db.execute("CREATE TABLE admins (id BIGINT PRIMARY KEY)")
    db.execute("INSERT INTO chats (id, purpose) VALUES (-300, 'trading')")
    db.execute("INSERT INTO admins VALUES (42)")
    db.executemany("INSERT INTO messages VALUES (?, ?, ?)", [(1, 10, 7), (2, 5, 8)])


def create_per_sample(db: sqlite3.Connection, text_hash: bool = True) -> None:
    """Create the per-sample spam_messages layout (4c2cea6..2d36222) with representative rows."""
    create_legacy_base(db)
    db.execute(f"""
        CREATE TABLE spam_messages (
            chat_id BIGINT NOT NULL, message_id BIGINT NOT NULL, user_id BIGINT NOT NULL,
            timestamp BIGINT NOT NULL, system BOOLEAN NOT NULL, spam BOOLEAN NOT NULL,
            mentions TEXT, system_prompt_hash BLOB, content_hash BLOB, llm_sample INTEGER,
            llm_prob REAL, llm_reasoning TEXT{", text_hash BLOB" if text_hash else ""}
        )
        """)
    x, y, z = content("x"), content("y"), content("z")
    entries: list[tuple[object, ...]] = [
        # 1: join of two users.
        (SOURCE_1, 1, 7, 1000, 1, 0, None, None, None, None, None, None),
        (SOURCE_1, 1, 9, 1000, 1, 0, None, None, None, None, None, None),
        # Check 1: three LLM samples, reasonings purged by the earliest version (NULL).
        (SOURCE_1, 10, 7, 1100, 0, 1, "@a", SP_HASH, x, 0, 0.9, None),
        (SOURCE_1, 10, 7, 1100, 0, 1, "@a", SP_HASH, x, 1, 0.8, None),
        (SOURCE_1, 10, 7, 1100, 0, 1, "@a", SP_HASH, x, 2, 0.95, None),
        # Check 2: earliest-version cached verdict (single sample, NULL reasoning).
        (SOURCE_2, 11, 8, 1200, 0, 1, None, SP_HASH, x, 0, 0.9, None),
        # Check 3: later cached verdict marker.
        (SOURCE_2, 12, 8, 1300, 0, 1, None, SP_HASH, x, 0, 0.9, "cached"),
        # Checks 4-8: short message, regex, LLM error, no reasoning, purged non-LLM reasoning.
        (SOURCE_1, 13, 7, 1400, 0, 0, None, None, None, None, None,
         "Short message, skipped LLM check"),
        (SOURCE_1, 14, 7, 1500, 0, 1, None, None, None, None, None, "Matched spam regex: foo"),
        (SOURCE_1, 15, 7, 1600, 0, 0, None, None, content("e"), None, None,
         "LLM check failed\nTimeoutError"),
        (SOURCE_1, 16, 7, 1700, 0, 0, None, None, None, None, None, None),
        (SOURCE_1, 17, 7, 1800, 0, 0, None, None, None, None, None, "purged"),
        # Check 9: edit of message 10 with different content.
        (SOURCE_1, 10, 7, 1100, 0, 0, "@b", SP_HASH, y, 0, 0.1, "purged"),
        # Check 10: fresh sample with reasoning.
        (SOURCE_1, 18, 7, 1900, 0, 0, None, SP_HASH, z, 0, 0.2, "looks fine"),
    ]  # fmt: skip
    text_hashes = [entry[8] for entry in entries]
    columns = 13 if text_hash else 12
    db.executemany(
        f"INSERT INTO spam_messages VALUES ({", ".join("?" * columns)})",
        [(*entry, t) if text_hash else entry for entry, t in zip(entries, text_hashes)],
    )
    db.commit()


def create_check_based(db: sqlite3.Connection, caller_id: bool = True) -> None:
    """Create the spam_messages + spam_checks layout (2d36222..d98edb4) with representative rows."""
    create_legacy_base(db)
    db.execute(f"""
        CREATE TABLE spam_messages (
            chat_id BIGINT NOT NULL, message_id BIGINT NOT NULL, user_id BIGINT NOT NULL,
            timestamp BIGINT NOT NULL, system BOOLEAN NOT NULL, spam BOOLEAN NOT NULL,
            mentions TEXT, check_id INTEGER{", caller_id BIGINT" if caller_id else ""}
        )
        """)
    db.execute("""
        CREATE TABLE spam_checks (
            check_id INTEGER NOT NULL, sample INTEGER NOT NULL, chat_id BIGINT NOT NULL,
            message_id BIGINT NOT NULL, timestamp BIGINT NOT NULL, spam BOOLEAN, prob REAL,
            reasoning TEXT, system_prompt_hash BLOB, content_hash BLOB, text_hash BLOB,
            PRIMARY KEY (check_id, sample)
        )
        """)
    db.execute("CREATE TABLE a_b_test_samples (x)")
    entries = [
        (SOURCE_1, 1, 9, 900, 1, 0, None, None, None),  # Join.
        (SOURCE_1, 10, 7, 1000, 0, 0, "@bot", 1, 5),  # Single non-spam sample.
        (SOURCE_1, 11, 7, 1100, 0, 0, None, 3, None),  # Cached from check 1.
        (SOURCE_1, 10, 7, 1000, 0, 0, "@bot", 4, 5),  # Resample: reused 1 + 2 fresh.
        (SOURCE_1, 12, 7, 1200, 0, 0, None, 5, None),  # Placeholder, never filled.
        (SOURCE_2, 20, 8, 1300, 0, 1, None, 6, None),  # Guest bot call.
    ]
    x, t = content("x"), content("t")
    samples_ = [
        (1, 0, SOURCE_1, 10, 1000, 0, 0.3, "fine", SP_HASH, x, t),
        (2, 0, SOURCE_1, 10, 1000, None, 0.7, "B side", SP_HASH_B, x, t),  # A/B test.
        (3, 0, SOURCE_1, 11, 1100, 0, 0.3, "cached", SP_HASH, x, t),
        (4, 0, SOURCE_1, 10, 1000, 0, 0.3, "cached", SP_HASH, x, t),
        (4, 1, SOURCE_1, 10, 1000, 0, 0.2, "r2", SP_HASH, x, t),
        (4, 2, SOURCE_1, 10, 1000, 0, 0.4, "r3", SP_HASH, x, t),
        (6, 0, SOURCE_2, 20, 1300, 1, None, "Called guest bot @x that sent spam", None, None, None),
    ]
    db.executemany(
        f"INSERT INTO spam_messages VALUES ({", ".join("?" * (9 if caller_id else 8))})",
        [entry if caller_id else entry[:8] for entry in entries],
    )
    db.executemany(f"INSERT INTO spam_checks VALUES ({", ".join("?" * 11)})", samples_)
    db.commit()


def test_fresh_database() -> None:
    db = sqlite3.connect(":memory:")
    migrate(db, CHANNEL, [SOURCE_1], 0.5)
    assert tables(db) == NEW_TABLES
    assert rows(db, "PRAGMA user_version") == [(SCHEMA_VERSION,)]


def test_migrate_is_idempotent() -> None:
    db = sqlite3.connect(":memory:")
    create_check_based(db)
    migrate(db, CHANNEL, [SOURCE_1], 0.5)
    before = {table: rows(db, f"SELECT * FROM {table}") for table in NEW_TABLES}
    migrate(db, CHANNEL, [SOURCE_1], 0.5)
    assert {table: rows(db, f"SELECT * FROM {table}") for table in NEW_TABLES} == before


@pytest.mark.parametrize(
    ("version", "added_columns", "reasoning_source"),
    [(1, ["reasoning_source", "output_modality"], "trace"), (2, ["output_modality"], "output")],
)
def test_migrate_from_older_version(
    version: int, added_columns: list[str], reasoning_source: str
) -> None:
    fresh = sqlite3.connect(":memory:")
    migrate(fresh, CHANNEL, [SOURCE_1], 0.5)
    db = sqlite3.connect(":memory:")
    migrate(db, CHANNEL, [SOURCE_1], 0.5)
    for column in added_columns:
        db.execute(f"ALTER TABLE llm_configs DROP COLUMN {column}")
    values = [SP_HASH, "model", 0.5, "medium", "prompt"]
    if version >= 2:
        values.append(reasoning_source)
    db.execute(f"INSERT INTO llm_configs VALUES ({', '.join('?' * len(values))})", values)
    db.execute(f"PRAGMA user_version = {version}")
    db.commit()
    migrate(db, CHANNEL, [SOURCE_1], 0.5)
    assert rows(db, "PRAGMA user_version") == [(SCHEMA_VERSION,)]
    assert rows(db, "SELECT * FROM llm_configs") == [
        (SP_HASH, "model", 0.5, "medium", "prompt", reasoning_source, "text")
    ]
    columns = "PRAGMA table_info(llm_configs)"
    assert rows(db, columns) == rows(fresh, columns)


def test_newer_version_is_rejected() -> None:
    db = sqlite3.connect(":memory:")
    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    with pytest.raises(RuntimeError, match="newer"):
        migrate(db, CHANNEL, [SOURCE_1], 0.5)


def test_failed_migration_rolls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    db = sqlite3.connect(":memory:")
    create_check_based(db)

    def fail(*args: object) -> int:
        raise RuntimeError("boom")

    monkeypatch.setattr(schema, "_count", fail)
    with pytest.raises(RuntimeError, match="boom"):
        migrate(db, CHANNEL, [SOURCE_1], 0.5)
    assert tables(db) == {"messages", "chats", "admins", "spam_messages", "spam_checks",
                          "a_b_test_samples"}  # fmt: skip
    assert rows(db, "PRAGMA user_version") == [(0,)]
    assert rows(db, "SELECT COUNT(*) FROM spam_checks") == [(7,)]


@pytest.mark.parametrize("chats_layout", ["oldest", "mode", "current"])
def test_pre_verdict_chats_and_admins(chats_layout: str) -> None:
    db = sqlite3.connect(":memory:")
    create_legacy_base(db, chats_layout)
    db.commit()
    migrate(db, CHANNEL, [SOURCE_1, SOURCE_2], 0.5)
    assert tables(db) == NEW_TABLES
    mode = "ban" if chats_layout == "mode" else None
    assert rows(db, "SELECT * FROM chats") == [(-300, "trading", mode, None)]
    assert rows(db, "SELECT * FROM admins") == [(42,)]


@pytest.mark.parametrize(
    ("channel", "sources", "expected"),
    [
        # Without recorded messages, the source chat is only known if there is one.
        (CHANNEL, [SOURCE_1, SOURCE_2], [(CHANNEL, 1, None, 10, 7), (CHANNEL, 2, None, 5, 8)]),
        (CHANNEL, [SOURCE_1], [(CHANNEL, 1, SOURCE_1, 10, 7), (CHANNEL, 2, SOURCE_1, 5, 8)]),
        # Without a channel, the mirrors can't be located.
        (0, [SOURCE_1], []),
    ],
)
def test_pre_verdict_mirrors(
    channel: int, sources: list[int], expected: list[tuple[object, ...]]
) -> None:
    db = sqlite3.connect(":memory:")
    create_legacy_base(db)
    db.commit()
    migrate(db, channel, sources, 0.5)
    assert rows(db, "SELECT * FROM mirrors ORDER BY channel_message_id") == expected


def test_mirror_source_from_recorded_message() -> None:
    db = sqlite3.connect(":memory:")
    create_per_sample(db)
    migrate(db, CHANNEL, [SOURCE_1, SOURCE_2], 0.5)
    assert rows(db, "SELECT * FROM mirrors ORDER BY channel_message_id") == [
        (CHANNEL, 1, SOURCE_1, 10, 7),
        (CHANNEL, 2, None, 5, 8),
    ]


@pytest.mark.parametrize("text_hash", [True, False])
def test_per_sample_layout(text_hash: bool) -> None:
    db = sqlite3.connect(":memory:")
    create_per_sample(db, text_hash)
    migrate(db, CHANNEL, [SOURCE_1, SOURCE_2], 0.5)
    assert tables(db) == NEW_TABLES

    assert rows(db, "SELECT * FROM messages WHERE kind = 'join'") == [
        (SOURCE_1, 1, "join", 7, None, 1000, None)
    ]
    assert rows(db, "SELECT * FROM joins ORDER BY user_id") == [(SOURCE_1, 1, 7), (SOURCE_1, 1, 9)]
    # The latest version's mentions are kept.
    assert rows(db, "SELECT mentions FROM messages WHERE message_id = 10") == [("@b",)]
    assert rows(db, "SELECT COUNT(*) FROM messages") == [(10,)]

    c = checks(db)
    assert len(c) == 10
    assert all(check["kind"] == "primary" for check in c.values())

    # Purged LLM check with the median probability.
    assert matches(c[1], {"status": "done", "method": "llm", "spam": 1, "prob": 0.9, "purged": 1})
    assert samples(db, 1) == [(0.9, None, None), (0.8, None, None), (0.95, None, None)]
    # Both cached verdict formats, without the reused samples.
    for check_id in (2, 3):
        assert c[check_id]["method"] == "cached" and c[check_id]["prob"] == 0.9
        assert samples(db, check_id) == []
    # Non-LLM verdicts keep their reasoning.
    assert c[4]["method"] == "short" and c[4]["reasoning"] == "Short message, skipped LLM check"
    assert c[5]["method"] == "regex" and c[5]["spam"] == 1
    # LLM errors become failed checks.
    assert matches(c[6], {"status": "failed", "method": None, "spam": None})
    assert c[6]["reasoning"] == "LLM check failed\nTimeoutError"
    # Verdicts without reasoning are unknown.
    assert matches(c[7], {"method": "unknown", "purged": 0, "reasoning": None})
    assert matches(c[8], {"method": "unknown", "purged": 1, "reasoning": None})
    # An edit with different content.
    assert matches(c[9], {"message_id": 10, "edited_at": 1100, "spam": 0, "purged": 1})
    assert c[1]["edited_at"] is None
    # A fresh sample keeps its reasoning.
    assert c[10]["purged"] == 0
    assert samples(db, 10) == [(0.2, "looks fine", None)]
    expected_text_hash = content("z") if text_hash else None
    assert c[10]["text_hash"] == expected_text_hash


def test_earliest_single_sample_without_reasoning_is_original() -> None:
    # Without an earlier check of the same LLM input, a sample without reasoning was purged.
    db = sqlite3.connect(":memory:")
    create_per_sample(db)
    db.execute("DELETE FROM spam_messages WHERE message_id = 10")
    db.commit()
    migrate(db, CHANNEL, [SOURCE_1, SOURCE_2], 0.5)
    first_id, first = min(checks(db).items())
    assert matches(first, {"message_id": 11, "method": "llm", "purged": 1})
    assert samples(db, first_id) == [(0.9, None, None)]


@pytest.mark.parametrize("caller_id", [True, False])
def test_check_based_layout(caller_id: bool) -> None:
    db = sqlite3.connect(":memory:")
    create_check_based(db, caller_id)
    migrate(db, CHANNEL, [SOURCE_1, SOURCE_2], 0.5)
    assert tables(db) == NEW_TABLES

    assert rows(db, "SELECT caller_id, mentions FROM messages WHERE message_id = 10") == [
        (5 if caller_id else None, "@bot")
    ]

    c = checks(db)
    assert matches(c[1], {"kind": "primary", "method": "llm", "spam": 0, "prob": 0.3})
    assert samples(db, 1) == [(0.3, "fine", None)]
    # A/B test checks get a verdict from the given threshold.
    assert matches(c[2], {"kind": "a_b_test", "method": "llm", "spam": 1, "prob": 0.7})
    assert c[2]["system_prompt_hash"] == SP_HASH_B
    assert matches(c[3], {"kind": "primary", "method": "cached", "prob": 0.3})
    assert samples(db, 3) == []
    # A later check of the same content is a resample, keeping only its fresh samples.
    assert matches(c[4], {"kind": "resample", "method": "llm", "prob": 0.3, "edited_at": None})
    assert samples(db, 4) == [(0.2, "r2", None), (0.4, "r3", None)]
    # A placeholder never filled in was interrupted.
    assert matches(c[5], {"status": "failed", "reasoning": INTERRUPTED_REASONING})
    assert matches(c[6], {"method": "guest_call", "spam": 1})
    assert c[6]["reasoning"] == "Called guest bot @x that sent spam"


def test_a_b_threshold_is_applied() -> None:
    db = sqlite3.connect(":memory:")
    create_check_based(db)
    migrate(db, CHANNEL, [SOURCE_1], 0.8)
    assert checks(db)[2]["spam"] == 0


def test_migrated_database_passes_foreign_key_check() -> None:
    for create in (create_per_sample, create_check_based):
        db = sqlite3.connect(":memory:")
        create(db)
        migrate(db, CHANNEL, [SOURCE_1], 0.5)
        assert rows(db, "PRAGMA foreign_key_check") == []
