"""
Test setup. The bot loads config.toml from the working directory on import, so a test config with an
in-memory database is loaded before any bot module is imported. The database is then initialized.
"""

import os, tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

TEST_CONFIG = """
bot_token = "test"
db_name = ":memory:"
admins = [1]
admin_name = "@admin"

[chats]
moderated = [-2]
monitor = -500

[spam]
regex = []

[llm]
openrouter_key = "test"
model = "test/model"
system_prompt = "Purpose: {purpose}"
threshold = 0.5
multisample_count = 3

[llm.chat_purposes]
default = "testing"

[channel_forwarding]
source = [-1]
channel = -999
"""

_config_dir = Path(tempfile.mkdtemp(prefix="janitorbot-test-"))
(_config_dir / "config.toml").write_text(TEST_CONFIG)
_cwd = os.getcwd()
os.chdir(_config_dir)
try:
    # Imported for the side effect of loading the test config.
    from janitorbot import config as _config  # noqa: F401  # pyright: ignore[reportUnusedImport]
finally:
    os.chdir(_cwd)

from janitorbot import db as _db  # noqa: E402

_db.init_db()

# Tables in an order that respects foreign keys when deleting.
_TABLES = (
    "samples",
    "actions",
    "checks",
    "joins",
    "mirrors",
    "messages",
    "llm_configs",
    "chats",
    "admins",
)


@pytest.fixture(autouse=True)
def clean_db() -> Iterator[None]:
    """Empty the shared in-memory database and its in-memory caches after each test."""
    yield
    for table in _TABLES:
        _db.cursor.execute(f"DELETE FROM {table}")
    _db.db.commit()
    _db.db_chats.clear()
    _db.db_admins.clear()
