"""Tests for restarting the bot when its files change."""

import asyncio, os
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock

import pytest
from telegram import Bot

from janitorbot import config, main
from tests.conftest import TEST_CONFIG


class Restarted(Exception):
    """Raised in place of replacing the process."""


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the test in a directory with a valid config and launcher, and return the config path."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "janitor.py").touch()
    path = tmp_path / "config.toml"
    path.write_text(TEST_CONFIG)
    return path


def test_valid_config_leaves_running_config(config_file: Path) -> None:
    """A valid new config is accepted without replacing the running one."""
    old = config.cfg
    config_file.write_text(TEST_CONFIG.replace("@admin", "@other"))
    assert main._new_config_error() is None  # pyright: ignore[reportPrivateUsage]
    assert config.cfg is old and main.cfg is old
    assert old.admin_name == "@admin"


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("threshold = 0.5", "", "llm.threshold: Field required"),
        ("openrouter_key =", "openruter_key =", "llm.openruter_key: Extra inputs"),
        ("admins = [1]", "admins = [", "TOMLDecodeError"),
    ],
)
def test_invalid_config_described(config_file: Path, old: str, new: str, expected: str) -> None:
    """Problems are described without leaking config values."""
    config_file.write_text(
        TEST_CONFIG.replace('openrouter_key = "test"', 'openrouter_key = "secret"').replace(
            old, new
        )
    )
    error = main._new_config_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None
    assert expected in error
    assert "secret" not in error


def test_missing_config(config_file: Path) -> None:
    """A missing config file is reported as an error."""
    config_file.unlink()
    error = main._new_config_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and "FileNotFoundError" in error


@pytest.mark.parametrize("notify_fails", [False, True])
@pytest.mark.parametrize(
    ("code_changed", "reason"),
    [
        (False, "Failed to load the changed config.toml"),
        (True, "Code files were updated"),
    ],
)
def test_watcher_survives_invalid_config(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    notify_fails: bool,
    code_changed: bool,
    reason: str,
) -> None:
    """An invalid config is reported once, and the bot restarts after it is fixed."""
    monkeypatch.setattr(main.cfg, "quiet", True)
    bot = AsyncMock()
    if notify_fails:
        bot.send_message.side_effect = RuntimeError("no network")
    ticks = 0

    def write(text: str) -> None:
        config_file.write_text(text)
        os.utime(config_file, (ticks, ticks))

    def sleep(_: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            write("invalid")
            if code_changed:
                os.utime("janitor.py", (ticks, ticks))
        elif ticks == 4:
            bot.send_message.assert_awaited_once()
            write(TEST_CONFIG)
        elif ticks > 4:
            pytest.fail("did not restart")

    def execv(*_: object) -> None:
        raise Restarted

    monkeypatch.setattr(main.time, "sleep", sleep)
    monkeypatch.setattr(main.os, "execv", execv)

    async def run() -> None:
        await asyncio.to_thread(
            main._watch_and_restart,  # pyright: ignore[reportPrivateUsage]
            cast(Bot, bot),
            asyncio.get_running_loop(),
        )

    with pytest.raises(Restarted):
        asyncio.run(run())
    assert ticks == 4
    bot.send_message.assert_awaited_once()
    assert bot.send_message.await_args.kwargs["chat_id"] == 1
    text = bot.send_message.await_args.kwargs["text"]
    assert text.startswith(reason)
    assert "TOMLDecodeError" in text
