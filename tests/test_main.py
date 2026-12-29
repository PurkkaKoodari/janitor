"""Tests for restarting the bot when its files change."""

import asyncio, os, subprocess
from pathlib import Path
from typing import cast
from unittest.mock import AsyncMock, Mock

import pytest
from telegram import Bot

from janitorbot import main
from tests.conftest import TEST_CONFIG


class Restarted(Exception):
    """Raised in place of replacing the process."""


@pytest.fixture
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the test in a directory with a valid config and launcher, and return the config path."""
    monkeypatch.chdir(tmp_path)
    # Lets the import check's subprocess find the package.
    monkeypatch.setenv("PYTHONPATH", str(Path(main.__file__).parents[1]))
    (tmp_path / "janitor.py").touch()
    path = tmp_path / "config.toml"
    path.write_text(TEST_CONFIG)
    return path


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        ("threshold = 0.5", "", "llm.threshold: Field required"),
        ("openrouter_key =", "openruter_key =", "llm.openruter_key: Extra inputs"),
        ("admins = [1]", "admins = [", "TOMLDecodeError"),
        (
            "threshold = 0.5",
            'threshold = 0.5\noutput_modality = "decisions"',
            "reasoning_source must be one of evidence, none when output_modality is decisions",
        ),
    ],
)
def test_invalid_config_described(
    config_file: Path, capfd: pytest.CaptureFixture[str], old: str, new: str, expected: str
) -> None:
    """Problems are described without leaking config values, even to the log."""
    config_file.write_text(
        TEST_CONFIG.replace('openrouter_key = "test"', 'openrouter_key = "secret"').replace(
            old, new
        )
    )
    error = main._restart_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and error.in_config
    assert expected in error.description
    output = capfd.readouterr()
    assert "secret" not in error.description + output.out + output.err


def test_missing_config(config_file: Path) -> None:
    """A missing config file is reported as an error."""
    config_file.unlink()
    error = main._restart_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and error.in_config
    assert "FileNotFoundError" in error.description


def test_new_code_leaves_database(config_file: Path) -> None:
    """Valid code passes the import check without touching the configured database."""
    config_file.write_text(TEST_CONFIG.replace(":memory:", "live.db"))
    assert main._restart_error() is None  # pyright: ignore[reportPrivateUsage]
    assert not (config_file.parent / "live.db").exists()


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("from telegram import Missing", "janitor: ImportError: cannot import name 'Missing'"),
        ("import missing_dep", "janitor: ModuleNotFoundError: No module named 'missing_dep'"),
        ("def", "janitor: SyntaxError"),
        ("raise SystemExit(3)", "exited with status 3"),
    ],
)
def test_broken_code_described(config_file: Path, code: str, expected: str) -> None:
    """Errors when importing the new code are described."""
    (config_file.parent / "janitor.py").write_text(code)
    error = main._restart_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and not error.in_config
    assert expected in error.description


def test_broken_config_module(config_file: Path) -> None:
    """A config module that can't be imported is a code error, even if config.toml is invalid."""
    package = config_file.parent / "janitorbot"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "config.py").write_text("from pydantic import Missing")
    config_file.write_text("invalid")
    error = main._restart_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and not error.in_config
    assert error.description.startswith("janitorbot.config: ImportError")


def test_code_check_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """An import check that hangs is reported as an error."""
    run = Mock(side_effect=subprocess.TimeoutExpired("python", 60))
    monkeypatch.setattr(main.subprocess, "run", run)
    error = main._restart_error()  # pyright: ignore[reportPrivateUsage]
    assert error is not None and not error.in_config
    assert "TimeoutExpired" in error.description


def test_watcher_survives_broken_code(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Broken code prevents restarting, even for config changes, until the code is fixed."""
    bot = AsyncMock()
    launcher = config_file.parent / "janitor.py"
    ticks = 0

    def sleep(_: float) -> None:
        nonlocal ticks
        ticks += 1
        if ticks == 1:
            launcher.write_text("import missing_dep")
            os.utime(launcher, (ticks, ticks))
        elif ticks == 2:
            os.utime(config_file, (ticks, ticks))
        elif ticks == 3:
            assert bot.send_message.await_count == 2
            launcher.write_text("")
            os.utime(launcher, (ticks, ticks))
        else:
            pytest.fail("did not restart")

    monkeypatch.setattr(main.time, "sleep", sleep)
    monkeypatch.setattr(main.os, "execv", Mock(side_effect=Restarted))

    async def run() -> None:
        await asyncio.to_thread(
            main._watch_and_restart,  # pyright: ignore[reportPrivateUsage]
            cast(Bot, bot),
            asyncio.get_running_loop(),
        )

    with pytest.raises(Restarted):
        asyncio.run(run())
    assert ticks == 3
    assert bot.send_message.await_count == 2
    for call in bot.send_message.await_args_list:
        assert "The current code failed to load" in call.kwargs["text"]
        assert "missing_dep" in call.kwargs["text"]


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
