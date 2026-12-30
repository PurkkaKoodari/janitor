# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

JanitorBot is a Telegram bot that moderates Telegram group chats using an LLM (via OpenRouter) for spam detection. It also forwards messages from "source" chats to a read-only channel for logging. `janitor.py` is a thin launcher; the bot logic lives in the `janitorbot/` package.

## Commands

Uses `uv` for dependency management (Python 3.13, locked in `uv.lock`).

```bash
# Run the bot
uv run python janitor.py

# Stress test the LLM system prompt against a Telegram chat export
# (The agent should NEVER run this due to cost)
uv run python stress_test.py "<chat_purpose>" messages.json > results.csv

# Run tests
uv run pytest

# Format code
uv run black .
```

`config.toml` must exist to run the bot (copy from `config.example.toml`) — it is gitignored. Tests use their own config and an in-memory database (`tests/conftest.py`).

## Code style

- Always use type annotations.
- Add docstrings for all new functions and classes, update existing ones. Humans may decide to omit docstrings.
- Use f-strings for formatting.
- Black, line length 100, target Python 3.13.
- Always run Black and the tests after finalizing code changes.
- Database and migration changes need tests in `tests/`.

## Architecture

The bot logic lives in the `janitorbot/` package, split into focused modules. Config and the OpenRouter client are initialized at **module level** on import. The database is opened by `init_db()`, called from `main()`; importing modules must never touch it.

- `janitorbot/log.py` — logging setup and the per-message `logger` proxy
- `janitorbot/util.py` — `spawn_task` for tracked fire-and-forget background tasks
- `janitorbot/models.py` — shared data classes, such as the `Verdict` of a spam check and the `MessageSource` (metadata for recording and acting on messages)
- `janitorbot/config.py` — Pydantic config models and the `cfg` loaded from `config.toml`
- `janitorbot/schema.py` — SQLite schema and migration from older databases
- `janitorbot/db.py` — SQLite connection, all queries, and the `effective_*` / `chat_purpose` / `chat_mode` helpers
- `janitorbot/llm.py` — LLM calls and OpenRouter request/response/error handling
- `janitorbot/messages.py` — message parsing into a `ParsedMessage` and a `MessageSource`, including complex admin commands and LLM input preparation
- `janitorbot/names.py` — `ChatName` / `UserName` display names and their fetch helpers
- `janitorbot/channel.py` — bulk message deletion, channel mirror deletion, and `forward_to_channel` / `edit_in_channel`: forwarding source messages (and edits) to the channel, only after spam checks pass
- `janitorbot/state.py` — in-memory per-user state stored in PTB user data, such as pending admin commands waiting for the admin's next message
- `janitorbot/describe.py` — formatting of LLM samples and verdicts for admins, shared by evaluations and searches
- `janitorbot/spam.py` — spam detection and delete/ban actions
- `janitorbot/commands.py` — Telegram command and callback-query handlers
- `janitorbot/search.py` — admin DM lookups of recorded reasonings: forwarded messages (falling back to simulation if unmatched) and `/search` messages
- `janitorbot/main.py` — message routing/spam-check orchestration (`process_message` / `process_edit`, admin DM command handling in `process_admin_commands`), the message handlers, auto-restart watcher, handler registration, `main()`
- `janitor.py` — thin launcher (`from janitorbot.main import main`)

### Chat roles

- **source** — chats whose messages are forwarded to the channel after spam filtering
- **moderated** — chats where spam is detected/deleted/banned but not forwarded
- **channel** — read-only channel where source messages are mirrored with inline buttons
- **monitor** — chat where deleted spam is forwarded for admin review

### Two-tier admin system

- **Static admins** — defined in `config.toml`, immutable at runtime; `admins[0]` is the superadmin with extra privileges (`/admin`, `/unadmin`, `/chats`)
- **Dynamic admins** — stored in the SQLite `admins` table, managed via `/admin`/`/unadmin`

`effective_admins()`, `effective_moderated_chats()`, etc. merge both static and dynamic sources.

### Message flow

1. `handle_message` → `process_message` (spawned as asyncio task)
2. **Spam check** (`check_spam`):
   - Regex patterns from `config.spam.regex` checked first (no LLM call)
   - Messages shorter than `llm.min_length` skip LLM
   - LLM call via OpenRouter returns `{"prob": float}` using structured JSON output, preceded by a `reasoning` string if `llm.reasoning_source` is `output`
   - If `llm.output_modality` is `decisions`, OpenRouter's Decisions API is called instead, asking a single yes/no question with the system prompt as its instructions
   - If `prob >= threshold`, calls `attempt_delete_ban`
   - If a fresh LLM verdict is spam, recent earlier copies in moderated chats that a single LLM sample or a cached verdict cleared are resampled in the background, once per system prompt (`resample_missed_spam`)
   - If `[llm.a_b_test]` overrides are set (`LLMConfig.a_b_test_config()`), the message is re-checked in the background with the B config and differing verdicts are reported (all results for admin evaluations)
3. **Channel forwarding** (`forward_to_channel`, called by `process_message` once spam checks pass): ignore rules → length heuristics → copies to channel with "See message" / "Delete this" buttons
4. The `mirrors` table maps channel messages to their source messages, enabling reply threading and self-deletion

Every spam-checked message, its checks, their LLM samples and the resulting delete/ban/report actions are recorded in the database. LLM verdicts are cached: a message whose LLM input matches identically reuses the median of all recorded LLM samples for it instead of calling the LLM. The cache key covers the system prompt, model, output modality, temperature, reasoning effort and reasoning source.

### Moderation modes (per chat, default `spam.mode`)

- `ban` — delete message and ban sender
  - an established user without recent repeated spam is sent an ephemeral warning instead
- `delete` — delete message only
- `test` — log only, no action

### Auto-restart

A background daemon thread (`_watch_and_restart`) polls `janitor.py`, `config.toml`, and all `janitorbot/*.py` package files every second and calls `os.execv` to restart when any of them changes. It first imports all code and loads the config in a subprocess; if that fails (e.g. invalid config or outdated dependencies), it notifies the superadmin (even in `quiet` mode) and keeps the old process running until the next change.

### Database

See [docs/database.md](docs/database.md) for the schema and its conventions. Record facts as they happened rather than relying on the config staying the same.

### Config structure (`config.toml`)

Key sections: `[chats]`, `[spam]`, `[established_user]`, `[new_user]`, `[llm]`, `[llm.chat_purposes]`, `[channel_forwarding]`. Validated via Pydantic models at startup.
