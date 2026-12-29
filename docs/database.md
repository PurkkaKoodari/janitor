# Database

SQLite, created and migrated by `janitorbot/schema.py`. The schema version is `PRAGMA user_version`; unversioned databases have one of the legacy layouts and are converted in one transaction. Legacy conversion is SQL: each legacy layout is first normalized into temp tables/views, then converted by one script. Legacy reused samples are dropped, as their originals weren't recorded.

## Principles

- Record facts as they happened, never relying on the config staying the same: store the chat a mirror is in, the LLM config behind a system prompt hash, where a report was sent, and so on.
- States are explicit columns (`status`, `kind`, `method`, `result`), not interpretations of NULLs or marker strings.
- Adding a schema change: bump `SCHEMA_VERSION` and add a migration step from the previous version.

## Tables

### `messages`

One row per message seen in a spam-checked chat, keyed by `(chat_id, message_id)`. `kind` is `message` or `join`. `mentions` and `caller_id` reflect the latest checked version.

### `joins`

Users joined by each join message.

### `checks`

One row per check of a message version.

- `kind`: `primary` (sets the verdict), `resample` (missed-spam resample, also sets the verdict) or `a_b_test` (only affects caching and search).
- `status`: `pending` while in progress, `done`, or `failed` (LLM error or interrupted by restart). Every check that calls the LLM starts pending, so failed calls can be recorded with it as they happen; a pending primary check also lets the message be acted on meanwhile. Pending checks are marked failed on startup.
- `method`: how the verdict was reached (`llm`, `cached`, `regex`, …; `unknown` for migrated rows without reasoning). `reasoning` holds non-LLM reasoning or the error.
- The message's current verdict is its latest non-A/B `done` check; it counts as spam if any such check was spam.
- `text_hash` hashes only the text, so searches can fall back to it when attachments differ or the verdict was not from the LLM.
- `purged` is set after `reasoning_retention_days`, which clears sample reasonings and check errors. Sample errors are exception messages without message content, so they are kept.

### `samples`

LLM calls of a check: samples with `prob`, or failed calls (including retries) with `error` instead. Both are recorded with the pending check as they happen (samples by the `record_sample` hook of `llm_check`, failed calls by `report_error`, possibly after the check completed). Anything using samples must filter on `prob IS NOT NULL`.

- Reused samples (cached verdicts, resamples) reference the original via `reused_sample_id` and have no reasoning or metadata. A check whose LLM verdict has no samples of its own is recorded with `method` `cached`. The verdict cache is the median of all original successful samples with the same `content_hash` and `system_prompt_hash`.
- Fresh calls store their metadata (latency, generation ID, served model, tokens, finish reason). Every call that generated response starts a delayed OpenRouter generation lookup to fill in `provider` and `cost`. Providers for error responses are known without a lookup.
- Every model sample is valid alone and can be reused right away, even while its check is in progress or after it was interrupted. Recording a sample therefore also stores the check's hashes.

### `llm_configs`

Model, output modality, temperature, reasoning effort, reasoning source and system prompt behind each `system_prompt_hash`.

### `actions`

What the bot did due to a check: `report` (with the monitor chat/message), `delete` and `ban`, each `done`, `skipped` (with the reason in `detail`) or `failed` (with the error). Bulk deletions and channel mirror deletions are also recorded.

### `mirrors`

Channel copies of source messages, keyed by `(channel_id, channel_message_id)`. `chat_id` is NULL for some migrated mirrors whose source chat is unknown.

### `chats`

Dynamically added moderated chats and per-chat setting overrides (NULL = config default); cached in memory as `db_chats`.

### `admins`

Dynamically added admin user IDs.
