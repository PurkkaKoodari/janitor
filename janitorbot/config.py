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

import re, tomllib
from functools import cached_property
from typing import Annotated, Literal, Self

from openrouter.components import ReasoningEffort
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainValidator,
    computed_field,
    field_validator,
    model_validator,
)

from janitorbot.log import logger


class StrictModel(BaseModel):
    """Base for config models that rejects unknown keys and type coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)


class Rule(StrictModel):
    regex: str
    # None means "don't care", True means "must have media", False means "must not have media"
    media: bool | None = None
    # if True, messages matching this rule will be deleted if they are edited to match, even if they previously didn't match
    delete: bool = False


Mode = Literal["test", "delete", "ban"]
# What the model outputs, which determines the API used: text through chat completions, or typed
# answers through the Decisions API.
OutputModality = Literal["text", "decisions"]
# Where the reasoning for LLM verdicts comes from: the model's native reasoning trace, a field
# requested in its JSON output, the excerpts a decision model cites, or nowhere.
ReasoningSource = Literal["trace", "output", "evidence", "none"]
# The reasoning sources available for each output modality.
REASONING_SOURCES: dict[OutputModality, tuple[ReasoningSource, ...]] = {
    "text": ("trace", "output", "none"),
    "decisions": ("evidence", "none"),
}


class ChatsConfig(StrictModel):
    moderated: list[int]
    monitor: int
    delete_join_leave: bool = False


class SpamConfig(StrictModel):
    regex: list[str]
    mode: Mode = "ban"
    forwarded_story: bool = True
    channel_forwarded_with_keyboard: bool = True
    channel_forwarded_cyrillic_and_links: bool = True
    via_bot_forwarded_with_keyboard: bool = True
    suspicious_link_regex: str = r"@\w+|https?://t\.me|https?://vk\."


class EstablishedUserConfig(StrictModel):
    min_days: float = 7
    min_nonspam_messages: int = 10
    ban_threshold_days: float = 1
    ban_threshold_messages: int = 3
    warning_message: str = ""

    @field_validator("warning_message")
    @classmethod
    def warning_message_valid(cls, v: str) -> str:
        """Check that the warning is empty (disabled) or a valid template mentioning the user."""
        if not v:
            return v
        try:
            formatted = v.format(user="<user>", admin_name="")
        except (LookupError, AttributeError, ValueError) as ex:
            raise ValueError(
                "invalid template: only {user} and {admin_name} can be used, "
                "and other braces must be doubled"
            ) from ex
        if "{user}" not in v or "<user>" not in formatted:
            raise ValueError("must mention the user with {user}")
        return v


class NewUserConfig(StrictModel):
    max_days: float = 2
    max_nonspam_messages: int = 2


def _require_false(v: object) -> Literal[False]:
    """Accept only the literal False, unlike Literal[False] which accepts 0 even in strict mode."""
    if v is not False:
        raise ValueError("must be false")
    return v


# False in the A/B test config, meaning "same as A".
SameAsA = Annotated[Literal[False], PlainValidator(_require_false)]


class ABTestConfig(StrictModel):
    spam_sample_rate: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    nonspam_sample_rate: Annotated[float, Field(ge=0.0, le=1.0)] = 1.0
    model: SameAsA | str = False
    output_modality: SameAsA | OutputModality = False
    temperature: SameAsA | float = False
    reasoning_effort: SameAsA | ReasoningEffort = False
    reasoning_source: SameAsA | ReasoningSource = False
    system_prompt: SameAsA | str = False
    threshold: SameAsA | float = False
    multisample_threshold: SameAsA | float = False
    multisample_count: SameAsA | int = False


class LLMConfig(StrictModel):
    openrouter_key: str
    model: str
    output_modality: OutputModality = "text"
    temperature: float = 0.5
    reasoning_effort: ReasoningEffort = "medium"
    reasoning_source: ReasoningSource = "trace"
    timeout: float = 15.0
    retry_delay: float = 1.0
    retry_count: int = 2
    min_length: int = 20
    system_prompt: str
    threshold: float
    multisample_threshold: float = 0.25
    multisample_count: int = 0
    missed_resample_days: float = 0
    report_provider_issues: bool = True
    report_no_reasoning: bool = True
    outlier_threshold: float = 0.2
    chat_purposes: dict[str, str]
    reasoning_retention_days: int = 90
    a_b_test: ABTestConfig = ABTestConfig()

    @field_validator("openrouter_key")
    @classmethod
    def or_key_not_empty(cls, v: str) -> str:
        assert v != "" and v != "FILLME", "OpenRouter key must be set"
        return v

    @field_validator("chat_purposes")
    @classmethod
    def purposes_has_default(cls, v: dict[str, str]) -> dict[str, str]:
        assert "default" in v, "llm.chat_purposes must have a 'default' key"
        return v

    @model_validator(mode="after")
    def reasoning_source_available(self) -> Self:
        """Check that the reasoning sources of both A and B exist for their output modalities."""
        for name, config in (("", self), ("a_b_test: ", self.a_b_test_config())):
            if config is None:
                continue
            available = REASONING_SOURCES[config.output_modality]
            if config.reasoning_source not in available:
                raise ValueError(
                    f"{name}reasoning_source must be one of {', '.join(available)} "
                    f"when output_modality is {config.output_modality}"
                )
        return self

    def a_b_test_config(self) -> "LLMConfig | None":
        """
        Return this config with the A/B test overrides applied, or None if no override differs
        from this config (i.e. A/B testing is disabled).
        """
        overrides = {
            key: value
            for key, value in self.a_b_test.model_dump(
                exclude={"spam_sample_rate", "nonspam_sample_rate"}
            ).items()
            if value is not False and value != getattr(self, key)
        }
        if not overrides:
            return None
        return self.model_copy(update=overrides | {"a_b_test": ABTestConfig()})


class ChannelForwardingConfig(StrictModel):
    source: list[int] = []
    channel: int = 0
    ignore_recent_seconds: int = 900
    ignore_length_min_from_silent: int = 15
    ignore_length_min_from_ignored: int = 20
    ignore_rules: list[Rule] = []

    @field_validator("ignore_rules", mode="after")
    @classmethod
    def filter_invalid_rules(cls, v: list[Rule]) -> list[Rule]:
        valid: list[Rule] = []
        for rule in v:
            try:
                re.compile(rule.regex, re.I)
                valid.append(rule)
            except Exception as e:
                logger.error("Ignoring invalid regex %s: %s", rule.regex, e)
        return valid


class Config(StrictModel):
    bot_token: str
    db_name: str
    admins: list[int]
    debug: bool = False
    quiet: bool = False
    admin_name: str
    spam: SpamConfig
    established_user: EstablishedUserConfig = EstablishedUserConfig()
    new_user: NewUserConfig = NewUserConfig()
    chats: ChatsConfig
    llm: LLMConfig
    channel_forwarding: ChannelForwardingConfig = ChannelForwardingConfig()

    @field_validator("bot_token")
    @classmethod
    def token_not_empty(cls, v: str) -> str:
        assert v != "" and v != "FILLME", "Token must be set"
        return v

    @computed_field
    @cached_property
    def spam_pattern(self) -> str:
        return "|".join(self.spam.regex) or "a^"

    @computed_field
    @cached_property
    def moderated_chats(self) -> frozenset[int]:
        """Source and moderated chats — where spam moderation is applied."""
        return frozenset(self.chats.moderated) | frozenset(self.channel_forwarding.source)

    @computed_field
    @cached_property
    def spam_checked_chats(self) -> frozenset[int]:
        """Moderated chats plus admin DM IDs — chats the bot checks for spam."""
        return self.moderated_chats | frozenset(self.admins)

    @computed_field
    @cached_property
    def member_chats(self) -> frozenset[int]:
        """Moderated chats plus the channel — chats the bot is intentionally a member of."""
        return self.moderated_chats | {self.channel_forwarding.channel}


with open("config.toml", "rb") as file:
    cfg = Config.model_validate(tomllib.load(file))
