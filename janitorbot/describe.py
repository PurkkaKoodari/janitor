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

from collections.abc import Container, Iterable

from janitorbot.db import RecordedCheck
from janitorbot.models import Verdict

# The maximum length of text sent in a single message.
MAX_TEXT_LENGTH = 4095


def reasoning_line(reasoning: str | None, label: str = "Reasoning") -> str:
    """Return a labeled line with the reasoning to append to a message, or nothing if empty."""
    return f"\n{label}: {reasoning}" if reasoning else ""


def describe_sample(
    index: int,
    count: int,
    *,
    prob: float | None,
    reasoning: str | None = None,
    error: str | None = None,
    origin: str | None = None,
) -> str:
    """
    Describe an LLM sample, or a failed call if prob is None, by its 1-based index of count. For
    reused samples, origin describes the message the sample was originally taken for.

    The probability of an only sample is left out, as it is the same as the verdict's. The result
    is empty if there is nothing else to describe.
    """
    if count > 1:
        name = f"Sample {index}/{count}"
        if prob is None:
            return f"{name} failed: {error}"
        text = f"{name}: spam probability {prob:.2f}"
        if origin:
            text += f"\nReused from {origin}"
        return text + reasoning_line(reasoning)

    if prob is None:
        return f"Error: {error}"
    text = f"Sample reused from {origin}" if origin else ""
    return (text + reasoning_line(reasoning)).lstrip("\n")


def hidden_samples(check: Verdict | RecordedCheck) -> tuple[Container[object], list[str]]:
    """
    For cached checks, return which of the samples to leave out to keep the description short: all
    but the 2 lowest, the 2 highest and the 1 or 2 median ones. Also return a description of how
    many samples were left out, if any.
    """
    if not check.cached:
        # Verdicts that aren't entirely cached are described in full.
        return set[None](), []
    reused = [sample for sample in check.samples if sample.prob is not None]
    ordered = sorted(reused, key=lambda sample: sample.prob or 0.0)
    count = len(ordered)
    shown = {0, 1, (count - 1) // 2, count // 2, count - 2, count - 1}
    hidden = {sample for position, sample in enumerate(ordered) if position not in shown}
    if not hidden:
        return set[None](), []
    return hidden, [f"{len(hidden)} more reused sample{"s" if len(hidden) > 1 else ""} not shown."]


def describe_samples(verdict: Verdict) -> list[str]:
    """
    Describe each LLM sample of the verdict with its reasoning, leaving some out if there are many
    cached ones. The probability is only included if there are multiple samples.
    """
    hidden, hidden_desc = hidden_samples(verdict)
    return [
        describe_sample(index, len(verdict.samples), prob=sample.prob, reasoning=sample.reasoning)
        for index, sample in enumerate(verdict.samples, 1)
        if sample not in hidden
    ] + hidden_desc


def describe_probability(verdict: Verdict) -> str:
    """Describe the spam probability of the verdict, and whether it was reused."""
    return f"{verdict.sample_range}{", cached" if verdict.cached else ""}"


def pack_parts(parts: Iterable[str]) -> list[str]:
    """Combine the parts into as few messages as possible, truncating only too long parts."""
    texts: list[str] = []
    for part in parts:
        if not texts or len(texts[-1]) + 2 + len(part) > MAX_TEXT_LENGTH:
            texts.append(part[:MAX_TEXT_LENGTH])
        else:
            texts[-1] += f"\n\n{part}"
    return texts
