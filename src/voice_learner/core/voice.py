"""A voice: its settings, its rules, its essence and its illustrative pairs, as read from its files.

The pairs themselves (layer 1) aren't held here. There can be many, and they're read and appended
through the `PairLog` port as they're needed.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from typing import Any

from voice_learner.core.documents import ClaimData, Document, RuleData, VoiceFormatError

GRADUATE_AFTER = 3


@dataclass(frozen=True, slots=True)
class Settings:
    """A voice's settings, from `voice.toml`.

    `graduate_after` is how many pairs showing one pattern make it a candidate rule. Switches for
    the learning mechanisms join as each mechanism is built.
    """

    name: str
    graduate_after: int = GRADUATE_AFTER


@dataclass(frozen=True, slots=True)
class Voice:
    """A voice as read: settings, rules (layer 2), essence (layer 3) and illustrative pairs."""

    settings: Settings
    rules: Document[RuleData]
    essence: Document[ClaimData]
    examples: str


def parse_settings(text: str, *, default_name: str) -> Settings:
    """Read `voice.toml`, refusing a key or a value it doesn't know."""
    try:
        table: dict[str, Any] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise VoiceFormatError(f"not valid TOML: {error}") from error
    unknown = sorted(set(table) - {"name", "learning"})
    if unknown:
        raise VoiceFormatError(f"unknown setting {unknown[0]!r}")
    name = table.get("name", default_name)
    if not isinstance(name, str) or not name.strip():
        raise VoiceFormatError("name must be text with a character in it")
    learning = table.get("learning", {})
    if not isinstance(learning, dict):
        raise VoiceFormatError("learning must be a table of settings")
    unknown = sorted(set(learning) - {"graduate_after"})
    if unknown:
        raise VoiceFormatError(f"unknown setting {unknown[0]!r} in learning")
    graduate_after = learning.get("graduate_after", GRADUATE_AFTER)
    if type(graduate_after) is not int or graduate_after < 1:
        raise VoiceFormatError("graduate_after must be a whole number, 1 or more")
    return Settings(name=name, graduate_after=graduate_after)
