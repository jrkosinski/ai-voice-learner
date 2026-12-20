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
REPLAYS = 4
JUDGMENTS = 20
INFERENCES = 5
GRADUATIONS = ("manual", "automatic")


@dataclass(frozen=True, slots=True)
class Settings:
    """A voice's settings, from `voice.toml`.

    `graduate_after` is how often a pattern has to show before it's a candidate rule: for a word
    swapped or cut, in that many separate learns, net of the learns that put it back, and for a
    preference, the same, net of the learns that go against it. `model` and `effort` choose the
    model that drafts in this voice and how hard it thinks; left out, the model adapter's defaults
    apply. Which models and efforts exist is the adapter's to check.

    `cut_pass` switches the second pass after every draft or rewrite, the one that only cuts.
    `read_reasons` switches the model's reading of the words in a reason; with it off, words are
    kept with the pairs and tags alone are acted on. `ask_broken_rules` switches the question an
    edit with no reason files when it breaks a rule; with it off, the edit is learned from at once.
    `count_bans` switches code's counts of the evidence for what the rules ban. `count_swaps`
    switches the candidates from the words swapped and cut; with it off, no phrase is one.
    `graduation` says when candidates graduate into the rules: `manual`, when asked, or `automatic`,
    after every learn. `replays` is how many past edits the replay gate rewrites for each candidate;
    0 switches the gate off. `inferences` is how many calls a recount makes to read what edits given
    no reason show about the person's preferences; 0 switches that off. `judgments` is how many
    edits and paragraphs a recount asks the model to judge against the rules code can't check; 0
    switches the judging off. Every mechanism has a switch, for the ablation that measures what each
    one adds.
    """

    name: str
    graduate_after: int = GRADUATE_AFTER
    model: str | None = None
    effort: str | None = None
    cut_pass: bool = True
    read_reasons: bool = True
    ask_broken_rules: bool = True
    count_bans: bool = True
    count_swaps: bool = True
    graduation: str = "manual"
    replays: int = REPLAYS
    judgments: int = JUDGMENTS
    inferences: int = INFERENCES


@dataclass(frozen=True, slots=True)
class Voice:
    """A voice as read: settings, rules (layer 2), essence (layer 3) and illustrative pairs."""

    settings: Settings
    rules: Document[RuleData]
    essence: Document[ClaimData]
    examples: str


def _table(table: dict[str, Any], key: str, allowed: set[str]) -> dict[str, Any]:
    value = table.get(key, {})
    if not isinstance(value, dict):
        raise VoiceFormatError(f"{key} must be a table of settings")
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise VoiceFormatError(f"unknown setting {unknown[0]!r} in {key}")
    return value


def parse_settings(text: str, *, default_name: str) -> Settings:
    """Read `voice.toml`, refusing a key or a value it doesn't know."""
    try:
        table: dict[str, Any] = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise VoiceFormatError(f"not valid TOML: {error}") from error
    unknown = sorted(set(table) - {"name", "learning", "model", "writing"})
    if unknown:
        raise VoiceFormatError(f"unknown setting {unknown[0]!r}")
    name = table.get("name", default_name)
    if not isinstance(name, str) or not name.strip():
        raise VoiceFormatError("name must be text with a character in it")
    learning = _table(
        table,
        "learning",
        {
            "graduate_after",
            "read_reasons",
            "ask_broken_rules",
            "count_bans",
            "count_swaps",
            "graduation",
            "replays",
            "judgments",
            "inferences",
        },
    )
    graduate_after = learning.get("graduate_after", GRADUATE_AFTER)
    if type(graduate_after) is not int or graduate_after < 1:
        raise VoiceFormatError("graduate_after must be a whole number, 1 or more")
    model = _table(table, "model", {"name", "effort"})
    model_name = _word(model.get("name"), "the model's name")
    effort = _word(model.get("effort"), "effort")
    writing = _table(table, "writing", {"cut_pass"})
    cut_pass = _switch(writing, "cut_pass")
    read_reasons = _switch(learning, "read_reasons")
    ask_broken_rules = _switch(learning, "ask_broken_rules")
    count_bans = _switch(learning, "count_bans")
    count_swaps = _switch(learning, "count_swaps")
    graduation = learning.get("graduation", "manual")
    if graduation not in GRADUATIONS:
        raise VoiceFormatError("graduation must be manual or automatic")
    replays = learning.get("replays", REPLAYS)
    if type(replays) is not int or replays < 0:
        raise VoiceFormatError("replays must be a whole number, 0 or more")
    judgments = learning.get("judgments", JUDGMENTS)
    if type(judgments) is not int or judgments < 0:
        raise VoiceFormatError("judgments must be a whole number, 0 or more")
    inferences = learning.get("inferences", INFERENCES)
    if type(inferences) is not int or inferences < 0:
        raise VoiceFormatError("inferences must be a whole number, 0 or more")
    return Settings(
        name=name,
        graduate_after=graduate_after,
        model=model_name,
        effort=effort,
        cut_pass=cut_pass,
        read_reasons=read_reasons,
        ask_broken_rules=ask_broken_rules,
        count_bans=count_bans,
        count_swaps=count_swaps,
        graduation=graduation,
        replays=replays,
        judgments=judgments,
        inferences=inferences,
    )


def _switch(table: dict[str, Any], key: str) -> bool:
    """A setting that switches a mechanism: on unless it says false."""
    value = table.get(key, True)
    if type(value) is not bool:
        raise VoiceFormatError(f"{key} must be true or false")
    return value


def _word(value: object, what: str) -> str | None:
    """A setting that's one piece of text: not empty, and no spaces around it to hide a typo."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise VoiceFormatError(f"{what} must be text with no spaces around it")
    return value
