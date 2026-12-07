"""The example voice: the owner's default voice, as it ships with the package."""

import os
import re
from pathlib import Path

import pytest

from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.core.documents import Banned

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "voices" / "default"

# The words and phrases the example's examples had before publishing, from the owner's work and
# from the repo the voice was learned in, are listed in a private file kept off this repo. The test
# that keeps them out runs where that file is, and is skipped elsewhere.
KEPT_OUT = Path(
    os.environ.get(
        "VOICE_LEARNER_KEPT_OUT", Path.home() / ".config" / "ai-voice-learner" / "kept-out.txt"
    )
)


def phrases(text: str, longest: int = 3) -> set[str]:
    """Every run of one to `longest` words in the text, lowercased."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())
    return {
        " ".join(words[start : start + size])
        for size in range(1, longest + 1)
        for start in range(len(words) - size + 1)
    }


def test_the_example_voice_loads() -> None:
    voice = VoiceFolder(EXAMPLE).load()
    assert voice.settings.name == "default"
    assert len(voice.rules.sections) >= 10


def test_the_example_voice_writes_back_exactly() -> None:
    text = (EXAMPLE / "WritingStyle.md").read_text(encoding="utf-8")
    assert VoiceFolder(EXAMPLE).load().rules.render() == text


def banned(rule: str) -> tuple[Banned, ...]:
    return VoiceFolder(EXAMPLE).load().rules.section(rule).data.banned


def test_the_banned_words_rule_bans_words_patterns_and_loose_patterns_with_alternatives() -> None:
    entries = banned("Banned Words")
    words = {word: entry.alternatives for entry in entries for word in entry.words}
    assert words["load-bearing"] == ()
    assert words["whilst"] == ("while",)
    assert {entry.kind for entry in entries} == {"word", "pattern", "loose"}
    loose = [entry for entry in entries if entry.kind == "loose"]
    assert all(entry.description and entry.examples for entry in loose)
    assert any("has" in entry.alternatives for entry in loose)


def em_dash_patterns() -> list[str]:
    return [entry.pattern for entry in banned("No em-dashes") if entry.pattern is not None]


@pytest.mark.parametrize("text", ["a \u2014 b", "a -- b", "a--b", "a --- b", "a---b"])
def test_the_em_dash_check_catches_a_dash_in_prose(text: str) -> None:
    assert any(re.search(pattern, text) for pattern in em_dash_patterns())


@pytest.mark.parametrize(
    "text",
    [
        "Run the script with --write to save.",
        "The last part.\n\n---\n\nThe next part.",
        "---\ntitle: notes\n---\nBody",
        "A load-bearing hyphen, once.",
    ],
    ids=["a command-line flag", "a horizontal rule", "front matter", "a hyphen"],
)
def test_the_em_dash_check_leaves_what_the_rule_allows(text: str) -> None:
    assert not any(re.search(pattern, text) for pattern in em_dash_patterns())


def test_phrases_are_found_however_they_are_written() -> None:
    assert {"alpha", "beta-gamma", "alpha beta-gamma delta"} <= phrases("Alpha, BETA-gamma delta.")


@pytest.mark.skipif(not KEPT_OUT.is_file(), reason="the private list isn't on this machine")
def test_nothing_on_the_private_list_is_left() -> None:
    listed = [
        line.strip().lower()
        for line in KEPT_OUT.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    longest = max((len(phrase.split()) for phrase in listed), default=1)
    found = phrases((EXAMPLE / "WritingStyle.md").read_text(encoding="utf-8"), longest)
    assert not [phrase for phrase in listed if phrase in found]


def test_the_example_has_no_em_dash() -> None:
    assert "\u2014" not in (EXAMPLE / "WritingStyle.md").read_text(encoding="utf-8")
