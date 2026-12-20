"""A voice on disk: one folder of its settings, documents, samples, and what it learned."""

from __future__ import annotations

import os
import stat
import tempfile
from collections.abc import Callable
from pathlib import Path

from voice_learner.adapters.graduation_file import JsonlGraduationLog
from voice_learner.adapters.judgment_file import JsonlJudgmentLog
from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.adapters.preference_file import JsonlPreferenceLog
from voice_learner.adapters.question_file import JsonlQuestionLog
from voice_learner.core.documents import (
    ClaimData,
    Document,
    ReadOnlyError,
    RuleData,
    VoiceFormatError,
    parse_essence,
    parse_rules,
)
from voice_learner.core.evidence import Sample
from voice_learner.core.voice import Voice, parse_settings

SETTINGS = "voice.toml"
RULES = "WritingStyle.md"
ESSENCE = "Essence.md"
EXAMPLES = "EditPatterns.md"
PAIRS = "pairs.jsonl"
QUESTIONS = "questions.jsonl"
GRADUATIONS = "graduations.jsonl"
JUDGMENTS = "judgments.jsonl"
PREFERENCES = "preferences.jsonl"
SAMPLES = "samples"
WRITTEN = ".written"
SAMPLE_SUFFIXES = (".md", ".markdown", ".txt")


class VoiceFolder:
    """A `VoiceStore` kept as a folder of files a person can read and edit.

    Every file is optional: a missing one reads as empty, and the voice's name defaults to the
    folder's. Files are read and written as bytes; line endings survive untouched.

    Saving a document refuses if the file changed since the document was read: the person may have
    edited it in the meantime, and their edit wins. It checks again just before the new file takes
    the old one's place. It writes through a symlink to the file it points at, keeps the file's
    permissions, and leaves a read-only file alone.

    A save that isn't refused keeps a copy of what it wrote in `.written/`, under the document's
    name, even when nothing changed: what differs between the copy and the document is the
    person's (`voice_learner.core.layers`).
    """

    def __init__(self, path: Path) -> None:
        """Keep the voice in the folder at `path`."""
        self.path = path
        self._pairs = JsonlPairLog(path / PAIRS)
        self._questions = JsonlQuestionLog(path / QUESTIONS)
        self._graduations = JsonlGraduationLog(path / GRADUATIONS)
        self._judgments = JsonlJudgmentLog(path / JUDGMENTS)
        self._preferences = JsonlPreferenceLog(path / PREFERENCES)

    @property
    def pairs(self) -> JsonlPairLog:
        """The voice's pairs, in `pairs.jsonl`."""
        return self._pairs

    @property
    def questions(self) -> JsonlQuestionLog:
        """The voice's questions and their answers, in `questions.jsonl`."""
        return self._questions

    @property
    def graduations(self) -> JsonlGraduationLog:
        """What became of the voice's candidates, in `graduations.jsonl`."""
        return self._graduations

    @property
    def judgments(self) -> JsonlJudgmentLog:
        """The model's verdicts on the voice's texts, in `judgments.jsonl`."""
        return self._judgments

    @property
    def preferences(self) -> JsonlPreferenceLog:
        """What the voice's edits given no reason show, in `preferences.jsonl`."""
        return self._preferences

    def load(self) -> Voice:
        """Read the voice, naming the file in any error."""
        if not self.path.is_dir():
            raise VoiceFormatError(f"no voice folder at {self.path}")
        name = self.path.resolve().name or "voice"
        return Voice(
            settings=self._read(SETTINGS, lambda text: parse_settings(text, default_name=name)),
            rules=self._read(RULES, parse_rules),
            essence=self._read(ESSENCE, parse_essence),
            examples=self._text(EXAMPLES),
        )

    def samples(self) -> list[Sample]:
        """The Markdown and text files in `samples/`, in order of name; hidden files left out.

        A suffix is matched in any case, and a byte order mark at the start of a file is dropped.
        """
        folder = self.path / SAMPLES
        if not folder.exists():
            return []
        if not folder.is_dir():
            raise VoiceFormatError(f"{SAMPLES}: not a folder")
        found = sorted(
            path
            for path in folder.iterdir()
            if path.suffix.lower() in SAMPLE_SUFFIXES
            and not path.name.startswith(".")
            and path.is_file()
        )
        return [
            Sample(path.name, self._text(f"{SAMPLES}/{path.name}").removeprefix("\ufeff"))
            for path in found
        ]

    def check_rules(self) -> None:
        """Refuse a `WritingStyle.md` that's read-only; one that isn't there can be made."""
        self._check_writable(RULES, (self.path / RULES).resolve())

    def save_rules(self, rules: Document[RuleData]) -> Document[RuleData]:
        """Write `WritingStyle.md`, and return the rules as saved for the next change."""
        text = rules.render()
        self._write(RULES, rules.source, text)
        return parse_rules(text)

    def save_essence(self, essence: Document[ClaimData]) -> Document[ClaimData]:
        """Write `Essence.md`, and return the essence as saved for the next change."""
        text = essence.render()
        self._write(ESSENCE, essence.source, text)
        return parse_essence(text)

    def written_rules(self) -> str | None:
        """`WritingStyle.md` as the system last saved it, or None if it never has."""
        return self._written(RULES)

    def written_essence(self) -> str | None:
        """`Essence.md` as the system last saved it, or None if it never has."""
        return self._written(ESSENCE)

    def _written(self, name: str) -> str | None:
        copy = f"{WRITTEN}/{name}"
        if not (self.path / copy).exists():
            return None
        return self._text(copy)

    def _keep_copy(self, name: str, text: str) -> None:
        folder = self.path / WRITTEN
        folder.mkdir(exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(dir=folder, prefix=f".{name}.", suffix=".tmp")
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(text.encode("utf-8"))
            temporary.replace(folder / name)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    def _text(self, name: str) -> str:
        path = self.path / name
        if not path.exists():
            return ""
        if not path.is_file():
            raise VoiceFormatError(f"{name}: not a file")
        try:
            return path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as error:
            raise VoiceFormatError(f"{name}: not valid UTF-8") from error
        except OSError as error:
            raise VoiceFormatError(f"{name}: can't be read: {error.strerror}") from error

    def _read[T](self, name: str, parse: Callable[[str], T]) -> T:
        text = self._text(name)
        try:
            return parse(text)
        except VoiceFormatError as error:
            raise VoiceFormatError(f"{name}: {error}") from error

    def _check_unchanged(self, name: str, source: str) -> None:
        if self._text(name) != source:
            raise VoiceFormatError(f"{name} changed since it was read; load the voice again first")

    def _check_writable(self, name: str, target: Path) -> None:
        if target.exists() and not os.access(target, os.W_OK):
            raise ReadOnlyError(f"{name} is read-only; the system leaves it alone")

    def _write(self, name: str, source: str, text: str) -> None:
        self._replace(name, source, text)
        self._keep_copy(name, text)

    def _replace(self, name: str, source: str, text: str) -> None:
        self._check_unchanged(name, source)
        if text == source:
            return
        target = (self.path / name).resolve()
        if not target.exists():
            with target.open("xb") as file:
                file.write(text.encode("utf-8"))
            return
        self._check_writable(name, target)
        mode = stat.S_IMODE(target.stat().st_mode)
        handle, temporary_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(handle, "wb") as file:
                file.write(text.encode("utf-8"))
            temporary.chmod(mode)
            self._check_unchanged(name, source)
            temporary.replace(target)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
