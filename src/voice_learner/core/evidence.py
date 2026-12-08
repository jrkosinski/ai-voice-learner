"""Evidence: how far the record bears out each rule code can check, counted again each time.

A rule code can check bans a word, a phrase or a pattern (`check`). The pairs the learner learns
from are checked on both sides. An edit, with text before and after, that takes out what the rule
bans counts for it; one that puts it in counts against it, and one edit can do both, once each. A
find is known by the banned entry that found it: another form of a word, or another match of a
pattern, is the same find. A paragraph the person added is their own writing, and so is each
paragraph of their samples, quotes left out: each one that breaks the rule counts in `own`. A
paragraph cut, and text left alone, count for nothing: a cut may be about what the paragraph said,
and text left alone says little.

An edit asked about, because it broke a rule, and answered counts as the answer says: against the
rule if the answer went against it, and for nothing on that rule otherwise. One edit, the same text
before and after, counts once however often it's recorded. A Markdown sample is read as Markdown,
and a text sample (`.txt`) as plain paragraphs between blank lines.

The counts come from the whole record every time, never added to one learn at a time: a rule edited,
a pair let in by an answer and a sample added are all counted the same way. A rule code can't check
keeps the counts it has, for the model to judge.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from voice_learner.core.checks import check
from voice_learner.core.documents import Document, Evidence, RuleData
from voice_learner.core.hunks import paragraphs
from voice_learner.core.pairs import Pair
from voice_learner.core.voice import Voice


@dataclass(frozen=True, slots=True)
class Sample:
    """A piece of the person's own writing: the name it's kept under, and its text."""

    name: str
    text: str

    def paragraphs(self) -> list[str]:
        """Its paragraphs, quotes left out: as Markdown, or as plain text for a `.txt`."""
        if not self.name.lower().endswith(".txt"):
            return paragraphs(self.text, quotes=False)
        found: list[str] = []
        for block in "\n".join(line.strip() for line in self.text.splitlines()).split("\n\n"):
            lines = [line for line in block.split("\n") if line]
            if lines and not all(line.startswith(">") for line in lines):
                found.append(" ".join(lines))
        return found


def count(
    voice: Voice,
    pairs: Iterable[Pair],
    samples: Iterable[Sample],
    *,
    decided: Mapping[tuple[str, str, str], bool],
) -> dict[str, Evidence]:
    """The evidence for each rule code can check, from the pairs and the person's samples.

    `decided` holds what the answers to questions about broken rules said, by the edit's before,
    its after and the rule: whether the answer went against the rule.
    """
    checked = [
        section.title
        for section in voice.rules.sections
        if any(entry.kind != "loose" for entry in section.data.banned)
    ]
    supporting: Counter[str] = Counter()
    against: Counter[str] = Counter()
    own: Counter[str] = Counter()
    seen: set[tuple[str, str]] = set()
    for pair in pairs:
        if (pair.before, pair.after) in seen or not pair.after:
            continue
        seen.add((pair.before, pair.after))
        before, after = _found(voice, pair.before), _found(voice, pair.after)
        taken_out = {rule for rule, _ in before - after}
        put_in = {rule for rule, _ in after - before}
        for rule in {rule for rule, _ in before + after}:
            verdict = decided.get((pair.before, pair.after, rule))
            if verdict is not None:
                against[rule] += verdict
            elif not pair.before:
                own[rule] += rule in put_in
            else:
                supporting[rule] += rule in taken_out
                against[rule] += rule in put_in
    for sample in samples:
        for paragraph in sample.paragraphs():
            own.update({rule for rule, _ in _found(voice, paragraph)})
    return {
        title: Evidence(supporting=supporting[title], against=against[title], own=own[title])
        for title in checked
    }


def with_counts(rules: Document[RuleData], counts: Mapping[str, Evidence]) -> Document[RuleData]:
    """The rules with these counts in their blocks; the same rules if none of them changed."""
    for title, evidence in counts.items():
        data = rules.section(title).data
        if data.evidence != evidence:
            rules = rules.with_data(title, replace(data, evidence=evidence))
    return rules


def _found(voice: Voice, text: str) -> Counter[tuple[str, int]]:
    """What `check` finds in the text, by rule and by the banned entry that found it."""
    return (
        Counter((finding.rule, finding.entry) for finding in check(voice, text))
        if text
        else Counter()
    )
