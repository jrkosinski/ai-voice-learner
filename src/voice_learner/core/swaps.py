"""Word swaps and cuts: the words a person takes out of drafts, counted by code across the record.

Each edit, a pair with text before and after, is aligned word by word into runs of words changed
(`runs`). A run holds a fact when a word changed is a number, code, a link, a task's box, or a name.
A name is a capitalized word that isn't a common one, in the middle of a sentence (after a colon
too); at a sentence's start, it's one the paragraph also has in the middle of a sentence, or one
swapped for another. A fact changed says nothing about the voice, and its run is left out.

For counting, the words line up as words alone: in any case, without the punctuation and dashes
around them, and a dash on its own isn't a word. A run of up to `LONGEST` words replaced by up to
`LONGEST` words is a swap, and one taken out with nothing in its place a cut; a longer change is a
rewrite, and isn't counted. A phrase of common words alone (the, of, it...) is never counted
taken out: swapping or cutting those is how a sentence is rebuilt.

A phrase counts once a learn, however many paragraphs take it out and in however many ways: a word
renamed across a document is one decision, and a habit shows across learns. A learn is the pairs
recorded at one time, through one channel, with one context and one reason. One edit, the same
text before and after, counts once however often the record holds it, in the earliest learn that
holds it; the counts come out the same whatever order the learns are read in. A learn puts a phrase
back when the person wrote it anywhere in it: in a run of words they put in, of any length, or in a
paragraph they added.

A phrase taken out in more learns than it was put back in, by the threshold or more, is a
candidate: a phrase the voice could ban, with what the person wrote in its place as the
alternatives, highest net first. A phrase a rule bans already, as the person wrote it, is a
candidate only for an alternative its rules lack that was written in that many learns itself. A
phrase a rule gives as what to write instead is no candidate: banning it would contradict the rule,
and a person who takes it out to put the banned word back is speaking against that ban.
Nothing is written: consolidation graduates candidates. With the voice's `count_swaps` off, no
phrase is one.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher

from voice_learner.core.checks import check
from voice_learner.core.pairs import Pair
from voice_learner.core.voice import Voice

# The most words a swap or a cut may change on a side; more is a rewrite.
LONGEST = 3

# A task list's box, ticked or not, split into words.
CHECKBOX = frozenset({"[", "]", "[x]", "[]"})
# Words that start sentences without being names, and that rebuilding a sentence cuts.
COMMON = frozenset(
    word
    for line in (
        "a an the this that these those it its we our us you your they their them he his him",
        "she her i my me and but or nor so yet for if when while as because since though",
        "although then than also in on at by to of from with without into onto over under after",
        "before about across around through each every all some any no not none most many much",
        "more less few one two first next last there here what which who whom whose why how",
        "where is are was were be been being have has had do does did will would can could",
        "should may might must",
    )
    for word in line.split()
)
PUNCTUATION = "\"'([{*_\u201c\u2018)]}.,;:!?\u201d\u2019"
# What's taken off a word before it's counted: its punctuation, and dashes.
TRIMMED = PUNCTUATION + "-\u2013\u2014"


@dataclass(frozen=True, slots=True)
class Run:
    """A run of words changed from one text to the next, and whether it holds a fact."""

    before: tuple[str, ...]
    after: tuple[str, ...]
    fact: bool


@dataclass(frozen=True, slots=True)
class Candidate:
    """A phrase taken out of drafts often enough that the voice could ban it.

    Each count is of learns. `taken_out` is how many took it out; `swapped_for` is what the person
    wrote in its place, in how many, most first; `cut` how many took it out with nothing in its
    place, and `put_back` how many it was written in. `rule` names the rule that bans it already,
    when one does: `swapped_for` then holds only the new alternatives, and `taken_out` counts those.
    `written` is the phrase as the person first wrote it, punctuation and all.
    """

    phrase: str
    taken_out: int
    swapped_for: tuple[tuple[str, int], ...]
    cut: int
    put_back: int
    rule: str | None
    written: str = ""

    @property
    def net(self) -> int:
        """How many learns took it out, less how many put it back."""
        return self.taken_out - self.put_back


def runs(before: str, after: str, *, words: bool = False) -> list[Run]:
    """The runs of words changed from one text to the next, in order.

    With `words`, the texts line up as words alone: in any case, without the punctuation and dashes
    around them, a token that's only those dropped. A run holds its words as written either way.
    """
    old, new = before.split(), after.split()
    if words:
        old, new = [word for word in old if _bare(word)], [word for word in new if _bare(word)]
    named = _named(old) | _named(new)
    found: list[Run] = []
    keys = ([_bare(word) for word in old], [_bare(word) for word in new]) if words else (old, new)
    matcher = SequenceMatcher(None, *keys, autojunk=False)
    for kind, i1, i2, j1, j2 in matcher.get_opcodes():
        if kind != "equal":
            fact = _fact(old, range(i1, i2), named) or _fact(new, range(j1, j2), named)
            fact = fact or _swapped_names(old[i1:i2], new[j1:j2])
            found.append(Run(tuple(old[i1:i2]), tuple(new[j1:j2]), fact))
    return found


def candidates(voice: Voice, pairs: Iterable[Pair], *, threshold: int) -> list[Candidate]:
    """The phrases taken out often enough to ban, highest net first, from the pairs.

    None, with the voice's `count_swaps` off.
    """
    if not voice.settings.count_swaps:
        return []
    tally = _tally(pairs)
    instead = _instead(voice)
    found: list[Candidate] = []
    for phrase in (phrase for phrase, count in tally.taken.items() if count >= threshold):
        written = tally.written_as[phrase]
        rule, known = _banned(voice, written, phrase)
        swapped = tally.swapped.get(phrase, Counter())
        alternatives = sorted(swapped.items(), key=lambda item: (-item[1], item[0]))
        if rule is not None:
            fresh = tuple(
                (alt, n) for alt, n in alternatives if alt not in known and n >= threshold
            )
            if fresh:
                taken = sum(n for _, n in fresh)
                found.append(Candidate(phrase, taken, fresh, 0, 0, rule, written))
            continue
        if phrase in instead:
            continue
        words = tuple(phrase.split())
        back = sum(any(holds(text, words) for text in learn.written) for learn in tally.learns)
        candidate = Candidate(
            phrase, tally.taken[phrase], tuple(alternatives), tally.cut[phrase], back, None, written
        )
        if candidate.net >= threshold:
            found.append(candidate)
    return sorted(found, key=lambda candidate: (-candidate.net, candidate.phrase))


def taken_out(pairs: Iterable[Pair]) -> Counter[str]:
    """How many learns took each phrase out, every phrase, whatever the threshold."""
    return _tally(pairs).taken


@dataclass(slots=True)
class _Tally:
    learns: list[_Learn]
    taken: Counter[str]
    swapped: dict[str, Counter[str]]
    cut: Counter[str]
    written_as: dict[str, str]


def _tally(pairs: Iterable[Pair]) -> _Tally:
    """The learns, and what each phrase was taken out for, in how many, as first written."""
    learns: list[_Learn] = []
    written_as: dict[str, str] = {}
    for pairs_of in by_learn(pair for pair in pairs if pair.after):
        learn = _Learn()
        learns.append(learn)
        for pair in pairs_of:
            if not pair.before:
                learn.written.append(_words(pair.after.split()))
                continue
            for run in runs(pair.before, pair.after, words=True):
                if run.after:
                    learn.written.append(_words(run.after))
                old, new = _phrase(run.before), _phrase(run.after)
                if run.fact or len(run.before) > LONGEST or len(run.after) > LONGEST:
                    continue
                if old and old != new and not set(old.split()) <= COMMON:
                    learn.taken.setdefault(old, set()).add(new)
                    written_as.setdefault(old, " ".join(run.before))
    taken: Counter[str] = Counter()
    swapped: dict[str, Counter[str]] = {}
    cut: Counter[str] = Counter()
    for learn in learns:
        for old, news in learn.taken.items():
            taken[old] += 1
            for new in news:
                if new:
                    swapped.setdefault(old, Counter())[new] += 1
                else:
                    cut[old] += 1
    return _Tally(learns, taken, swapped, cut, written_as)


def by_learn(pairs: Iterable[Pair]) -> list[list[Pair]]:
    """The pairs a learn at a time, the earliest learn first.

    A learn is the pairs recorded at one time, through one channel, with one context and one
    reason. One edit, the same text before and after, is in the earliest learn that holds it alone.
    """
    learns: dict[tuple[object, ...], list[Pair]] = {}
    seen: set[tuple[str, str]] = set()
    for pair in sorted(pairs, key=_order):
        if (pair.before, pair.after) not in seen:
            seen.add((pair.before, pair.after))
            key = (pair.recorded_at, pair.channel, pair.reason, *sorted(pair.context.items()))
            learns.setdefault(key, []).append(pair)
    return list(learns.values())


def _order(pair: Pair) -> tuple[datetime, str, str, str]:
    """Where a pair's learn falls in the record read in time order, the rest of it breaking ties.

    Within a learn the record's own order stands: the order of the document it was learned from.
    """
    reason = pair.reason
    why = "" if reason is None else repr((reason.text, sorted(reason.tags)))
    return (pair.recorded_at, pair.channel.value, why, repr(sorted(pair.context.items())))


@dataclass(slots=True)
class _Learn:
    """What one learn took out, each phrase with what replaced it, and what the person wrote."""

    taken: dict[str, set[str]] = field(default_factory=dict)
    written: list[tuple[str, ...]] = field(default_factory=list)


def holds(text: tuple[str, ...], words: tuple[str, ...]) -> bool:
    """Whether the words come one after another somewhere in the text."""
    size = len(words)
    return any(text[start : start + size] == words for start in range(len(text) - size + 1))


def _banned(voice: Voice, written: str, phrase: str) -> tuple[str | None, set[str]]:
    """The rule that bans the phrase as written, whole, and what its rules give in its place."""
    rule: str | None = None
    known: set[str] = set()
    for finding in check(voice, written):
        if _phrase(finding.found.split()) == phrase:
            rule = rule or finding.rule
            known |= {_phrase(alternative.split()) for alternative in finding.alternatives}
    return rule, known


def _instead(voice: Voice) -> set[str]:
    """What the rules say to write in place of what they ban, as phrases are counted."""
    return {
        _phrase(alternative.split())
        for section in voice.rules.sections
        for entry in section.data.banned
        for alternative in entry.alternatives
    }


def bare_words(text: str) -> tuple[str, ...]:
    """A text's words as they're compared: in any case, without punctuation, dashes left out."""
    return _words(text.split())


def _words(words: Sequence[str]) -> tuple[str, ...]:
    """Words as they're compared: bare, and a dash alone left out."""
    return tuple(bare for word in words if (bare := _bare(word)))


def _phrase(words: Sequence[str]) -> str:
    """Words as one phrase to count: in any case, the punctuation and dashes around each gone."""
    return " ".join(_words(words))


def _bare(word: str) -> str:
    """A word in any case, the punctuation and dashes around it gone."""
    return word.strip(TRIMMED).casefold()


def _fact(words: Sequence[str], changed: range, named: set[str]) -> bool:
    """Whether a changed word holds a fact: a number, code, a link, a task's box, or a name."""
    for index in changed:
        word = words[index]
        if any(character.isdigit() for character in word) or "`" in word:
            return True
        if "://" in word or "](" in word or word.lower() in CHECKBOX:
            return True
        if _name_like(word) and (not _starts(words, index) or _core(word) in named):
            return True
    return False


def _swapped_names(old: Sequence[str], new: Sequence[str]) -> bool:
    """Whether one name-like word was swapped for another."""
    return len(old) == len(new) == 1 and _name_like(old[0]) and _name_like(new[0])


def _named(words: Sequence[str]) -> set[str]:
    """The name-like words the paragraph has in the middle of a sentence."""
    return {
        _core(word)
        for index, word in enumerate(words)
        if _name_like(word) and not _starts(words, index)
    }


def _name_like(word: str) -> bool:
    core = _core(word)
    common = core.lower() in COMMON or core.startswith("I'")
    return core[:1].isupper() and not common


def _core(word: str) -> str:
    return word.strip(PUNCTUATION)


def _starts(words: Sequence[str], index: int) -> bool:
    """Whether the word starts a sentence: first, or after a full stop, a question or a bang."""
    if index == 0:
        return True
    return words[index - 1].rstrip("\"')]*_\u201d\u2019").endswith((".", "!", "?"))
