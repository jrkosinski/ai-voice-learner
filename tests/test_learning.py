"""Learning: a person's edits recorded as pairs, from a drafted file or from two texts."""

import json
import os
from collections.abc import Iterable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from fakes import FakeModel, FakeVoiceStore, FakeWorkspace, MemoryLog, judging, verdicts
from voice_learner.adapters.voice_folder import VoiceFolder
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.baselines import Baseline, Kind
from voice_learner.core.documents import (
    Banned,
    ClaimData,
    Document,
    Evidence,
    VoiceFormatError,
    parse_essence,
    parse_rules,
)
from voice_learner.core.evidence import Sample
from voice_learner.core.graduation import LEARNED, Graduation, Outcome
from voice_learner.core.judging import Judgment, JudgmentFormatError
from voice_learner.core.learning import (
    LearningError,
    answer_question,
    consolidate,
    learn_from_file,
    learn_from_texts,
    learnable,
    recount,
)
from voice_learner.core.pairs import Channel, Pair, PairFormatError, Reason
from voice_learner.core.questions import Answer, Question
from voice_learner.core.reasons import Reading
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import draft_into
from voice_learner.ports.model import Completion, ModelUnavailableError, Usage

WHEN = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
LATER = datetime(2026, 12, 8, 9, 30, tzinfo=UTC)
DRAFT = "## Status\n\nThe team will genuinely ship it in March.\n\nIt reports weekly.\n"


def drafted(text: str = DRAFT) -> FakeWorkspace:
    baseline = Baseline(Kind.DRAFT, "mine", "claude-x", WHEN, "a status", DRAFT)
    return FakeWorkspace(files={"a.md": text}, baselines={"a.md": baseline})


def test_each_changed_paragraph_of_a_drafted_file_is_a_pair_with_where_it_came_from() -> None:
    edited = DRAFT.replace("will genuinely ship", "ships").replace("It reports weekly.\n", "")
    store = FakeVoiceStore()
    learned = learn_from_file("a.md", workspace=drafted(edited), store=store, now=LATER)
    assert [(pair.before, pair.after) for pair in store.pairs.items] == [
        ("The team will genuinely ship it in March.", "The team ships it in March."),
        ("It reports weekly.", ""),
    ]
    pair = store.pairs.items[0]
    assert (pair.channel, pair.recorded_at) == (Channel.FILE_EDIT, LATER)
    assert pair.context == {
        "document": "a.md",
        "kind": "draft",
        "voice": "mine",
        "model": "claude-x",
        "before_by": "model",
    }
    assert (len(learned.pairs), learned.added) == (2, 2)


def test_a_reason_goes_with_every_pair_of_the_learn() -> None:
    edited = DRAFT.replace("will genuinely ship", "ships").replace("weekly", "each week")
    store = FakeVoiceStore()
    reason = Reason(text="cut the filler", tags=frozenset({"length"}))
    learn_from_file("a.md", workspace=drafted(edited), store=store, now=LATER, reason=reason)
    assert {pair.reason for pair in store.pairs.items} == {reason}


def test_the_baseline_moves_on_and_the_next_learn_records_only_what_changed_since() -> None:
    workspace = drafted(DRAFT.replace("will genuinely ship", "ships"))
    store = FakeVoiceStore()
    learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    baseline = workspace.baselines["a.md"]
    assert baseline.text == workspace.files["a.md"]
    assert (baseline.kind, baseline.model, baseline.created_at) == (Kind.DRAFT, "claude-x", WHEN)
    workspace.files["a.md"] = workspace.files["a.md"].replace("weekly", "each week")
    learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert [(pair.before, pair.after) for pair in store.pairs.items][1:] == [
        ("It reports weekly.", "It reports each week.")
    ]


def test_a_file_unchanged_since_its_baseline_records_nothing_and_writes_nothing() -> None:
    workspace = drafted()
    store = FakeVoiceStore()
    learned = learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert (learned.pairs, learned.added, store.pairs.items) == ((), 0, [])
    assert workspace.baselines["a.md"].text == DRAFT


def test_a_file_the_tool_never_wrote_has_nothing_to_learn_from() -> None:
    with pytest.raises(LearningError, match="no baseline"):
        learn_from_file(
            "a.md", workspace=FakeWorkspace(files={"a.md": "x"}), store=FakeVoiceStore(), now=WHEN
        )


def test_a_file_that_cant_be_read_or_written_is_a_learning_error() -> None:
    workspace = drafted(DRAFT.replace("weekly", "each week"))
    workspace.read_only.add("a.md")
    with pytest.raises(LearningError, match="read-only"):
        learn_from_file("a.md", workspace=workspace, store=FakeVoiceStore(), now=LATER)


def test_a_learn_needs_a_time_with_a_zone() -> None:
    with pytest.raises(LearningError, match="time zone"):
        learn_from_file(
            "a.md", workspace=drafted(), store=FakeVoiceStore(), now=datetime(2026, 12, 7)
        )


def test_two_texts_give_before_and_after_pairs_with_their_context() -> None:
    store = FakeVoiceStore()
    learned = learn_from_texts(
        "We will genuinely ship.\n",
        "We ship.\n",
        store=store,
        now=WHEN,
        context={"before": "a.md", "after": "b.md"},
    )
    assert [(pair.before, pair.after, pair.channel) for pair in store.pairs.items] == [
        ("We will genuinely ship.", "We ship.", Channel.BEFORE_AFTER)
    ]
    assert store.pairs.items[0].context == {"before": "a.md", "after": "b.md"}
    assert learned.added == 1
    assert learn_from_texts("Same.\n", "Same.\n", store=store, now=WHEN).pairs == ()


def test_an_empty_list_item_taken_out_learns_nothing() -> None:
    store = FakeVoiceStore()
    assert learn_from_texts("Intro.\n\n1. \n", "Intro.\n", store=store, now=WHEN).pairs == ()


def test_a_draft_edited_on_disk_is_learned_into_the_voices_pair_file(tmp_path: Path) -> None:
    voice = Voice(Settings(name="mine", cut_pass=False), parse_rules(""), parse_essence(""), "")
    workspace = FolderWorkspace(tmp_path / "work")
    draft_into(
        "notes/update.md",
        "a status",
        voice=voice,
        model=FakeModel(answers=["The rollout will genuinely finish in March."]),
        workspace=workspace,
        now=WHEN,
    )
    document = tmp_path / "work" / "notes" / "update.md"
    document.write_text("The rollout finishes in March.\n", encoding="utf-8")
    (tmp_path / "voice").mkdir()
    store = VoiceFolder(tmp_path / "voice")
    learn_from_file("notes/update.md", workspace=workspace, store=store, now=LATER)
    assert [(pair.before, pair.after) for pair in store.pairs.read()] == [
        ("The rollout will genuinely finish in March.", "The rollout finishes in March.")
    ]
    baseline = workspace.baseline("notes/update.md")
    assert baseline is not None
    assert baseline.text == "The rollout finishes in March.\n"
    assert document.read_text(encoding="utf-8") == "The rollout finishes in March.\n"


def test_a_file_saved_during_the_learn_keeps_the_text_learned_as_its_baseline() -> None:
    class Busy(FakeWorkspace):
        def read(self, document: str) -> str:
            """Read the document, then save another edit to it, as the person might."""
            text = super().read(document)
            self.files[document] = text + "\nAnother edit.\n"
            return text

    edited = DRAFT.replace("weekly", "each week")
    workspace = Busy(files={"a.md": edited}, baselines=drafted().baselines)
    store = FakeVoiceStore()
    learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert workspace.baselines["a.md"].text == edited
    learn_from_file(
        "a.md",
        workspace=FakeWorkspace(files=workspace.files, baselines=workspace.baselines),
        store=store,
        now=LATER,
    )
    assert [(pair.before, pair.after) for pair in store.pairs.items] == [
        ("It reports weekly.", "It reports each week."),
        ("", "Another edit."),
    ]


def test_a_learn_leaves_the_document_itself_alone(tmp_path: Path) -> None:
    voice = Voice(Settings(name="mine", cut_pass=False), parse_rules(""), parse_essence(""), "")
    workspace = FolderWorkspace(tmp_path)
    model = FakeModel(answers=["The rollout will genuinely finish."])
    draft_into("a.md", "x", voice=voice, model=model, workspace=workspace, now=WHEN)
    document = tmp_path / "a.md"
    document.write_text("The rollout finishes.\n", encoding="utf-8")
    os.link(document, tmp_path / "linked.md")
    inode = document.stat().st_ino
    learn_from_file("a.md", workspace=workspace, store=FakeVoiceStore(), now=LATER)
    assert (document.stat().st_ino, document.stat().st_nlink) == (inode, 2)


def test_pairs_say_whether_the_before_was_the_models_or_the_persons() -> None:
    workspace = drafted(DRAFT.replace("weekly", "each week"))
    store = FakeVoiceStore()
    learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert workspace.baselines["a.md"].learned_at == LATER
    workspace.files["a.md"] = workspace.files["a.md"].replace("will genuinely ship", "ships")
    learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert [pair.context["before_by"] for pair in store.pairs.items] == ["model", "person"]


def test_a_document_is_named_the_same_however_its_path_is_spelled() -> None:
    store = FakeVoiceStore()
    learn_from_file(
        "./notes/../a.md",
        workspace=drafted(DRAFT.replace("weekly", "each week")),
        store=store,
        now=LATER,
    )
    assert store.pairs.items[0].context["document"] == "a.md"


def test_a_baseline_that_cant_be_written_says_the_pairs_are_recorded() -> None:
    class Full(FakeWorkspace):
        def keep_baseline(self, document: str, baseline: Baseline) -> None:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", f".voice/{document}.{baseline.voice}")

    workspace = Full(
        files={"a.md": DRAFT.replace("weekly", "each week")}, baselines=drafted().baselines
    )
    store = FakeVoiceStore()
    with pytest.raises(LearningError, match=r"pairs are recorded.*No space left"):
        learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert len(store.pairs.items) == 1


def test_a_pair_log_that_cant_be_written_is_a_learning_error() -> None:
    class Broken(MemoryLog[Pair]):
        def append(self, items: object) -> int:
            """Fail as a read-only voice folder would, after looking at what it was given."""
            raise PermissionError(13, "Permission denied", f"pairs.jsonl ({len(list(items))})")  # type: ignore[call-overload]

    with pytest.raises(LearningError, match="Permission denied"):
        learn_from_file(
            "a.md",
            workspace=drafted(DRAFT.replace("weekly", "each week")),
            store=FakeVoiceStore(pairs=Broken()),
            now=LATER,
        )


# Reasons and questions.

BANNED = '## 1. Banned Words\n\n```voice\n[[banned]]\nword = "genuinely"\n```\n'
EDITED = DRAFT.replace("will genuinely ship", "ships").replace("weekly", "each week")


def reply(**data: object) -> FakeModel:
    """A model that reads the reason as scripted, then judges whatever it's asked as fine."""
    scripted = [json.dumps(data)]
    return FakeModel(
        answers=lambda _system, prompt: scripted.pop(0) if scripted else verdicts(prompt)
    )


def held(store: FakeVoiceStore) -> list[Pair]:
    """The pairs recorded that the learner can't learn from."""
    kept = learnable(store.pairs.read(), store.questions.read())
    return [pair for pair in store.pairs.read() if pair not in kept]


@pytest.mark.parametrize("tag", ["this-once", "fact"])
def test_a_one_off_is_recorded_and_kept_from_the_learner(tag: str) -> None:
    store = FakeVoiceStore()
    reason = Reason(tags=frozenset({tag}))
    learned = learn_from_file(
        "a.md", workspace=drafted(EDITED), store=store, now=LATER, reason=reason
    )
    assert learned.read_as is Reading.ONE_OFF
    assert len(store.pairs.items) == 2
    assert held(store) == store.pairs.items
    assert all("read_as" not in pair.context for pair in store.pairs.items)


def test_words_read_as_a_one_off_mark_each_pair_so() -> None:
    store = FakeVoiceStore()
    learn_from_file(
        "a.md",
        workspace=drafted(EDITED),
        store=store,
        now=LATER,
        reason=Reason(text="the client asked, this time"),
        model=reply(reading="one-off"),
    )
    assert {pair.context["read_as"] for pair in store.pairs.items} == {"one-off"}
    assert held(store) == store.pairs.items


def test_a_stated_rule_is_added_to_the_voice_and_its_pairs_are_learned_from() -> None:
    store = FakeVoiceStore()
    model = reply(reading="rule", title="Plain Verbs", rule="Say what happens.")
    learned = learn_from_file(
        "a.md",
        workspace=drafted(EDITED),
        store=store,
        now=LATER,
        reason=Reason(text="always plain verbs"),
        model=model,
    )
    assert (learned.read_as, learned.rule, learned.rule_added) == (
        Reading.RULE,
        "Plain Verbs",
        True,
    )
    assert (
        "Say what happens.\n\nStated 2026-12-08." in store.voice.rules.section("Plain Verbs").text
    )
    assert {pair.context["read_as"] for pair in store.pairs.items} == {"rule"}
    assert held(store) == []


def test_a_rule_the_voice_has_already_isnt_added_again() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts(
        "It is genuinely done.\n",
        "It is done.\n",
        store=store,
        now=WHEN,
        reason=Reason(text="never genuinely"),
        model=reply(reading="rule", title="Banned Words", rule="No genuinely."),
    )
    assert (learned.rule, learned.rule_added) == ("Banned Words", False)
    assert [section.title for section in store.voice.rules.sections] == ["Banned Words"]
    assert store.voice.rules.section("Banned Words").data.banned == (Banned(words=("genuinely",)),)


def test_an_unclear_reason_asks_and_holds_its_pairs_back_until_answered() -> None:
    store = FakeVoiceStore()
    learned = learn_from_file(
        "a.md",
        workspace=drafted(EDITED),
        store=store,
        now=LATER,
        reason=Reason(text="the board likes it"),
        model=reply(reading="unclear", question="For the board only, or always?"),
    )
    (question,) = learned.questions
    assert store.questions.items == [question]
    assert question.text == "For the board only, or always?"
    assert question.pairs == tuple(pair.id for pair in store.pairs.items)
    assert held(store) == store.pairs.items
    answer_question(question.id, Reason(tags=frozenset({"tone"})), store=store, now=LATER)
    assert held(store) == []


def test_a_reason_that_cant_be_read_records_nothing_and_moves_nothing() -> None:
    class Down:
        def complete(self, **_kwargs: str) -> Completion:
            raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=9))

    store, workspace = FakeVoiceStore(), drafted(EDITED)
    with pytest.raises(LearningError, match=r"overloaded.*nothing was recorded") as raised:
        learn_from_file(
            "a.md",
            workspace=workspace,
            store=store,
            now=LATER,
            reason=Reason(text="x"),
            model=Down(),
        )
    assert raised.value.usage == Usage(input_tokens=9)
    assert store.pairs.items == []
    assert workspace.baselines["a.md"].text == DRAFT


def test_a_rule_that_cant_be_saved_records_nothing() -> None:
    store = FakeVoiceStore(fail_save=PermissionError(13, "Permission denied", "WritingStyle.md"))
    workspace = drafted(EDITED)
    message = r"Plain Verbs.*Permission denied.*edits weren't recorded"
    with pytest.raises(LearningError, match=message):
        learn_from_file(
            "a.md",
            workspace=workspace,
            store=store,
            now=LATER,
            reason=Reason(text="always"),
            model=reply(reading="rule", title="Plain Verbs", rule="Say it."),
        )
    assert store.pairs.items == []
    assert workspace.baselines["a.md"].text == DRAFT


def test_pairs_that_cant_be_recorded_after_a_rule_say_the_rule_is_saved() -> None:
    class Broken(MemoryLog[Pair]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "pairs.jsonl")

    store = FakeVoiceStore(pairs=Broken())
    with pytest.raises(LearningError, match=r"'Plain Verbs' is saved.*No space left"):
        learn_from_texts(
            "We leverage it.\n",
            "We use it.\n",
            store=store,
            now=WHEN,
            reason=Reason(text="always plain verbs"),
            model=reply(reading="rule", title="Plain Verbs", rule="Say what happens."),
        )
    assert "Plain Verbs" in store.voice.rules.render()


def test_an_edit_that_breaks_a_rule_with_no_reason_asks_about_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts(
        "We ship it.\n\nIt reports weekly.\n",
        "We genuinely ship it.\n\nIt reports each week.\n",
        store=store,
        now=WHEN,
    )
    (question,) = learned.questions
    assert question.rule == "Banned Words"
    assert '"genuinely"' in question.text
    assert question.pairs == (store.pairs.items[0].id,)
    assert held(store) == [store.pairs.items[0]]


def test_an_edit_that_breaks_a_rule_with_a_reason_asks_nothing() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts(
        "We ship it.\n",
        "We genuinely ship it.\n",
        store=store,
        now=WHEN,
        reason=Reason(tags=frozenset({"tone"})),
    )
    assert (learned.questions, store.questions.items, held(store)) == ((), [], [])


def test_with_the_question_switched_off_an_edit_that_breaks_a_rule_is_learned_at_once() -> None:
    store = settled(ask_broken_rules=False)
    learned = learn_from_texts("We ship it.\n", "We genuinely ship it.\n", store=store, now=WHEN)
    assert (learned.questions, store.questions.items, held(store)) == ((), [], [])
    assert evidence(store) == Evidence(against=1)


def test_switching_the_question_off_leaves_the_edits_asked_about_waiting() -> None:
    store = settled()
    learn_from_texts("We ship it.\n", "We genuinely ship it.\n", store=store, now=WHEN)
    store.voice = replace(store.voice, settings=Settings(name="mine", ask_broken_rules=False))
    recount(store, now=LATER)
    assert held(store) == store.pairs.items
    assert evidence(store) == Evidence()


@pytest.mark.parametrize("reason", [None, Reason(text="the board likes it")])
def test_questions_that_cant_be_kept_record_nothing(reason: Reason | None) -> None:
    class Broken(MemoryLog[Question | Answer]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "questions.jsonl")

    class Counted:
        def complete(self, **_kwargs: str) -> Completion:
            text = json.dumps({"reading": "unclear", "question": "Board only?"})
            return Completion(text, Usage(input_tokens=7), "m")

    store = FakeVoiceStore(voice=voice_with(BANNED), questions=Broken())
    with pytest.raises(LearningError, match=r"No space left.*nothing was recorded") as raised:
        learn_from_texts(
            "We ship.\n",
            "We genuinely ship.\n",
            store=store,
            now=WHEN,
            reason=reason,
            model=Counted(),
        )
    assert store.pairs.items == []
    assert raised.value.usage == (Usage(input_tokens=7) if reason else Usage())


class Unreadable(FakeVoiceStore):
    """A voice store whose voice can't be read."""

    def load(self) -> Voice:
        """Fail as a broken WritingStyle.md would."""
        raise VoiceFormatError("WritingStyle.md: a voice block is never closed")


def test_a_voice_that_cant_be_read_records_the_edits_unchecked() -> None:
    store = Unreadable()
    learned = learn_from_texts("We ship it.\n", "We ship it now.\n", store=store, now=WHEN)
    assert learned.unchecked is not None
    assert "never closed" in learned.unchecked
    assert len(store.pairs.items) == 1
    tagged = learn_from_texts(
        "C.\n", "D.\n", store=store, now=WHEN, reason=Reason(text="x"), model=None
    )
    assert (tagged.read_as, tagged.unchecked) == (Reading.NOTE, None)


def test_a_voice_that_cant_be_read_stops_a_reason_that_needs_it() -> None:
    store = Unreadable()
    with pytest.raises(LearningError, match=r"never closed.*nothing was recorded"):
        learn_from_texts(
            "A.\n", "B.\n", store=store, now=WHEN, reason=Reason(text="x"), model=FakeModel()
        )
    assert store.pairs.items == []


def test_edits_into_a_voice_folder_not_made_yet_are_recorded(tmp_path: Path) -> None:
    store = VoiceFolder(tmp_path / "new-voice")
    learned = learn_from_texts("We ship it.\n", "We ship it now.\n", store=store, now=WHEN)
    assert learned.unchecked is not None
    assert len(store.pairs.read()) == 1


def test_a_retry_asks_the_same_pairs_no_second_question() -> None:
    store = FakeVoiceStore()
    for wording in ("Board only, or always?", "Is this just for the board?"):
        learned = learn_from_texts(
            "Revenue rose.\n",
            "Revenue rose 4%.\n",
            store=store,
            now=WHEN,
            reason=Reason(text="the board likes it"),
            model=reply(reading="unclear", question=wording),
        )
        assert learned.questions[0].text == "Board only, or always?"
    assert len(store.questions.items) == 1


def test_a_baseline_that_cant_move_after_a_reading_reports_its_usage() -> None:
    class Full(FakeWorkspace):
        def keep_baseline(self, document: str, _baseline: Baseline) -> None:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", document)

    class Counted:
        def complete(self, **_kwargs: str) -> Completion:
            return Completion(json.dumps({"reading": "note"}), Usage(input_tokens=5), "m")

    workspace = Full(files={"a.md": EDITED}, baselines=drafted().baselines)
    with pytest.raises(LearningError, match="baseline") as raised:
        learn_from_file(
            "a.md",
            workspace=workspace,
            store=FakeVoiceStore(),
            now=LATER,
            reason=Reason(text="x"),
            model=Counted(),
        )
    assert raised.value.usage == Usage(input_tokens=5)


def test_pairs_asked_about_again_after_an_answer_get_a_new_question() -> None:
    store = FakeVoiceStore()

    def learn(question: str) -> Question:
        return learn_from_texts(
            "Revenue rose.\n",
            "Revenue rose 4%.\n",
            store=store,
            now=WHEN,
            reason=Reason(text="the board likes it"),
            model=reply(reading="unclear", question=question),
        ).questions[0]

    first = learn("Board only?")
    answer_question(first.id, Reason(tags=frozenset({"tone"})), store=store, now=LATER)
    assert learn("Still board only?").text == "Still board only?"


def test_questions_that_cant_be_read_stop_an_unclear_reason() -> None:
    class Unasked(MemoryLog[Question | Answer]):
        def read(self) -> list[Question | Answer]:
            """Fail as a questions.jsonl with a bad line would."""
            raise ValueError("questions.jsonl, line 2: not valid JSON")

    store = FakeVoiceStore(questions=Unasked())
    with pytest.raises(LearningError, match=r"line 2.*nothing was recorded"):
        learn_from_texts(
            "Revenue rose.\n",
            "Revenue rose 4%.\n",
            store=store,
            now=WHEN,
            reason=Reason(text="the board likes it"),
            model=reply(reading="unclear", question="Board only?"),
        )
    assert store.pairs.items == []


def test_an_answer_that_needs_an_unreadable_voice_is_refused() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    broken = Unreadable(pairs=store.pairs, questions=store.questions)
    with pytest.raises(LearningError, match="never closed"):
        answer_question(
            question.id, Reason(text="x"), store=broken, now=LATER, model=reply(reading="note")
        )


def test_an_answer_that_says_the_rule_is_wrong_counts_against_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    answered = answer_question(
        question.id,
        Reason(text="genuinely is fine here"),
        store=store,
        now=LATER,
        model=reply(reading="against"),
    )
    assert (answered.answer.read_as, answered.rule) == (Reading.AGAINST, "Banned Words")
    assert store.voice.rules.section("Banned Words").data.evidence.against == 1
    assert held(store) == []


def test_with_the_bans_uncounted_an_answer_that_the_rule_is_wrong_still_counts() -> None:
    store = settled(count_bans=False)
    question = asked(store)
    answer_question(
        question.id,
        Reason(text="genuinely is fine here"),
        store=store,
        now=LATER,
        model=reply(reading="against"),
    )
    assert evidence(store) == Evidence(against=1)


def asked(store: FakeVoiceStore) -> Question:
    learned = learn_from_texts("We ship.\n", "We genuinely ship.\n", store=store, now=WHEN)
    return learned.questions[0]


def test_an_answer_that_says_this_once_keeps_the_pair_from_the_learner() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    answered = answer_question(
        question.id,
        Reason(text="the client's own word"),
        store=store,
        now=LATER,
        model=reply(reading="one-off"),
    )
    assert answered.answer == Answer(
        question.id, Reason(text="the client's own word"), LATER, Reading.ONE_OFF
    )
    assert store.questions.items == [question, answered.answer]
    assert held(store) == store.pairs.items


def test_an_answer_that_states_a_rule_adds_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    model = reply(reading="rule", title="Genuinely in Quotes", rule="Fine in a quote.")
    answered = answer_question(
        question.id, Reason(text="fine when quoting"), store=store, now=LATER, model=model
    )
    assert (answered.rule, answered.rule_added) == ("Genuinely in Quotes", True)
    assert "Fine in a quote." in store.voice.rules.section("Genuinely in Quotes").text
    assert question.text in model.calls[0][1]
    assert held(store) == []


def test_only_an_open_question_takes_an_answer() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    with pytest.raises(LearningError, match="no question"):
        answer_question("0" * 16, Reason(text="x"), store=store, now=LATER)
    answer_question(question.id, Reason(text="x"), store=store, now=LATER)
    with pytest.raises(LearningError, match="answered already"):
        answer_question(question.id, Reason(text="y"), store=store, now=LATER)


def test_an_answer_that_cant_be_read_records_nothing() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    with pytest.raises(LearningError, match=r"JSON.*nothing was recorded"):
        answer_question(
            question.id,
            Reason(text="x"),
            store=store,
            now=LATER,
            model=FakeModel(answers=["not json"]),
        )
    assert store.questions.items == [question]


def test_an_answer_needs_a_time_with_a_zone() -> None:
    with pytest.raises(LearningError, match="time zone"):
        answer_question("q", Reason(text="x"), store=FakeVoiceStore(), now=datetime(2026, 12, 7))


def test_a_stated_rule_and_a_question_land_in_the_voice_folder(tmp_path: Path) -> None:
    folder = tmp_path / "voice"
    folder.mkdir()
    (folder / "WritingStyle.md").write_text("# Style\n\n" + BANNED, encoding="utf-8")
    store = VoiceFolder(folder)
    learn_from_texts(
        "It reports weekly.\n",
        "It reports each week.\n",
        store=store,
        now=WHEN,
        reason=Reason(text="always spell it out"),
        model=reply(reading="rule", title="Spell It Out", rule="Spell the period out."),
    )
    text = (folder / "WritingStyle.md").read_text(encoding="utf-8")
    assert text.endswith("## 2. Spell It Out\n\nSpell the period out.\n\nStated 2026-12-07.\n")
    learn_from_texts("We ship.\n", "We genuinely ship.\n", store=store, now=WHEN)
    (question,) = store.questions.read()
    assert isinstance(question, Question)
    assert (folder / "questions.jsonl").exists()


def test_a_pair_that_breaks_one_rule_twice_asks_once() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts(
        "We ship.\n", "We genuinely, genuinely ship.\n", store=store, now=WHEN
    )
    assert len(learned.questions) == 1


def test_an_answer_that_cant_be_kept_is_a_learning_error() -> None:
    class Full(MemoryLog[Question | Answer]):
        def append(self, items: Iterable[Question | Answer]) -> int:
            """Keep questions, and fail on an answer as a full disk would."""
            entries = list(items)
            if any(isinstance(entry, Answer) for entry in entries):
                raise OSError(28, "No space left on device", "questions.jsonl")
            return super().append(entries)

    store = FakeVoiceStore(voice=voice_with(BANNED), questions=Full())
    question = asked(store)
    with pytest.raises(LearningError, match="No space left"):
        answer_question(question.id, Reason(text="x"), store=store, now=LATER)
    model = reply(reading="rule", title="Quotes Are Fine", rule="Quote freely.")
    with pytest.raises(LearningError, match=r"'Quotes Are Fine' is saved.*No space left"):
        answer_question(question.id, Reason(text="always"), store=store, now=LATER, model=model)


@pytest.mark.parametrize("log", ["pairs", "questions"])
def test_records_that_cant_be_read_stop_an_answer(log: str) -> None:
    class Unreadable(MemoryLog[Pair]):
        def read(self) -> list[Pair]:
            """Fail as a pairs.jsonl with a bad line would."""
            raise PairFormatError("pairs.jsonl, line 3: not valid JSON")

    class Unasked(MemoryLog[Question | Answer]):
        def read(self) -> list[Question | Answer]:
            """Fail as a questions.jsonl that can't be opened would."""
            raise PermissionError(13, "Permission denied", "questions.jsonl")

    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    if log == "pairs":
        store.pairs = Unreadable(store.pairs.items)
    else:
        store.questions = Unasked()
    with pytest.raises(LearningError, match=f"the {log} can't be read"):
        answer_question(
            question.id, Reason(text="x"), store=store, now=LATER, model=reply(reading="note")
        )


# Evidence.


def evidence(store: FakeVoiceStore) -> Evidence:
    return store.voice.rules.section("Banned Words").data.evidence


def test_a_learn_counts_the_evidence_again_and_saves_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    assert learned.uncounted is None
    assert evidence(store) == Evidence(supporting=1)
    learn_from_texts("We ship it.\n", "We ship it soon.\n", store=store, now=WHEN)
    assert evidence(store) == Evidence(supporting=1)


def test_a_one_off_isnt_counted() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learn_from_texts(
        "It is genuinely done.\n",
        "It is done.\n",
        store=store,
        now=WHEN,
        reason=Reason(tags=frozenset({"this-once"})),
    )
    assert evidence(store) == Evidence()


def test_an_edit_waiting_on_its_question_counts_against_only_if_the_answer_says_so() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    assert evidence(store) == Evidence()
    answered = answer_question(
        question.id, Reason(tags=frozenset({"tone"})), store=store, now=LATER
    )
    assert answered.uncounted is None
    assert evidence(store) == Evidence()


def test_the_persons_samples_are_counted_as_their_own_writing() -> None:
    store = FakeVoiceStore(
        voice=voice_with(BANNED), writing=[Sample("a.md", "It genuinely works.\n\nIt works.\n")]
    )
    learn_from_texts("We ship it.\n", "We ship it soon.\n", store=store, now=WHEN)
    assert evidence(store) == Evidence(own=1)


def test_with_the_bans_uncounted_their_evidence_reads_nothing_until_switched_back_on() -> None:
    store = settled(count_bans=False)
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    assert learned.uncounted is None
    assert evidence(store) == Evidence()
    store.voice = replace(store.voice, settings=Settings(name="mine"))
    recount(store, now=LATER)
    assert evidence(store) == Evidence(supporting=1)


def test_evidence_that_cant_be_saved_leaves_the_learn_done_and_says_why() -> None:
    store = FakeVoiceStore(
        voice=voice_with(BANNED), fail_save=PermissionError(13, "Permission denied", "w")
    )
    workspace = drafted(DRAFT.replace("will genuinely ship", "ships"))
    learned = learn_from_file("a.md", workspace=workspace, store=store, now=LATER)
    assert learned.uncounted is not None
    assert "Permission denied" in learned.uncounted
    assert len(store.pairs.items) == 1
    assert workspace.baselines["a.md"].learned_at == LATER


def test_recount_counts_and_saves_on_demand_and_says_what_failed() -> None:
    store = FakeVoiceStore(
        voice=voice_with(BANNED), writing=[Sample("a.md", "It genuinely works.\n")]
    )
    assert recount(store, now=LATER).counts == {"Banned Words": Evidence(own=1)}
    assert evidence(store) == Evidence(own=1)
    with pytest.raises(LearningError, match="never closed"):
        recount(Unreadable(), now=LATER)


def test_an_answer_against_a_rule_about_an_added_paragraph_counts_against_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    learned = learn_from_texts(
        "We ship.\n", "We ship.\n\nIt genuinely works.\n", store=store, now=WHEN
    )
    question = learned.questions[0]
    model = reply(reading="against")
    answer_question(question.id, Reason(text="it's fine"), store=store, now=LATER, model=model)
    assert evidence(store) == Evidence(against=1)


def test_an_answer_that_upholds_a_broken_rule_doesnt_count_against_it() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    question = asked(store)
    model = reply(reading="rule", title="Banned Words", rule="No genuinely.")
    answer_question(
        question.id, Reason(text="the rule stands"), store=store, now=LATER, model=model
    )
    assert evidence(store) == Evidence()


def test_samples_that_cant_be_read_leave_the_edits_counted() -> None:
    class Unreadable(FakeVoiceStore):
        def samples(self) -> list[Sample]:
            """Fail as an unreadable samples folder would."""
            raise PermissionError(13, "Permission denied", "voice/samples")

    store = Unreadable(voice=voice_with(BANNED))
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    assert evidence(store) == Evidence(supporting=1)
    assert learned.uncounted is not None
    assert "voice/samples: Permission denied" in learned.uncounted


def test_an_answered_question_about_pairs_not_in_the_record_is_left_aside() -> None:
    stray = Question("Was it once?", ("f" * 16,), WHEN, rule="Banned Words")
    answer = Answer(stray.id, Reason(text="no"), WHEN, Reading.AGAINST)
    store = FakeVoiceStore(voice=voice_with(BANNED), questions=MemoryLog([stray, answer]))
    assert recount(store, now=LATER).counts == {"Banned Words": Evidence()}


# Word swaps.


def test_a_learn_reports_the_words_swapped_often_enough() -> None:
    store = FakeVoiceStore()
    for minutes, n in enumerate("ab"):
        now = WHEN + timedelta(minutes=minutes)
        learned = learn_from_texts(f"We utilize {n}.\n", f"We use {n}.\n", store=store, now=now)
        assert learned.candidates == ()
    learned = learn_from_texts("We utilize c.\n", "We use c.\n", store=store, now=LATER)
    assert [(c.phrase, c.swapped_for) for c in learned.candidates] == [("utilize", (("use", 3),))]
    assert recount(store, now=LATER).candidates == learned.candidates


def test_a_one_off_swap_isnt_counted_and_the_threshold_is_the_voices() -> None:
    settings = Settings(name="mine", graduate_after=2)
    store = FakeVoiceStore(voice=Voice(settings, parse_rules(""), parse_essence(""), ""))
    once = Reason(tags=frozenset({"this-once"}))
    earlier = WHEN - timedelta(minutes=1)
    learn_from_texts("We utilize a.\n", "We use a.\n", store=store, now=earlier, reason=once)
    learned = learn_from_texts("We utilize b.\n", "We use b.\n", store=store, now=WHEN)
    assert learned.candidates == ()
    learned = learn_from_texts("We utilize c.\n", "We use c.\n", store=store, now=LATER)
    assert learned.candidates[0].taken_out == 2


def swapped_three_times(store: FakeVoiceStore) -> None:
    for minutes, n in enumerate("ab"):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(f"We utilize {n}.\n", f"We use {n}.\n", store=store, now=now)


def test_evidence_that_cant_be_saved_still_reports_the_candidates() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    swapped_three_times(store)
    store.fail_save = PermissionError(13, "Permission denied", "WritingStyle.md")
    learned = learn_from_texts(
        "It is genuinely done.\n\nWe utilize c.\n",
        "It is done.\n\nWe use c.\n",
        store=store,
        now=LATER,
    )
    assert learned.uncounted is not None
    assert [candidate.phrase for candidate in learned.candidates] == ["utilize"]


def test_an_answer_reports_the_candidates() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    swapped_three_times(store)
    learned = learn_from_texts("We utilize c.\n", "We genuinely use c.\n", store=store, now=LATER)
    assert learned.candidates == ()
    tone = Reason(tags=frozenset({"tone"}))
    answered = answer_question(learned.questions[0].id, tone, store=store, now=LATER)
    assert [candidate.phrase for candidate in answered.candidates] == ["utilize"]


# Graduation.


def habit(store: FakeVoiceStore, learns: int = 3, *, start: int = 0) -> None:
    """Swap "utilize" for "use" in that many separate learns."""
    for minutes in range(start, start + learns):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(f"We utilize {minutes}a.\n", f"We use {minutes}a.\n", store=store, now=now)


def echo(fix: str = "use") -> FakeModel:
    """A model that rewrites a text as it was, and fixes "utilize" into `fix`."""

    def answer(_system: str, prompt: str) -> str:
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0]
        return text.replace("utilize", fix) if "found" in prompt else text

    return FakeModel(answers=answer)


def settled(**settings: object) -> FakeVoiceStore:
    chosen = Settings(name="mine", **{"inferences": 0, **settings})  # type: ignore[arg-type]
    return FakeVoiceStore(voice=Voice(chosen, parse_rules(BANNED), parse_essence(""), ""))


def test_consolidate_graduates_a_candidate_the_gate_lets_through() -> None:
    store = settled()
    habit(store)
    done = consolidate(store, now=LATER, model=echo())
    (graduate,) = done.graduated
    assert (graduate.outcome, graduate.phrase, graduate.rule) == (
        Outcome.GRADUATED,
        "utilize",
        LEARNED,
    )
    assert graduate.distances == (0.0, 1.0)
    assert store.voice.rules.section(LEARNED).data.banned == (
        Banned(words=("utilize",), alternatives=("use",)),
    )
    assert store.graduations.items == [graduate]
    assert recount(store, now=LATER).candidates == ()


def test_consolidate_records_a_veto_and_writes_nothing() -> None:
    store = settled()
    habit(store)
    for minutes in range(10, 14):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(
            f"We utilize {minutes}b.\n", f"We utilize {minutes}b now.\n", store=store, now=now
        )
    done = consolidate(store, now=LATER, model=echo())
    assert [graduate.outcome for graduate in done.vetoed] == [Outcome.VETOED]
    assert [section.title for section in store.voice.rules.sections] == ["Banned Words"]
    assert store.graduations.items == list(done.vetoed)


def test_with_the_gate_off_a_candidate_graduates_with_no_model() -> None:
    store = settled(replays=0)
    habit(store)
    done = consolidate(store, now=LATER)
    assert [graduate.distances for graduate in done.graduated] == [None]


def test_with_the_gate_on_and_no_model_nothing_graduates() -> None:
    store = settled()
    habit(store)
    done = consolidate(store, now=LATER)
    assert (done.graduated, done.skipped) == ((), (("utilize", "no model to run the replay gate"),))


def test_a_model_that_fails_in_the_gate_skips_the_candidate_and_keeps_its_usage() -> None:
    class Down:
        def complete(self, **_kwargs: str) -> Completion:
            raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=4))

    store = settled()
    habit(store)
    done = consolidate(store, now=LATER, model=Down())
    assert done.graduated == ()
    assert "overloaded" in done.skipped[0][1]
    assert done.usage == Usage(input_tokens=4)


def test_a_graduate_taken_out_comes_back_after_the_threshold_in_new_learns() -> None:
    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    store.voice = replace(store.voice, rules=parse_rules(BANNED))
    assert recount(store, now=LATER).candidates == ()
    assert [graduate.outcome for graduate in store.graduations.items] == [
        Outcome.GRADUATED,
        Outcome.REMOVED,
    ]
    habit(store, 2, start=10)
    assert consolidate(store, now=LATER).graduated == ()
    habit(store, 1, start=20)
    assert [graduate.phrase for graduate in consolidate(store, now=LATER).graduated] == ["utilize"]


def test_with_the_swaps_uncounted_nothing_is_a_candidate_and_nothing_graduates() -> None:
    store = settled(replays=0, graduation="automatic", count_swaps=False)
    habit(store)
    assert recount(store, now=LATER).candidates == ()
    done = consolidate(store, now=LATER)
    assert (done.graduated, done.candidates) == ((), ())
    assert [section.title for section in store.voice.rules.sections] == ["Banned Words"]
    assert store.graduations.items == []
    store.voice = replace(store.voice, settings=Settings(name="mine", replays=0))
    assert [graduate.phrase for graduate in consolidate(store, now=LATER).graduated] == ["utilize"]


def test_with_the_swaps_uncounted_a_graduate_taken_out_is_still_recorded() -> None:
    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    off = Settings(name="mine", replays=0, count_swaps=False)
    store.voice = replace(store.voice, settings=off, rules=parse_rules(BANNED))
    assert recount(store, now=LATER).removed[0].phrase == "utilize"


def test_rules_that_cant_be_saved_record_no_graduation() -> None:
    store = settled(replays=0)
    habit(store)
    store.fail_save = PermissionError(13, "Permission denied", "WritingStyle.md")
    with pytest.raises(LearningError, match="Permission denied"):
        consolidate(store, now=LATER)
    assert store.graduations.items == []


def test_a_record_that_cant_be_kept_says_the_rules_are_saved() -> None:
    class Full(MemoryLog[Graduation]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "graduations.jsonl")

    store = settled(replays=0)
    habit(store)
    store.graduations = Full()
    with pytest.raises(LearningError, match=r"rules are saved.*No space left"):
        consolidate(store, now=LATER)
    assert LEARNED in [section.title for section in store.voice.rules.sections]


def test_consolidate_needs_a_time_with_a_zone_and_a_voice_it_can_read() -> None:
    with pytest.raises(LearningError, match="time zone"):
        consolidate(FakeVoiceStore(), now=datetime(2026, 12, 9))
    with pytest.raises(LearningError, match="never closed"):
        consolidate(Unreadable(), now=LATER)


def test_automatic_graduation_runs_after_a_learn_and_manual_doesnt() -> None:
    manual = settled(replays=0)
    habit(manual)
    assert LEARNED not in [section.title for section in manual.voice.rules.sections]
    automatic = settled(replays=0, graduation="automatic")
    habit(automatic, 2)
    learned = learn_from_texts("We utilize z.\n", "We use z.\n", store=automatic, now=LATER)
    assert learned.consolidated is not None
    assert [graduate.phrase for graduate in learned.consolidated.graduated] == ["utilize"]
    assert LEARNED in [section.title for section in automatic.voice.rules.sections]


def test_automatic_graduation_that_fails_leaves_the_learn_done_and_says_why() -> None:
    store = settled(replays=0, graduation="automatic")
    habit(store, 2)
    store.fail_save = PermissionError(13, "Permission denied", "WritingStyle.md")
    learned = learn_from_texts("We utilize z.\n", "We use z.\n", store=store, now=LATER)
    assert learned.unconsolidated is not None
    assert "Permission denied" in learned.unconsolidated
    assert len(store.pairs.items) == 3


def test_a_word_a_pattern_bans_takes_no_alternatives_and_is_skipped() -> None:
    pattern = '## 1. Plain\n\n```voice\n[[banned]]\npattern = "utilize"\n```\n'
    store = FakeVoiceStore(
        voice=Voice(Settings(name="mine", replays=0), parse_rules(pattern), parse_essence(""), "")
    )
    habit(store)
    done = consolidate(store, now=LATER)
    assert done.graduated == ()
    assert "pattern" in done.skipped[0][1]


def test_a_removal_that_cant_be_recorded_stops_a_recount() -> None:
    class Full(MemoryLog[Graduation]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "graduations.jsonl")

    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    store.voice = replace(store.voice, rules=parse_rules(BANNED))
    store.graduations = Full(list(store.graduations.items))
    with pytest.raises(LearningError, match="taken out can't be recorded"):
        recount(store, now=LATER)


def test_automatic_graduation_with_nothing_graduated_still_reports_the_candidates() -> None:
    store = settled(graduation="automatic")
    habit(store, 2)
    learned = learn_from_texts("We utilize z.\n", "We use z.\n", store=store, now=LATER)
    assert learned.consolidated is not None
    assert learned.consolidated.skipped[0][0] == "utilize"
    assert [candidate.phrase for candidate in learned.candidates] == ["utilize"]


class Counted:
    """A model that rewrites a text as it was, fixes "utilize" into "use", and bills each call."""

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer the rewrite or the fix, at ten tokens out."""
        text = prompt.split("<text>\n", 1)[1].split("\n</text>", 1)[0] + system[:0]
        fixed = text.replace("utilize", "use") if "found" in prompt else text
        return Completion(fixed, Usage(output_tokens=10), "m")


def test_an_automatic_consolidations_usage_is_the_learns() -> None:
    store = settled(graduation="automatic")
    habit(store, 2)
    learned = learn_from_texts(
        "We utilize z.\n", "We use z.\n", store=store, now=LATER, model=Counted()
    )
    assert learned.consolidated is not None
    assert learned.usage == learned.consolidated.usage == Usage(output_tokens=60)


def test_an_automatic_consolidation_that_fails_keeps_its_usage_in_the_learn() -> None:
    store = settled(graduation="automatic")
    habit(store, 2)
    store.fail_save = PermissionError(13, "Permission denied", "WritingStyle.md")
    learned = learn_from_texts(
        "We utilize z.\n", "We use z.\n", store=store, now=LATER, model=Counted()
    )
    assert learned.unconsolidated is not None
    assert learned.usage == Usage(output_tokens=60)


def test_a_removal_that_cant_be_recorded_leaves_the_counts_saved_and_the_candidates() -> None:
    class Full(MemoryLog[Graduation]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "graduations.jsonl")

    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    store.voice = replace(store.voice, rules=parse_rules(BANNED))
    store.graduations = Full(list(store.graduations.items))
    habit(store, 3, start=10)
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=LATER)
    assert learned.uncounted is not None
    assert "No space left" in learned.uncounted
    assert evidence(store) == Evidence(supporting=1)


def test_removals_a_learn_notices_are_reported() -> None:
    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    store.voice = replace(store.voice, rules=parse_rules(BANNED))
    learned = learn_from_texts("We ship.\n", "We ship it.\n", store=store, now=LATER)
    assert [graduate.outcome for graduate in learned.removed] == [Outcome.REMOVED]


def test_with_the_cut_pass_off_a_candidate_graduates_ungated() -> None:
    store = settled(cut_pass=False)
    habit(store)
    done = consolidate(store, now=LATER)
    assert [graduate.distances for graduate in done.graduated] == [None]


def test_a_graduations_file_that_cant_be_read_leaves_the_counts_and_candidates() -> None:
    class Unreadable(MemoryLog[Graduation]):
        def read(self) -> list[Graduation]:
            """Fail as a graduations.jsonl with an edited line would."""
            raise ValueError("graduations.jsonl, line 2: id doesn't match")

    store = settled()
    store.graduations = Unreadable()
    habit(store)
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=LATER)
    assert evidence(store) == Evidence(supporting=1)
    assert [candidate.phrase for candidate in learned.candidates] == ["utilize"]
    assert learned.uncounted is not None
    assert "line 2" in learned.uncounted


def voice_with(rules: str) -> Voice:
    return Voice(Settings(name="mine", inferences=0), parse_rules(rules), parse_essence(""), "")


# The model's verdicts on the rules code can't check.

PROSE = "## 1. Say the Thing\n\nDelete the sentence. If no fact disappeared, cut it.\n"
FRAMED = "Here is the thing: we test it.\n"
PLAIN = "We test it.\n"


def framing(tag: str, _title: str) -> bool:
    return tag == "before"


def prose_evidence(store: FakeVoiceStore) -> Evidence:
    return store.voice.rules.section("Say the Thing").data.evidence


def test_a_learn_with_a_model_judges_the_edit_and_counts_the_prose_rule() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    model = judging(framing)
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=model)
    assert (learned.judged, learned.waiting, learned.uncounted) == (1, 0, None)
    assert prose_evidence(store) == Evidence(supporting=1)
    assert [(j.rule, j.breaks) for j in store.judgments.items] == [
        ("Say the Thing", True),
        ("Say the Thing", False),
    ]
    assert len(model.calls) == 1


def test_verdicts_kept_mean_a_recount_asks_nothing_again() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    model = judging(framing)
    learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=model)
    counted = recount(store, now=LATER, model=model)
    assert (counted.judged, counted.waiting) == (0, 0)
    assert counted.counts["Say the Thing"] == Evidence(supporting=1)
    assert len(model.calls) == 1


def test_without_a_model_the_edits_wait_and_the_learn_says_how_many() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN)
    assert (learned.judged, learned.waiting, learned.uncounted) == (0, 1, None)
    assert prose_evidence(store) == Evidence()
    assert recount(store, now=LATER).waiting == 1


def test_the_cap_judges_so_many_a_recount_and_the_rest_wait_for_the_next() -> None:
    settings = Settings(name="mine", inferences=0, judgments=1)
    store = FakeVoiceStore(voice=Voice(settings, parse_rules(PROSE), parse_essence(""), ""))
    model = judging(framing)
    before = "Here is one: we ship.\n\nHere is two: we test.\n"
    after = "We ship.\n\nWe test.\n"
    learned = learn_from_texts(before, after, store=store, now=WHEN, model=model)
    assert (learned.judged, learned.waiting) == (1, 1)
    assert prose_evidence(store) == Evidence(supporting=1)
    counted = recount(store, now=LATER, model=model)
    assert (counted.judged, counted.waiting) == (1, 0)
    assert prose_evidence(store) == Evidence(supporting=2)
    assert len(model.calls) == 2


def test_judgments_at_zero_switches_the_judging_off_asking_and_counting_alike() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    model = judging(framing)
    learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=model)
    assert prose_evidence(store) == Evidence(supporting=1)
    off = Settings(name="mine", inferences=0, judgments=0)
    store.voice = replace(store.voice, settings=off)
    counted = recount(store, now=LATER, model=model)
    assert (counted.judged, counted.waiting) == (0, 1)
    assert prose_evidence(store) == Evidence()
    assert len(model.calls) == 1
    store.voice = replace(store.voice, settings=Settings(name="mine"))
    assert recount(store, now=LATER).counts["Say the Thing"] == Evidence(supporting=1)


def test_a_model_that_fails_leaves_the_learn_done_and_the_edits_waiting() -> None:
    class Down:
        def complete(self, **_kwargs: str) -> Completion:
            raise ModelUnavailableError("overloaded", usage=Usage(input_tokens=4))

    store = FakeVoiceStore(voice=voice_with(PROSE))
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=Down())
    assert learned.added == 1
    assert (learned.judged, learned.waiting) == (0, 1)
    assert learned.uncounted is not None
    assert "overloaded" in learned.uncounted
    assert learned.usage == Usage(input_tokens=4)


def test_a_verdict_that_cant_be_read_is_reported_and_nothing_is_kept_from_it() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=FakeModel(["???"]))
    assert learned.uncounted is not None
    assert "can't be read" in learned.uncounted
    assert store.judgments.items == []


def test_a_rule_rewritten_is_judged_again_and_its_counts_start_over() -> None:
    store = FakeVoiceStore(voice=voice_with(PROSE))
    model = judging(framing)
    learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=model)
    assert prose_evidence(store) == Evidence(supporting=1)
    store.voice = replace(
        store.voice, rules=parse_rules(PROSE.replace("cut it", "it was scaffolding"))
    )
    assert recount(store, now=LATER).waiting == 1
    assert prose_evidence(store) == Evidence()
    counted = recount(store, now=LATER, model=judging(False))
    assert (counted.judged, counted.waiting) == (1, 0)
    assert prose_evidence(store) == Evidence()
    assert len(store.judgments.items) == 4


def test_judgments_that_cant_be_kept_count_this_once_and_say_so() -> None:
    class Full(MemoryLog[Judgment]):
        def append(self, _items: object) -> int:
            raise PermissionError(13, "Permission denied", "judgments.jsonl")

    store = FakeVoiceStore(voice=voice_with(PROSE), judgments=Full())
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=judging(framing))
    assert learned.uncounted is not None
    assert "verdicts can't be kept" in learned.uncounted
    assert prose_evidence(store) == Evidence(supporting=1)


def test_judgments_that_cant_be_read_count_as_none_and_nothing_is_asked_until_they_can() -> None:
    class Broken(MemoryLog[Judgment]):
        def read(self) -> list[Judgment]:
            raise JudgmentFormatError("judgments.jsonl, line 1: not valid JSON")

    store = FakeVoiceStore(voice=voice_with(PROSE), judgments=Broken())
    model = judging(framing)
    learned = learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN, model=model)
    assert learned.uncounted is not None
    assert "judgments can't be read" in learned.uncounted
    assert (learned.judged, learned.waiting) == (0, 1)
    assert model.calls == []


def test_a_learn_in_automatic_graduation_judges_in_both_recounts_and_counts_what_waits() -> None:
    class FlakyLoad(FakeVoiceStore):
        loads = 0
        fails_on = 0

        def load(self) -> Voice:
            """Fail on the consolidation's recount, the fifth read of a learn."""
            self.loads += 1
            if self.loads == self.fails_on:
                raise VoiceFormatError("a voice block is never closed")
            return self.voice

    settings = Settings(name="mine", inferences=0, judgments=1, graduation="automatic", replays=0)
    before = "Here is one: we ship.\n\nHere is two: we test.\n\nHere is three: we rest.\n"
    after = "We ship.\n\nWe test.\n\nWe rest.\n"
    store = FlakyLoad(voice=Voice(settings, parse_rules(PROSE), parse_essence(""), ""))
    store.fails_on = 0
    learned = learn_from_texts(before, after, store=store, now=WHEN, model=judging(framing))
    assert (learned.judged, learned.waiting) == (2, 1)
    store = FlakyLoad(voice=Voice(settings, parse_rules(PROSE), parse_essence(""), ""))
    store.fails_on = 5
    learned = learn_from_texts(before, after, store=store, now=WHEN, model=judging(framing))
    assert learned.uncounted is not None
    assert (learned.judged, learned.waiting) == (1, 2)


def test_an_answer_and_a_consolidation_judge_too() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED + "\n" + PROSE.replace("## 1.", "## 2.")))
    question = asked(store)
    model = judging(framing)
    answered = answer_question(
        question.id, Reason(tags=frozenset({"tone"})), store=store, now=LATER, model=model
    )
    assert (answered.judged, answered.waiting) == (1, 0)
    assert prose_evidence(store) == Evidence(supporting=1)
    learn_from_texts(FRAMED, PLAIN, store=store, now=WHEN)
    done = consolidate(store, now=LATER, model=model)
    assert (done.judged, done.waiting) == (1, 0)
    assert prose_evidence(store) == Evidence(supporting=2)


def test_the_samples_are_judged_as_own_writing(tmp_path: Path) -> None:
    folder = tmp_path / "voice"
    (folder / "samples").mkdir(parents=True)
    (folder / "WritingStyle.md").write_text(PROSE, encoding="utf-8")
    (folder / "samples" / "a.md").write_text("Here is a thing.\n\nA thing.\n", encoding="utf-8")
    store = VoiceFolder(folder)
    model = judging(lambda _tag, _title: True)
    counted = recount(store, now=LATER, model=model)
    assert (counted.judged, counted.waiting) == (2, 0)
    assert counted.counts["Say the Thing"] == Evidence(own=2)
    assert (folder / "judgments.jsonl").exists()
    assert len(store.judgments.read()) == 2
    assert "own = 2" in (folder / "WritingStyle.md").read_text(encoding="utf-8")


# The person's edits to the rules and the essence.

NOTED = BANNED.replace("## 1. Banned Words\n", "## 1. Banned Words\n\nNever these.\n")


def layer_pairs(store: FakeVoiceStore) -> list[Pair]:
    return [pair for pair in store.pairs.items if pair.channel is Channel.LAYER_EDIT]


def test_a_rule_the_person_edited_is_recorded_and_pinned_at_the_next_learn() -> None:
    store = settled()
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    learned = learn_from_texts("We ship it.\n", "We ship it soon.\n", store=store, now=WHEN)
    assert learned.pinned == ("Banned Words",)
    (edit,) = layer_pairs(store)
    assert "Never these." in edit.after
    assert "Never these." not in edit.before
    assert store.voice.rules.section("Banned Words").data.pinned
    assert edit not in learnable(store.pairs.read(), store.questions.read())


def test_a_recount_notices_an_edit_when_no_count_changed() -> None:
    store = settled()
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    counted = recount(store, now=LATER)
    assert counted.pinned == ("Banned Words",)
    assert len(store.saved) == 1
    assert recount(store, now=LATER).pinned == ()
    assert len(store.saved) == 1


def test_a_voice_seen_for_the_first_time_has_every_rule_pinned_and_nothing_recorded() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED + "\n" + PROSE), first_sight=True)
    counted = recount(store, now=WHEN)
    assert counted.pinned == ("Banned Words", "Say the Thing")
    assert store.pairs.items == []
    assert store.written_rules() == store.voice.rules.source


def test_the_essence_the_person_edited_is_recorded_at_layer_three_and_pinned() -> None:
    store = settled()
    store.voice = replace(store.voice, essence=parse_essence("## Plain\n\nPlain and blunt.\n"))
    counted = recount(store, now=LATER)
    assert (counted.pinned, counted.pinned_claims) == ((), ("Plain",))
    assert store.voice.essence.section("Plain").data.pinned
    (edit,) = layer_pairs(store)
    assert (edit.before, edit.context["layer"]) == ("", "3")


def test_a_rule_a_reason_states_is_saved_with_the_persons_edit_noticed_first() -> None:
    store = FakeVoiceStore(voice=voice_with(BANNED))
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    model = reply(reading="rule", title="Plain Verbs", rule="Say what happens.")
    learn_from_texts(
        "We ship it.\n",
        "We ship it now.\n",
        store=store,
        now=LATER,
        reason=Reason(text="always plain verbs"),
        model=model,
    )
    assert store.voice.rules.section("Banned Words").data.pinned
    assert not store.voice.rules.section("Plain Verbs").data.pinned
    assert len(layer_pairs(store)) == 1


def test_a_copy_that_cant_be_read_leaves_the_learn_done_and_says_why() -> None:
    class Unreadable(FakeVoiceStore):
        def written_rules(self) -> str | None:
            raise VoiceFormatError(".written/WritingStyle.md: not valid UTF-8")

    store = Unreadable(voice=voice_with(BANNED))
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    assert learned.uncounted is not None
    assert ".written/WritingStyle.md" in learned.uncounted
    assert store.saved == []


PINNED = '## 1. Banned Words\n\n```voice\npinned = true\n\n[[banned]]\nword = "genuinely"\n```\n'


def test_consolidation_leaves_a_pinned_rules_bans_as_they_are_and_says_so() -> None:
    store = FakeVoiceStore(
        voice=Voice(Settings(name="mine", replays=0), parse_rules(PINNED), parse_essence(""), "")
    )
    for minutes in range(3):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(
            f"It is genuinely {minutes}.\n", f"It is truly {minutes}.\n", store=store, now=now
        )
    done = consolidate(store, now=LATER)
    assert done.graduated == ()
    ((phrase, why),) = done.skipped
    assert phrase == "genuinely"
    assert "pinned" in why
    assert store.voice.rules.section("Banned Words").data.banned[0].alternatives == ()


def test_a_new_word_still_graduates_into_learned_word_choices_once_the_person_edited_it() -> None:
    store = settled(replays=0)
    habit(store)
    consolidate(store, now=LATER)
    learned = store.voice.rules.section(LEARNED).text
    store.voice = replace(
        store.voice,
        rules=parse_rules(store.voice.rules.source.replace(learned, learned + "Mine now.\n\n")),
    )
    assert recount(store, now=LATER).pinned == (LEARNED,)
    for minutes in range(20, 23):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(
            f"We leverage {minutes}.\n", f"We apply {minutes}.\n", store=store, now=now
        )
    assert [g.phrase for g in consolidate(store, now=LATER).graduated] == ["leverage"]


def test_consolidation_pins_a_rule_the_person_just_edited_before_anything_graduates() -> None:
    store = settled(replays=0)
    for minutes in range(3):
        now = WHEN + timedelta(minutes=minutes)
        learn_from_texts(
            f"It is genuinely {minutes}.\n", f"It is truly {minutes}.\n", store=store, now=now
        )
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    done = consolidate(store, now=LATER)
    assert done.graduated == ()
    assert [phrase for phrase, _ in done.skipped] == ["genuinely"]
    assert done.pinned == ("Banned Words",)
    assert store.voice.rules.section("Banned Words").data.banned[0].alternatives == ()
    assert len(layer_pairs(store)) == 1


def test_a_recount_that_cant_save_the_persons_edit_alone_says_so_and_counts() -> None:
    store = settled()
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    store.fail_save = OSError(30, "Read-only file system")
    counted = recount(store, now=LATER)
    assert counted.skipped == (
        "the person's edits to the rules can't be saved: Read-only file system"
    )
    assert counted.pinned == ()
    assert len(layer_pairs(store)) == 1


def test_a_recount_that_cant_save_the_counts_raises_as_before() -> None:
    store = settled()
    learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    store.voice = replace(store.voice, rules=parse_rules(NOTED))
    store.fail_save = OSError(30, "Read-only file system")
    learn_from_texts("We genuinely ship.\n", "We ship.\n", store=store, now=LATER)
    with pytest.raises(LearningError, match="evidence can't be saved: Read-only file system"):
        recount(store, now=LATER)


def test_an_essence_that_cant_be_saved_leaves_the_rules_pinned_and_removals_recorded() -> None:
    class Stuck(FakeVoiceStore):
        def save_essence(self, _essence: Document[ClaimData]) -> Document[ClaimData]:
            raise OSError(28, "No space left on device", "Essence.md")

    voice = Voice(Settings(name="mine", replays=0), parse_rules(BANNED), parse_essence(""), "")
    store = Stuck(voice=voice)
    habit(store)
    consolidate(store, now=LATER)
    gone = BANNED.replace("## 1. Banned Words\n", "## 1. Banned Words\n\nMine.\n")
    store.voice = replace(
        store.voice, rules=parse_rules(gone), essence=parse_essence("## Plain\n\nPlain.\n")
    )
    counted = recount(store, now=LATER)
    assert counted.pinned == ("Banned Words",)
    assert counted.skipped is not None
    assert "essence can't be saved: Essence.md: No space left" in counted.skipped
    assert [g.outcome for g in store.graduations.items] == [Outcome.GRADUATED, Outcome.REMOVED]


def test_a_record_lost_after_saving_the_persons_edits_alone_says_the_rules_are_saved() -> None:
    class Full(MemoryLog[Graduation]):
        def append(self, _items: object) -> int:
            """Fail as a full disk would."""
            raise OSError(28, "No space left on device", "graduations.jsonl")

    store = FakeVoiceStore(
        voice=Voice(Settings(name="mine", replays=0), parse_rules(PINNED), parse_essence(""), "")
    )
    habit(store)
    consolidate(store, now=LATER)
    store.graduations = Full(items=store.graduations.items)
    edited = PINNED.replace("## 1. Banned Words\n", "## 1. Banned Words\n\nNever these.\n")
    store.voice = replace(store.voice, rules=parse_rules(edited))
    with pytest.raises(LearningError, match=r"^the rules are saved; .*No space left"):
        consolidate(store, now=LATER)
    assert store.written_rules() == edited


def test_a_read_only_voice_the_system_never_saved_is_left_alone_and_still_counts(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "voice"
    folder.mkdir()
    (folder / "WritingStyle.md").write_text(BANNED, encoding="utf-8")
    (folder / "Essence.md").write_text("## Plain\n\nPlain.\n", encoding="utf-8")
    for name in ("WritingStyle.md", "Essence.md"):
        (folder / name).chmod(0o444)
    store = VoiceFolder(folder)
    try:
        counted = recount(store, now=LATER)
        assert (counted.pinned, counted.pinned_claims, counted.skipped) == ((), (), None)
        done = consolidate(store, now=LATER)
        assert (done.pinned, done.uncounted) == ((), None)
        assert (folder / "WritingStyle.md").read_text(encoding="utf-8") == BANNED
    finally:
        for name in ("WritingStyle.md", "Essence.md"):
            (folder / name).chmod(0o644)


def test_an_essence_copy_that_cant_be_read_leaves_the_rules_counted_and_says_why() -> None:
    class Unreadable(FakeVoiceStore):
        def written_essence(self) -> str | None:
            raise VoiceFormatError(".written/Essence.md: not valid UTF-8")

    store = Unreadable(voice=voice_with(BANNED))
    learned = learn_from_texts("It is genuinely done.\n", "It is done.\n", store=store, now=WHEN)
    assert learned.uncounted is not None
    assert "essence" in learned.uncounted
    assert ".written/Essence.md" in learned.uncounted
    assert len(store.saved) == 1
