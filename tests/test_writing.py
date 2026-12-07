"""Drafting and rewriting in a voice, and the baselines they leave."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest

from fakes import FakeModel, FakeWorkspace
from voice_learner.core.baselines import (
    FORMAT_VERSION,
    Baseline,
    BaselineFormatError,
    Kind,
    baseline_from_json,
    baseline_to_json,
)
from voice_learner.core.checks import Finding
from voice_learner.core.documents import Banned, RuleData, parse_essence, parse_rules
from voice_learner.core.voice import Settings, Voice
from voice_learner.core.writing import (
    CUT_LIMIT,
    WritingError,
    draft_into,
    rewrite_in_place,
    rewrite_prompt,
    system_prompt,
    tagged,
)
from voice_learner.ports.model import Completion, ModelCutOffError, ModelRefusedError, Usage

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)

RULES = """\
# Writing Style

How it reads.

## 1. Fewer Words

Say the thing.

```voice
[[banned]]
word = "genuinely"
alternatives = ["truly"]
```

## 2. Contractions

Use them.
"""


def make_voice(
    rules: str = RULES,
    essence: str = "## Plain\n\nBlunt.\n",
    examples: str = "> before\n",
    *,
    cut_pass: bool = False,
) -> Voice:
    return Voice(
        settings=Settings(name="default", cut_pass=cut_pass),
        rules=parse_rules(rules),
        essence=parse_essence(essence),
        examples=examples,
    )


# The system prompt.


def test_the_system_prompt_holds_the_rules_essence_and_examples_in_order() -> None:
    prompt = system_prompt(make_voice())
    rules, essence, examples = (prompt.index(tag) for tag in ("<rules>", "<essence>", "<examples>"))
    assert rules < essence < examples
    assert "## 1. Fewer Words\n\nSay the thing." in prompt
    assert "## Plain\n\nBlunt." in prompt
    assert "> before" in prompt


def test_the_system_prompt_leaves_the_voice_blocks_out() -> None:
    prompt = system_prompt(make_voice())
    assert "```voice" not in prompt
    assert "genuinely" not in prompt
    assert "Say the thing.\n\n## 2. Contractions" in prompt


def test_the_system_prompt_is_the_same_every_time() -> None:
    assert system_prompt(make_voice()) == system_prompt(make_voice())


def test_a_voices_empty_parts_are_left_out() -> None:
    prompt = system_prompt(make_voice(essence="", examples="  \n"))
    assert "<rules>" in prompt
    assert "<essence>" not in prompt
    assert "<examples>" not in prompt


def test_a_voice_with_nothing_yet_has_no_system_prompt() -> None:
    assert system_prompt(make_voice(rules="", essence="", examples="")) == ""


def test_rules_with_data_added_read_the_same_to_the_model() -> None:
    voice = make_voice()
    with_more = Voice(
        settings=voice.settings,
        rules=voice.rules.with_data("Contractions", RuleData(banned=(Banned(words=("cannot",)),))),
        essence=voice.essence,
        examples=voice.examples,
    )
    assert system_prompt(with_more) == system_prompt(voice)


# Drafting.


def test_a_draft_asks_the_model_under_the_voice_and_keeps_the_baseline() -> None:
    model = FakeModel(answers=["The rollout starts Monday."])
    workspace = FakeWorkspace()
    written = draft_into(
        "notes/update.md",
        "a status update on the rollout",
        voice=make_voice(),
        model=model,
        workspace=workspace,
        now=WHEN,
    )
    system, prompt = model.calls[0]
    assert system == system_prompt(make_voice())
    assert "a status update on the rollout" in prompt
    assert workspace.files["notes/update.md"] == "The rollout starts Monday.\n"
    assert written.baseline == Baseline(
        kind=Kind.DRAFT,
        voice="default",
        model="fake-model",
        created_at=WHEN,
        source="a status update on the rollout",
        text="The rollout starts Monday.\n",
    )
    assert workspace.baselines["notes/update.md"] == written.baseline


def test_the_text_written_is_trimmed_and_ends_with_one_newline() -> None:
    workspace = FakeWorkspace()
    draft_into(
        "a.md",
        "anything",
        voice=make_voice(),
        model=FakeModel(answers=["\n\n  Text.  \n\n\n"]),
        workspace=workspace,
        now=WHEN,
    )
    assert workspace.files["a.md"] == "Text.\n"


def test_the_usage_comes_back_with_the_draft() -> None:
    written = draft_into(
        "a.md",
        "anything",
        voice=make_voice(),
        model=FakeModel(answers=["Text."]),
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert written.usage == Usage()


def test_drafting_over_a_file_that_exists_is_refused() -> None:
    workspace = FakeWorkspace(files={"a.md": "Mine.\n"})
    model = FakeModel(answers=["Text."])
    with pytest.raises(WritingError, match="exists"):
        draft_into("a.md", "x", voice=make_voice(), model=model, workspace=workspace, now=WHEN)
    assert workspace.files["a.md"] == "Mine.\n"
    assert model.calls == []


def test_drafting_over_a_file_can_be_asked_for() -> None:
    workspace = FakeWorkspace(files={"a.md": "Mine.\n"})
    draft_into(
        "a.md",
        "x",
        voice=make_voice(),
        model=FakeModel(answers=["Text."]),
        workspace=workspace,
        now=WHEN,
        replace=True,
    )
    assert workspace.files["a.md"] == "Text.\n"


@pytest.mark.parametrize("request_text", ["", "  \n"])
def test_an_empty_request_is_refused(request_text: str) -> None:
    with pytest.raises(WritingError, match="request"):
        draft_into(
            "a.md",
            request_text,
            voice=make_voice(),
            model=FakeModel(),
            workspace=FakeWorkspace(),
            now=WHEN,
        )


def test_a_model_error_leaves_the_workspace_alone() -> None:
    def refuse(_system: str, _prompt: str) -> str:
        raise ModelRefusedError("declined")

    workspace = FakeWorkspace()
    with pytest.raises(ModelRefusedError):
        draft_into(
            "a.md",
            "x",
            voice=make_voice(),
            model=FakeModel(answers=refuse),
            workspace=workspace,
            now=WHEN,
        )
    assert workspace.files == {}
    assert workspace.baselines == {}


# Rewriting.


def test_a_rewrite_replaces_the_text_and_keeps_the_original_in_the_baseline() -> None:
    workspace = FakeWorkspace(files={"a.md": "The rollout lands Monday.\n"})
    model = FakeModel(answers=["The rollout starts Monday."])
    written = rewrite_in_place(
        "a.md", voice=make_voice(), model=model, workspace=workspace, now=WHEN
    )
    assert "The rollout lands Monday." in model.calls[0][1]
    assert workspace.files["a.md"] == "The rollout starts Monday.\n"
    assert written.baseline.kind is Kind.REWRITE
    assert written.baseline.source == "The rollout lands Monday.\n"
    assert written.baseline.text == "The rollout starts Monday.\n"


def test_a_rewrite_asks_to_keep_what_the_text_says() -> None:
    model = FakeModel(answers=["Text."])
    rewrite_in_place(
        "a.md",
        voice=make_voice(),
        model=model,
        workspace=FakeWorkspace(files={"a.md": "Some text.\n"}),
        now=WHEN,
    )
    prompt = model.calls[0][1]
    for kept in ("facts", "numbers", "names", "links", "order"):
        assert kept in prompt


def test_a_rewrite_of_a_file_with_nothing_in_it_is_refused() -> None:
    with pytest.raises(WritingError, match="nothing to rewrite"):
        rewrite_in_place(
            "a.md",
            voice=make_voice(),
            model=FakeModel(),
            workspace=FakeWorkspace(files={"a.md": " \n"}),
            now=WHEN,
        )


def test_a_rewrite_of_a_file_that_isnt_there_is_refused() -> None:
    with pytest.raises(WritingError, match="no file"):
        rewrite_in_place(
            "a.md", voice=make_voice(), model=FakeModel(), workspace=FakeWorkspace(), now=WHEN
        )


def test_an_edit_saved_while_the_model_answers_is_kept_and_nothing_is_written() -> None:
    workspace = FakeWorkspace(files={"a.md": "Mine.\n"})

    def answer_while_the_person_saves(_system: str, _prompt: str) -> str:
        workspace.files["a.md"] = "Mine, edited.\n"
        return "Theirs."

    with pytest.raises(WritingError, match="changed while"):
        rewrite_in_place(
            "a.md",
            voice=make_voice(),
            model=FakeModel(answers=answer_while_the_person_saves),
            workspace=workspace,
            now=WHEN,
        )
    assert workspace.files["a.md"] == "Mine, edited.\n"
    assert workspace.baselines == {}


def test_a_file_made_while_the_model_drafts_is_kept_and_nothing_is_written() -> None:
    workspace = FakeWorkspace()

    def answer_while_the_person_saves(_system: str, _prompt: str) -> str:
        workspace.files["a.md"] = "Mine.\n"
        return "Theirs."

    with pytest.raises(WritingError, match="changed while"):
        draft_into(
            "a.md",
            "x",
            voice=make_voice(),
            model=FakeModel(answers=answer_while_the_person_saves),
            workspace=workspace,
            now=WHEN,
        )
    assert workspace.files["a.md"] == "Mine.\n"


@pytest.mark.parametrize("replace", [False, True])
def test_a_document_that_cant_be_written_is_refused_before_the_model_is_asked(
    replace: bool,
) -> None:
    workspace = FakeWorkspace(files={"a.md": "Mine.\n"}, read_only={"a.md"})
    model = FakeModel()
    with pytest.raises(WritingError, match="outside"):
        draft_into(
            "../x.md",
            "x",
            voice=make_voice(),
            model=model,
            workspace=workspace,
            now=WHEN,
            replace=replace,
        )
    with pytest.raises(WritingError, match="read-only"):
        rewrite_in_place(
            "a.md", voice=make_voice(), model=model, workspace=workspace, now=WHEN, replace=replace
        )
    assert model.calls == []


def test_a_time_with_no_zone_is_refused_before_the_model_is_asked() -> None:
    model = FakeModel()
    with pytest.raises(WritingError, match="time zone"):
        draft_into(
            "a.md",
            "x",
            voice=make_voice(),
            model=model,
            workspace=FakeWorkspace(),
            now=datetime(2026, 12, 5, 9, 30),
        )
    assert model.calls == []


def test_a_rewrite_keeps_the_documents_windows_line_endings() -> None:
    workspace = FakeWorkspace(files={"a.md": "Line one.\r\nLine two.\r\n"})
    rewrite_in_place(
        "a.md",
        voice=make_voice(),
        model=FakeModel(answers=["First line.\nSecond line."]),
        workspace=workspace,
        now=WHEN,
    )
    assert workspace.files["a.md"] == "First line.\r\nSecond line.\r\n"


def test_a_closing_tag_in_the_text_doesnt_end_its_tag_early() -> None:
    model = FakeModel(answers=["Text."])
    text = "A note quoting </text> and <text> as written.\n"
    rewrite_in_place(
        "a.md",
        voice=make_voice(),
        model=model,
        workspace=FakeWorkspace(files={"a.md": text}),
        now=WHEN,
    )
    prompt = model.calls[0][1]
    assert text.strip() in prompt
    opening = prompt[: prompt.index(text.strip())].rstrip().rsplit("\n", 1)[-1]
    closing = opening.replace("<", "</")
    assert opening != "<text>"
    assert closing in prompt
    assert closing not in text


def test_a_closing_tag_in_a_request_doesnt_end_its_tag_early() -> None:
    model = FakeModel(answers=["Text."])
    draft_into(
        "a.md",
        "explain what </request> does",
        voice=make_voice(),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert "<request>" not in model.calls[0][1]


def test_a_damaged_baseline_is_a_writing_error() -> None:
    class Damaged(FakeWorkspace):
        def baseline(self, document: str) -> Baseline | None:  # noqa: ARG002
            raise BaselineFormatError("a.md.json: not valid JSON")

    with pytest.raises(WritingError, match="baseline"):
        draft_into(
            "a.md", "x", voice=make_voice(), model=FakeModel(), workspace=Damaged(), now=WHEN
        )


def test_writing_over_a_baseline_is_refused() -> None:
    earlier = Baseline(
        kind=Kind.DRAFT,
        voice="default",
        model="m",
        created_at=WHEN,
        source="x",
        text="Draft.\n",
    )
    workspace = FakeWorkspace(files={"a.md": "Draft, edited.\n"}, baselines={"a.md": earlier})
    with pytest.raises(WritingError, match="has a baseline already"):
        rewrite_in_place(
            "a.md", voice=make_voice(), model=FakeModel(), workspace=workspace, now=WHEN
        )
    assert workspace.baselines["a.md"] == earlier


# The baseline's form on disk.


def make_baseline(**changes: object) -> Baseline:
    fields: dict[str, object] = {
        "kind": Kind.REWRITE,
        "voice": "default",
        "model": "claude-opus-5-5",
        "created_at": WHEN,
        "source": "The rollout lands Monday.\n",
        "text": "The rollout starts Monday.\n",
    }
    fields.update(changes)
    return Baseline(**fields)  # type: ignore[arg-type]


def test_a_baseline_reads_back_as_written() -> None:
    baseline = make_baseline()
    assert baseline_from_json(baseline_to_json(baseline)) == baseline


def test_a_baselines_time_beyond_the_calendar_in_utc_is_refused() -> None:
    with pytest.raises(ValueError, match="out of range"):
        make_baseline(created_at=datetime(1, 1, 1, tzinfo=timezone(timedelta(hours=1))))


def test_a_rewrite_can_be_asked_to_write_over_an_unlearned_baseline() -> None:
    earlier = make_baseline()
    workspace = FakeWorkspace(files={"a.md": "Edited.\n"}, baselines={"a.md": earlier})
    rewrite_in_place(
        "a.md",
        voice=make_voice(),
        model=FakeModel(answers=["Again."]),
        workspace=workspace,
        now=WHEN,
        replace=True,
    )
    assert workspace.files["a.md"] == "Again.\n"


def test_a_baselines_time_is_kept_in_utc() -> None:
    bangkok = timezone(timedelta(hours=7))
    baseline = make_baseline(created_at=datetime(2026, 12, 5, 16, 30, tzinfo=bangkok))
    assert baseline.created_at == WHEN


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"created_at": datetime(2026, 12, 5)}, "time zone"),
        ({"voice": ""}, "voice"),
        ({"model": ""}, "model"),
        ({"text": 3}, "text"),
        ({"kind": "summary"}, "kind"),
        ({"voice": "caf\udce9"}, "Unicode"),
        ({"text": "half an emoji \ud83d"}, "Unicode"),
    ],
)
def test_a_baseline_with_bad_values_is_refused(change: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_baseline(**change)


def json_with(**changes: object) -> str:
    record = json.loads(baseline_to_json(make_baseline()))
    for key, value in changes.items():
        if value is None:
            record.pop(key, None)
        else:
            record[key] = value
    return json.dumps(record)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not json", "JSON"),
        ("[]", "object"),
        (json_with(v=2), "version"),
        (json_with(v=True), "version"),
        (json_with(extra=1), "extra"),
        (json_with(text=None), "text"),
        (json_with(text=3), "text"),
        (json_with(kind="summary"), "kind"),
        (json_with(created_at="yesterday"), "created_at"),
        (json_with(created_at="2026-12-05T09:30:00"), "time zone"),
    ],
)
def test_a_bad_baseline_file_is_refused_with_the_reason(text: str, message: str) -> None:
    with pytest.raises(BaselineFormatError, match=message):
        baseline_from_json(text)


def test_the_format_version_is_written() -> None:
    assert json.loads(baseline_to_json(make_baseline()))["v"] == FORMAT_VERSION


# The cut pass.

CHECKED = """\
## Banned Words

```voice
[[banned]]
word = "genuinely"
alternatives = ["truly"]
```
"""


def test_the_cut_pass_runs_after_the_draft_and_its_text_is_written() -> None:
    model = FakeModel(answers=["It is genuinely ready.", "It is ready."])
    workspace = FakeWorkspace()
    written = draft_into(
        "a.md",
        "a status",
        voice=make_voice(CHECKED, cut_pass=True),
        model=model,
        workspace=workspace,
        now=WHEN,
    )
    assert len(model.calls) == 2
    system, prompt = model.calls[1]
    assert system == system_prompt(make_voice(CHECKED))
    assert "It is genuinely ready." in prompt
    assert "line 1" in prompt
    assert "'Banned Words'" in prompt
    assert "uses 'genuinely'" in prompt
    assert 'found "genuinely"' in prompt
    assert 'instead: "truly"' in prompt
    assert workspace.files["a.md"] == "It is ready.\n"
    assert written.cut is True
    assert written.findings == ()


def test_the_cut_pass_asks_to_cut_and_add_nothing() -> None:
    model = FakeModel(answers=["Fine.", "Fine."])
    draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    prompt = model.calls[1][1]
    assert "cutting" in prompt
    assert "Add nothing" in prompt
    assert "<found>" not in prompt


def test_a_rewrite_gets_the_cut_pass_too() -> None:
    model = FakeModel(answers=["Genuinely theirs.", "Theirs."])
    workspace = FakeWorkspace(files={"a.md": "Mine.\n"})
    written = rewrite_in_place(
        "a.md", voice=make_voice(CHECKED, cut_pass=True), model=model, workspace=workspace, now=WHEN
    )
    assert workspace.files["a.md"] == "Theirs.\n"
    assert written.cut is True


def test_a_voice_can_switch_the_cut_pass_off() -> None:
    model = FakeModel(answers=["It is genuinely ready."])
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(CHECKED, cut_pass=False),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert len(model.calls) == 1
    assert written.cut is None
    assert written.findings == (
        Finding(
            rule="Banned Words",
            line=1,
            found="genuinely",
            reason="uses 'genuinely'",
            alternatives=("truly",),
        ),
    )


def test_a_cut_that_comes_back_longer_than_the_draft_is_thrown_away() -> None:
    draft = "It is ready."
    longer = draft + " " + "And a new sentence the cut pass had no business adding." * 2
    assert len(longer) > len(draft) * CUT_LIMIT
    workspace = FakeWorkspace()
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=FakeModel(answers=[draft, longer]),
        workspace=workspace,
        now=WHEN,
    )
    assert workspace.files["a.md"] == "It is ready.\n"
    assert written.cut is False


def test_a_cut_pass_that_fails_keeps_the_draft_and_counts_what_it_used() -> None:
    calls = []

    def answer(_system: str, prompt: str) -> str:
        calls.append(prompt)
        if len(calls) == 2:
            raise ModelCutOffError("ran out", usage=Usage(output_tokens=7))
        return "It is genuinely ready."

    workspace = FakeWorkspace()
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(CHECKED, cut_pass=True),
        model=FakeModel(answers=answer),
        workspace=workspace,
        now=WHEN,
    )
    assert workspace.files["a.md"] == "It is genuinely ready.\n"
    assert written.cut is False
    assert written.usage.output_tokens == 7
    assert [finding.found for finding in written.findings] == ["genuinely"]


def test_the_findings_are_of_the_text_written() -> None:
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(CHECKED, cut_pass=True),
        model=FakeModel(answers=["Genuinely one.", "Genuinely two."]),
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert [(finding.found, finding.line) for finding in written.findings] == [("Genuinely", 1)]


def test_a_cut_reply_that_isnt_an_edit_of_the_draft_is_thrown_away() -> None:
    draft = " ".join(f"Sentence {n} says one more true thing about the rollout." for n in range(30))
    workspace = FakeWorkspace()
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=FakeModel(answers=[draft, "The draft breaks no rule."]),
        workspace=workspace,
        now=WHEN,
    )
    assert workspace.files["a.md"] == draft + "\n"
    assert written.cut is False


def test_a_heavy_cut_that_keeps_the_drafts_words_is_kept() -> None:
    draft = "One two three four five six seven eight nine ten."
    cut = "One two three four five six."
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=FakeModel(answers=[draft, cut]),
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert written.cut is True


def test_a_rewrites_cut_pass_is_told_to_keep_every_fact() -> None:
    model = FakeModel(answers=["Theirs.", "Theirs."])
    rewrite_in_place(
        "a.md",
        voice=make_voice(cut_pass=True),
        model=model,
        workspace=FakeWorkspace(files={"a.md": "Mine.\n"}),
        now=WHEN,
    )
    cut_prompt = model.calls[1][1]
    for kept in ("fact", "number", "name", "link", "quotation"):
        assert kept in cut_prompt


def test_a_drafts_cut_pass_isnt_held_to_the_rewrite_promise() -> None:
    model = FakeModel(answers=["Text.", "Text."])
    draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert "quotation" not in model.calls[1][1]


def test_a_write_the_person_beat_still_reports_what_both_calls_used() -> None:
    class Spender(FakeModel):
        def complete(self, *, system: str, prompt: str) -> Completion:
            completion = super().complete(system=system, prompt=prompt)
            return Completion(completion.text, Usage(output_tokens=5), completion.model)

    workspace = FakeWorkspace(files={"a.md": "Mine.\n"})

    def answer(_system: str, _prompt: str) -> str:
        workspace.files["a.md"] = "Mine, edited.\n"
        return "Theirs."

    with pytest.raises(WritingError, match="changed while") as refused:
        rewrite_in_place(
            "a.md",
            voice=make_voice(cut_pass=True),
            model=Spender(answers=answer),
            workspace=workspace,
            now=WHEN,
        )
    assert refused.value.usage.output_tokens == 10


def test_the_baseline_names_the_model_whose_text_was_written() -> None:
    names = iter(["drafter", "fallback"])

    class Named(FakeModel):
        def complete(self, *, system: str, prompt: str) -> Completion:
            completion = super().complete(system=system, prompt=prompt)
            return Completion(completion.text, completion.usage, next(names))

    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=Named(answers=["Text here.", "Text here."]),
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert written.baseline.model == "fallback"


def test_a_voice_with_nothing_to_cut_to_skips_the_cut_pass() -> None:
    model = FakeModel(answers=["Text."])
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(rules="", essence="", examples="", cut_pass=True),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert len(model.calls) == 1
    assert written.cut is None


@pytest.mark.parametrize(("draft", "kept"), [("Words to keep.", False), ("...", True)])
def test_a_cut_with_no_words_left_is_kept_only_for_a_draft_with_none(
    draft: str, kept: bool
) -> None:
    written = draft_into(
        "a.md",
        "x",
        voice=make_voice(cut_pass=True),
        model=FakeModel(answers=[draft, "-"]),
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    assert written.cut is kept


def test_the_rewrite_prompt_is_what_a_rewrite_asks() -> None:
    model = FakeModel(answers=["Theirs."])
    rewrite_in_place(
        "a.md",
        voice=make_voice(),
        model=model,
        workspace=FakeWorkspace(files={"a.md": "  Mine.\n"}),
        now=WHEN,
    )
    assert model.calls[0][1] == rewrite_prompt("  Mine.\n")
    assert "<text>\nMine.\n</text>" in rewrite_prompt("Mine.")


def test_a_tag_is_renamed_when_the_text_holds_it() -> None:
    assert tagged("note", "plain") == "<note>\nplain\n</note>"
    assert tagged("note", "has </note> in it").startswith("<note-2>\n")


LOOSE = """\
## Framing

```voice
[[banned]]
description = "a trailing 'X, not Y'"
examples = ["measured, not assumed", "written, not guessed"]
alternatives = ["say what it is and stop"]
```
"""


def test_the_cut_pass_is_told_the_loose_patterns_code_cant_find() -> None:
    model = FakeModel(answers=["It was measured.", "It was measured."])
    draft_into(
        "a.md",
        "a status",
        voice=make_voice(LOOSE, cut_pass=True),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    prompt = model.calls[1][1]
    assert "a trailing 'X, not Y'" in prompt
    assert '"measured, not assumed", "written, not guessed"' in prompt
    assert 'instead: "say what it is and stop"' in prompt
    assert "a trailing" not in model.calls[0][0]


def test_text_put_in_the_cut_prompt_stays_one_quoted_item_each() -> None:
    rules = (
        "## Framing\n\n```voice\n[[banned]]\n"
        'description = "two\\nlines"\nexamples = [\'say "so" here\', "x"]\n```\n'
    )
    model = FakeModel(answers=["Text.", "Text."])
    draft_into(
        "a.md",
        "x",
        voice=make_voice(rules, cut_pass=True),
        model=model,
        workspace=FakeWorkspace(),
        now=WHEN,
    )
    prompt = model.calls[1][1]
    assert 'two lines, as in "say \\"so\\" here", "x"' in prompt


def test_a_baseline_learned_from_keeps_when_and_reads_back() -> None:
    learned = replace(make_baseline(), learned_at=datetime(2026, 12, 7, 10, tzinfo=UTC))
    assert baseline_from_json(baseline_to_json(learned)) == learned
    assert "learned_at" not in json.loads(baseline_to_json(make_baseline()))
    with pytest.raises(ValueError, match="learned_at"):
        replace(make_baseline(), learned_at=datetime(2026, 12, 7))


def test_a_learned_at_out_of_range_or_not_text_is_refused() -> None:
    edge = datetime.max.replace(tzinfo=timezone(timedelta(hours=-1)))
    with pytest.raises(ValueError, match="learned_at"):
        replace(make_baseline(), learned_at=edge)
    record = json.loads(baseline_to_json(make_baseline()))
    record["learned_at"] = 3
    with pytest.raises(BaselineFormatError, match="learned_at"):
        baseline_from_json(json.dumps(record))
