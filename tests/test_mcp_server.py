"""The MCP server: the verbs as tools, driven through an MCP client in memory, on fakes."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from mcp.client import Client
from mcp.server.mcpserver import MCPServer

from fakes import FakeModel, FakeVoiceStore, FakeWorkspace, MemoryLog, verdicts, voice_of
from voice_learner.adapters import mcp_server
from voice_learner.adapters.claude import ClaudeModel
from voice_learner.adapters.claude_code import ClaudeCodeModel
from voice_learner.adapters.mcp_server import BACKENDS, Serving, build, main, parse
from voice_learner.adapters.workspace_folder import FolderWorkspace
from voice_learner.core.baselines import Baseline, Kind
from voice_learner.core.documents import VoiceFormatError, parse_essence
from voice_learner.core.graduation import Graduation, Outcome
from voice_learner.core.pairs import Channel, Pair, Reason
from voice_learner.core.preferences import Inference
from voice_learner.core.questions import Answer, Question
from voice_learner.core.voice import Settings
from voice_learner.ports.model import ModelUnavailableError, Usage
from voice_learner.ports.voices import VoiceStore

ROOT = Path(__file__).resolve().parents[1]
WHEN = datetime(2026, 12, 11, 9, 30, tzinfo=UTC)
RULES = (
    "# Writing Style\n\n## Banned Words\n\nA list.\n\n"
    '```voice\n[[banned]]\nword = "genuinely"\nalternatives = ["drop it"]\n```\n'
)
VERBS = {"draft", "rewrite", "check", "learn", "answer", "consolidate", "voice"}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def settings(**values: Any) -> Settings:
    return Settings(name="mine", read_reasons=False, **{"inferences": 0, **values})


def store(rules: str = RULES, **values: Any) -> FakeVoiceStore:
    return FakeVoiceStore(voice_of(rules, settings=settings(**values)))


class Served:
    """A server on fakes, and a client to call its tools with."""

    def __init__(
        self,
        *,
        answers: list[str] | Callable[[str, str], str] | None = None,
        voices: dict[str, VoiceStore] | None = None,
        files: dict[str, str] | None = None,
        baselines: dict[str, Baseline] | None = None,
        model: Callable[[Settings], FakeModel] | None = None,
    ) -> None:
        self.model = FakeModel(answers or [])
        self.workspace = FakeWorkspace(files=dict(files or {}), baselines=dict(baselines or {}))
        self.voices: dict[str, VoiceStore] = voices or {"mine": store()}
        self.settings_seen: list[Settings] = []

        def factory(given: Settings) -> FakeModel:
            self.settings_seen.append(given)
            return self.model if model is None else model(given)

        self.serving = Serving(
            voices=self.voices,
            active=next(iter(self.voices)),
            workspace=self.workspace,
            model=factory,
            now=lambda: WHEN,
        )
        self.server = build(self.serving)

    @property
    def store(self) -> FakeVoiceStore:
        """The active voice's store."""
        kept = self.voices[self.serving.active]
        assert isinstance(kept, FakeVoiceStore)
        return kept

    async def call(self, tool: str, **arguments: Any) -> tuple[bool, Any, str]:
        """Call a tool: whether it errored, its structured content, and its text."""
        async with Client(self.server) as client:
            result = await client.call_tool(tool, arguments)
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        return bool(result.is_error), result.structured_content, text

    async def refused(self, tool: str, **arguments: Any) -> str:
        """Call a tool that should refuse, and return its message."""
        errored, structured, text = await self.call(tool, **arguments)
        assert errored, (structured, text)
        return text


def drafted(text: str, voice: str = "mine") -> dict[str, Baseline]:
    return {"a.md": Baseline(Kind.DRAFT, voice, "fake-model", WHEN, "a status", text)}


# The tools.


@pytest.mark.anyio
async def test_the_verbs_are_tools_with_descriptions_and_structured_output() -> None:
    served = Served()
    async with Client(served.server) as client:
        listed = (await client.list_tools()).tools
    assert {tool.name for tool in listed} == VERBS
    for tool in listed:
        assert tool.description, tool.name
        assert tool.description[0].isupper(), tool.name
        assert tool.output_schema, tool.name
    draft = next(tool for tool in listed if tool.name == "draft")
    assert draft.input_schema["required"] == ["document", "request"]


@pytest.mark.anyio
async def test_the_server_names_itself_and_says_what_it_is_for() -> None:
    served = Served()
    async with Client(served.server) as client:
        assert client.server_info is not None
        assert client.server_info.name == "voice-learner"
        assert client.instructions
        assert "draft" in client.instructions


# Writing.


@pytest.mark.anyio
async def test_draft_writes_the_document_and_reports_what_it_took() -> None:
    served = Served(answers=["We genuinely ship it.\n", "We ship it.\n"])
    errored, report, _ = await served.call("draft", document="a.md", request="a status")
    assert not errored
    assert report == {
        "document": "a.md",
        "voice": "mine",
        "model": "fake-model",
        "cut": True,
        "findings": [],
        "usage": {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
        },
    }
    assert served.workspace.files["a.md"] == "We ship it.\n"
    assert served.workspace.baselines["a.md"].source == "a status"
    assert served.settings_seen == [settings()]


@pytest.mark.anyio
async def test_what_the_checks_still_find_comes_back_with_the_draft() -> None:
    served = Served(answers=["We genuinely ship it.\n", "We genuinely ship it.\n"])
    _, report, _ = await served.call("draft", document="a.md", request="a status")
    assert report["cut"] is True
    assert report["findings"] == [
        {
            "rule": "Banned Words",
            "line": 1,
            "found": "genuinely",
            "reason": "uses 'genuinely'",
            "alternatives": ["drop it"],
        }
    ]


@pytest.mark.anyio
async def test_drafting_over_a_document_is_refused_in_the_cores_words() -> None:
    served = Served(files={"a.md": "mine"})
    message = await served.refused("draft", document="a.md", request="a status")
    assert "a.md exists" in message
    assert served.model.calls == []
    assert served.workspace.files == {"a.md": "mine"}


@pytest.mark.anyio
async def test_replace_drafts_over_a_document() -> None:
    served = Served(answers=["New.\n", "New.\n"], files={"a.md": "mine"})
    errored, _, _ = await served.call("draft", document="a.md", request="again", replace=True)
    assert not errored
    assert served.workspace.files["a.md"] == "New.\n"


@pytest.mark.anyio
async def test_rewrite_puts_the_document_in_the_voice_and_keeps_the_original() -> None:
    served = Served(answers=["We ship.\n", "We ship.\n"], files={"a.md": "We genuinely ship.\n"})
    errored, report, _ = await served.call("rewrite", document="a.md")
    assert not errored
    assert report["document"] == "a.md"
    assert served.workspace.files["a.md"] == "We ship.\n"
    assert served.workspace.baselines["a.md"].source == "We genuinely ship.\n"
    assert served.workspace.baselines["a.md"].kind is Kind.REWRITE


@pytest.mark.anyio
async def test_a_model_that_fails_is_a_tool_error_and_nothing_is_written() -> None:
    def down(_system: str, _prompt: str) -> str:
        raise ModelUnavailableError("the usage limit is reached", usage=Usage(input_tokens=5))

    served = Served(answers=down)
    message = await served.refused("draft", document="a.md", request="a status")
    assert "the usage limit is reached" in message
    assert served.workspace.files == {}


@pytest.mark.anyio
async def test_a_model_that_cant_be_built_is_a_tool_error() -> None:
    # conftest names a Claude Code that isn't there, so the real backend can't be built.
    served = Served(model=lambda given: BACKENDS["claude-code"](given))  # type: ignore[arg-type,return-value]
    message = await served.refused("draft", document="a.md", request="a status")
    assert "Claude Code" in message


# Checking.


@pytest.mark.anyio
async def test_check_finds_what_the_rules_ban_in_a_text_or_a_document() -> None:
    served = Served(files={"a.md": "Fine.\n\nGenuinely so.\n"})
    errored, report, _ = await served.call("check", text="Genuinely so.")
    assert not errored
    assert report == {
        "voice": "mine",
        "findings": [
            {
                "rule": "Banned Words",
                "line": 1,
                "found": "Genuinely",
                "reason": "uses 'genuinely'",
                "alternatives": ["drop it"],
            }
        ],
    }
    _, report, _ = await served.call("check", document="a.md")
    assert [finding["line"] for finding in report["findings"]] == [3]
    assert served.model.calls == []


@pytest.mark.anyio
async def test_check_takes_the_text_or_a_document_one_of_them() -> None:
    served = Served(files={"a.md": "Fine."})
    assert "one of them" in await served.refused("check")
    assert "one of them" in await served.refused("check", text="Fine.", document="a.md")
    assert "b.md" in await served.refused("check", document="b.md")


# Learning.


@pytest.mark.anyio
async def test_learn_records_the_edits_since_the_draft_with_their_reason() -> None:
    draft = "## Status\n\nWe genuinely ship it.\n\nIt reports weekly.\n"
    edited = "## Status\n\nWe ship it.\n\nIt reports weekly.\n"
    served = Served(files={"a.md": edited}, baselines=drafted(draft))
    errored, report, _ = await served.call(
        "learn", document="a.md", reason="plainer", tags=["word-choice"]
    )
    assert not errored
    assert (report["pairs"], report["added"], report["read_as"]) == (1, 1, "note")
    assert (report["rule"], report["rule_added"], report["questions"]) == (None, False, [])
    assert (report["removed"], report["pinned"], report["consolidated"]) == ([], [], None)
    recorded = served.store.pairs.items
    assert [(pair.before, pair.after) for pair in recorded] == [
        ("We genuinely ship it.", "We ship it.")
    ]
    assert recorded[0].reason == Reason(text="plainer", tags=frozenset({"word-choice"}))
    assert recorded[0].channel is Channel.FILE_EDIT
    assert served.workspace.baselines["a.md"].learned_at == WHEN
    assert served.workspace.baselines["a.md"].text == edited


@pytest.mark.anyio
async def test_learn_and_consolidate_report_what_the_model_judged_and_what_waits() -> None:
    prose = RULES + "\n## Say the Thing\n\nDelete the sentence.\n"
    served = Served(
        files={"old.md": "Here is the thing: we ship.\n", "new.md": "We ship.\n"},
        voices={"mine": store(prose)},
        answers=lambda _system, prompt: verdicts(prompt, lambda tag, _title: tag == "before"),
    )
    errored, report, _ = await served.call("learn", document="new.md", before="old.md")
    assert not errored
    assert (report["judged"], report["waiting"], report["uncounted"]) == (1, 0, None)
    assert served.store.voice.rules.section("Say the Thing").data.evidence.supporting == 1
    served.store.pairs.append([Pair("Here is one: we test.", "We test.", Channel.FILE_EDIT, WHEN)])
    errored, report, _ = await served.call("consolidate")
    assert not errored
    assert (report["judged"], report["waiting"]) == (1, 0)


@pytest.mark.anyio
async def test_learn_takes_a_before_and_an_after_from_the_workspace() -> None:
    served = Served(files={"old.md": "We utilize it.\n", "new.md": "We use it.\n"})
    errored, report, _ = await served.call("learn", document="new.md", before="old.md")
    assert not errored
    assert (report["pairs"], report["read_as"]) == (1, None)
    [pair] = served.store.pairs.items
    assert (pair.before, pair.after, pair.channel) == (
        "We utilize it.",
        "We use it.",
        Channel.BEFORE_AFTER,
    )
    assert dict(pair.context) == {"before": "old.md", "after": "new.md"}


@pytest.mark.anyio
async def test_learn_refuses_a_bad_tag_a_missing_file_and_a_file_the_server_never_wrote() -> None:
    served = Served(files={"a.md": "Edited.", "b.md": "Mine."})
    assert "tag" in await served.refused("learn", document="a.md", tags=["Bad Tag"])
    assert "no file" in await served.refused("learn", document="new.md", before="nope.md")
    assert "no baseline" in await served.refused("learn", document="b.md")
    assert served.store.pairs.items == []


@pytest.mark.anyio
async def test_learn_reports_the_phrases_the_voice_could_ban() -> None:
    served = Served(files={"new.md": "We use it.\n", "old.md": "We utilize it.\n"})
    served.store.pairs.append(
        [
            Pair("We utilize a.", "We use a.", Channel.FILE_EDIT, WHEN),
            Pair("We utilize b.", "We use b.", Channel.FILE_EDIT, WHEN, reason=Reason(text="x")),
        ]
    )
    _, report, _ = await served.call("learn", document="new.md", before="old.md")
    assert report["candidates"] == [
        {
            "phrase": "utilize",
            "taken_out": 3,
            "alternatives": ["use"],
            "rule": None,
            "preference": False,
            "conflict": None,
        }
    ]


@pytest.mark.anyio
async def test_learn_and_answer_report_the_graduates_found_taken_out() -> None:
    gone = Graduation(Outcome.GRADUATED, "utilize", ("use",), "Learned Word Choices", 3, WHEN)
    served = Served(files={"old.md": "We utilize it.\n", "new.md": "We use it.\n"})
    served.store.graduations.append([gone])
    asked = Question("Was that this once?", ("p1",), WHEN)
    served.store.questions.append([asked])
    _, report, _ = await served.call("learn", document="new.md", before="old.md")
    # The record counts the learns that had taken the word out when it was noticed: this one.
    assert report["removed"] == [
        {
            "phrase": "utilize",
            "taken_out": 1,
            "alternatives": ["use"],
            "rule": "Learned Word Choices",
            "preference": False,
            "conflict": None,
        }
    ]
    assert [g.outcome for g in served.store.graduations.items] == [
        Outcome.GRADUATED,
        Outcome.REMOVED,
    ]
    _, report, _ = await served.call("answer", question=asked.id, tags=["this-once"])
    assert report["removed"] == []


@pytest.mark.anyio
async def test_learn_answer_and_consolidate_report_the_rules_the_person_edited_as_pinned() -> None:
    served = Served(files={"old.md": "We ship.\n", "new.md": "We ship it.\n"})
    edited = served.store.voice.rules.source.replace("A list.", "My list.")
    served.store.voice = voice_of(edited, settings=settings())
    essence = parse_essence("## Plain\n\nPlain.\n")
    served.store.voice = replace(voice_of(edited, settings=settings()), essence=essence)
    _, report, _ = await served.call("learn", document="new.md", before="old.md")
    assert (report["pinned"], report["pinned_claims"]) == (["Banned Words"], ["Plain"])
    asked = Question("Was that this once?", ("p1",), WHEN)
    served.store.questions.append([asked])
    mine = voice_of(edited.replace("My list.", "Mine."), settings=settings())
    served.store.voice = replace(mine, essence=served.store.voice.essence)
    _, report, _ = await served.call("answer", question=asked.id, tags=["this-once"])
    assert report["pinned"] == []
    blunt = served.store.voice.rules.source + "\n## Blunt\n\nSay it.\n"
    blunt_voice = voice_of(blunt, settings=settings(judgments=0))
    served.store.voice = replace(blunt_voice, essence=served.store.voice.essence)
    _, report, _ = await served.call("consolidate")
    assert report["pinned"] == ["Blunt"]


@pytest.mark.anyio
async def test_a_call_that_never_asks_the_model_never_builds_one() -> None:
    # conftest names a Claude Code that isn't there: the real backend can't be built.
    def unbuildable(given: Settings) -> FakeModel:
        return BACKENDS["claude-code"](given)  # type: ignore[return-value]

    draft = "## Status\n\nWe genuinely ship it.\n"
    served = Served(
        files={
            "a.md": "## Status\n\nWe ship it.\n",
            "old.md": "We utilize a.\n",
            "new.md": "We use a.\n",
        },
        baselines=drafted(draft),
        voices={"mine": FakeVoiceStore(voice_of(RULES, settings=Settings(name="mine", replays=0)))},
        model=unbuildable,
    )
    errored, report, _ = await served.call("learn", document="a.md", tags=["this-once"])
    assert not errored
    assert report["pairs"] == 1
    errored, _, _ = await served.call("consolidate")
    assert not errored
    message = await served.refused("learn", document="new.md", before="old.md", reason="plainer")
    assert "Claude Code" in message
    assert [pair.after for pair in served.store.pairs.items] == ["We ship it."]


@pytest.mark.anyio
async def test_a_model_that_cant_be_built_from_the_settings_is_refused_where_its_asked() -> None:
    def refusing(given: Settings) -> FakeModel:
        raise ValueError(f"effort must be one of low, medium, high, not {given.effort!r}")

    served = Served(
        files={"old.md": "We utilize a.\n", "new.md": "We use a.\n"},
        voices={
            "mine": FakeVoiceStore(voice_of(RULES, settings=Settings(name="mine", effort="x")))
        },
        model=refusing,
    )
    message = await served.refused("learn", document="new.md", before="old.md", reason="plainer")
    assert "the model can't be built: effort must be" in message
    assert served.store.pairs.items == []


@pytest.mark.anyio
async def test_answer_keeps_the_answer_to_an_open_question() -> None:
    served = Served()
    asked = Question("Was that this once?", ("p1",), WHEN, rule="Banned Words")
    served.store.questions.append([asked])
    errored, report, _ = await served.call("answer", question=asked.id, tags=["this-once"])
    assert not errored
    # Tags alone are acted on without the model, and `read_as` is the model's reading.
    assert (report["question"], report["read_as"], report["rule"]) == (asked.id, None, None)
    kept = served.store.questions.items
    assert isinstance(kept[-1], Answer)
    assert (kept[-1].question, kept[-1].reason) == (asked.id, Reason(tags=frozenset({"this-once"})))


@pytest.mark.anyio
async def test_answer_needs_a_reason_and_an_open_question() -> None:
    served = Served()
    assert "needs a reason" in await served.refused("answer", question="q1")
    assert "no question 'q1'" in await served.refused("answer", question="q1", reason="once")
    assert served.store.questions.items == []


@pytest.mark.anyio
async def test_consolidate_graduates_the_candidates_and_reports_them() -> None:
    served = Served(voices={"mine": store(replays=0)})
    served.store.pairs.append(
        [
            Pair("We utilize a.", "We use a.", Channel.FILE_EDIT, WHEN),
            Pair("We utilize b.", "We use b.", Channel.BEFORE_AFTER, WHEN),
            Pair("We utilize c.", "We use c.", Channel.FILE_EDIT, WHEN, reason=Reason(text="x")),
        ]
    )
    errored, report, _ = await served.call("consolidate")
    assert not errored
    assert report["graduated"] == [
        {
            "phrase": "utilize",
            "taken_out": 3,
            "alternatives": ["use"],
            "rule": "Learned Word Choices",
            "preference": False,
            "conflict": None,
        }
    ]
    assert (report["vetoed"], report["removed"], report["skipped"], report["candidates"]) == (
        [],
        [],
        {},
        [],
    )
    assert 'word = "utilize"' in served.store.voice.rules.source
    assert served.model.calls == []


@pytest.mark.anyio
async def test_the_gate_asks_the_model_built_from_the_voice_when_it_runs() -> None:
    served = Served(answers=lambda _system, _prompt: "We use it.\n")
    served.store.pairs.append(
        [
            Pair("We utilize a.", "We use a.", Channel.FILE_EDIT, WHEN),
            Pair("We utilize b.", "We use b.", Channel.BEFORE_AFTER, WHEN),
            Pair("We utilize c.", "We use c.", Channel.FILE_EDIT, WHEN, reason=Reason(text="x")),
        ]
    )
    errored, report, _ = await served.call("consolidate")
    assert not errored
    assert len(report["graduated"]) + len(report["vetoed"]) == 1
    assert len(served.model.calls) == 3
    assert served.settings_seen == [settings()]


@pytest.mark.anyio
async def test_consolidate_with_nothing_to_do_says_so() -> None:
    served = Served()
    errored, report, _ = await served.call("consolidate")
    assert not errored
    assert report["graduated"] == []
    assert report["candidates"] == []


# The voice.


@pytest.mark.anyio
async def test_voice_shows_each_layer_and_the_open_questions() -> None:
    served = Served()
    asked = Question("Was that this once?", ("p1",), WHEN, rule="Banned Words")
    answered = Question("And this?", ("p2",), WHEN)
    served.store.questions.append(
        [asked, answered, Answer(answered.id, Reason(tags=frozenset({"this-once"})), WHEN)]
    )
    served.store.pairs.append([Pair("a", "b", Channel.FILE_EDIT, WHEN)])
    errored, report, _ = await served.call("voice")
    assert not errored
    assert report == {
        "name": "mine",
        "voices": ["mine"],
        "settings": {
            "name": "mine",
            "graduate_after": 3,
            "model": None,
            "effort": None,
            "cut_pass": True,
            "read_reasons": False,
            "ask_broken_rules": True,
            "count_bans": True,
            "count_swaps": True,
            "graduation": "manual",
            "replays": 4,
            "judgments": 20,
            "inferences": 0,
        },
        "rules": [
            {
                "title": "Banned Words",
                "pinned": False,
                "banned": 1,
                "evidence": {"supporting": 0, "against": 0, "own": 0},
            }
        ],
        "essence": [],
        "examples": False,
        "pairs": 1,
        "questions": [{"id": asked.id, "text": "Was that this once?", "rule": "Banned Words"}],
        "preferences": [],
        "uncounted": None,
    }


@pytest.mark.anyio
async def test_voice_shows_the_rest_when_the_preferences_cant_be_read() -> None:
    class Damaged(MemoryLog[Inference]):
        def read(self) -> list[Inference]:
            raise ValueError("preferences.jsonl, line 1: not valid JSON")

    served = Served(voices={"mine": store(inferences=5)})
    served.store.preferences = Damaged()
    errored, report, _ = await served.call("voice")
    assert not errored
    assert ([rule["title"] for rule in report["rules"]], report["preferences"]) == (
        ["Banned Words"],
        [],
    )
    assert "line 1: not valid JSON" in report["uncounted"]


@pytest.mark.anyio
async def test_learn_consolidate_and_voice_report_the_preferences_edits_show() -> None:
    rule = {"title": "Lead With the Point", "rule": "Put the conclusion first."}
    said = json.dumps({"preferences": [{"recorded": None, **rule, "edits": [1]}]})
    served = Served(
        answers=[said],
        voices={"mine": store("", inferences=5, graduate_after=1, replays=0, judgments=0)},
        files={"a.md": "Because of the rain, we wait.\n", "b.md": "We wait because of the rain.\n"},
    )
    shown = {**rule, "shown": 1, "against": 0}
    _, learned, _ = await served.call("learn", document="b.md", before="a.md")
    assert (learned["inferred"], learned["preferences"], learned["unread"]) == ([shown], [shown], 0)
    _, report, _ = await served.call("voice")
    assert report["preferences"] == [shown]
    _, done, _ = await served.call("consolidate")
    assert done["graduated"] == [
        {
            "phrase": rule["title"],
            "taken_out": 1,
            "alternatives": [],
            "rule": rule["title"],
            "preference": True,
            "conflict": None,
        }
    ]
    assert (done["preferences"], done["unread"]) == ([], 0)


@pytest.mark.anyio
async def test_voice_switches_the_voice_every_tool_uses() -> None:
    formal = FakeVoiceStore(voice_of("", settings=Settings(name="formal")))
    served = Served(answers=["Drafted.\n"], voices={"mine": store(), "formal": formal})
    errored, report, _ = await served.call("voice", name="formal")
    assert not errored
    assert (report["name"], report["voices"], report["rules"]) == ("formal", ["mine", "formal"], [])
    _, written, _ = await served.call("draft", document="a.md", request="a status")
    assert written["voice"] == "formal"
    assert served.settings_seen == [Settings(name="formal")]
    assert served.workspace.baselines["a.md"].voice == "formal"


@pytest.mark.anyio
async def test_switching_to_a_voice_that_cant_be_read_keeps_the_voice_in_use() -> None:
    class Broken(FakeVoiceStore):
        def load(self) -> Any:
            raise VoiceFormatError("voice.toml: not valid TOML")

    served = Served(voices={"mine": store(), "broken": Broken()})
    message = await served.refused("voice", name="broken")
    assert "not valid TOML" in message
    assert served.serving.active == "mine"
    errored, report, _ = await served.call("check", text="Fine.")
    assert not errored
    assert report["voice"] == "mine"


@pytest.mark.anyio
async def test_switching_to_a_voice_the_server_doesnt_have_is_refused_and_names_them() -> None:
    served = Served(voices={"mine": store(), "formal": store()})
    message = await served.refused("voice", name="casual")
    assert "no voice named 'casual'" in message
    assert "formal, mine" in message
    assert served.serving.active == "mine"


# The command line.


def voice_folder(root: Path, name: str, rules: str = RULES) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "WritingStyle.md").write_text(rules, encoding="utf-8")
    return folder


def test_the_command_line_names_the_voices_the_workspace_and_the_backend(tmp_path: Path) -> None:
    mine = voice_folder(tmp_path, "mine")
    formal = voice_folder(tmp_path, "formal")
    (formal / "voice.toml").write_text('name = "Formal"\n', encoding="utf-8")
    workspace = tmp_path / "docs"
    workspace.mkdir()
    serving = parse(["--voice", str(mine), "--voice", str(formal), "--workspace", str(workspace)])
    assert list(serving.voices) == ["mine", "Formal"]
    assert serving.active == "mine"
    assert isinstance(serving.workspace, FolderWorkspace)
    assert serving.workspace.root == workspace
    assert serving.model == ClaudeCodeModel.from_settings
    assert serving.now().tzinfo is not None
    api = parse(["--voice", str(mine), "--backend", "api"])
    assert api.model == ClaudeModel.from_settings
    assert isinstance(api.workspace, FolderWorkspace)
    assert api.workspace.root == Path()


def test_the_command_line_refuses_what_it_cant_serve(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mine = voice_folder(tmp_path, "mine")
    with pytest.raises(SystemExit):
        parse([])
    with pytest.raises(SystemExit):
        parse(["--voice", str(tmp_path / "nowhere")])
    assert "nowhere" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse(["--voice", str(mine), "--voice", str(mine)])
    assert "two voices named 'mine'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse(["--voice", str(mine), "--workspace", str(tmp_path / "nowhere")])
    assert "nowhere" in capsys.readouterr().err
    broken = voice_folder(tmp_path, "broken", rules="# Style\n\n```voice\nnot toml\n```\n")
    with pytest.raises(SystemExit):
        parse(["--voice", str(broken)])
    assert "broken" in capsys.readouterr().err


def test_main_serves_over_stdio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mine = voice_folder(tmp_path, "mine")
    runs: list[tuple[str, str]] = []

    def run(self: MCPServer, transport: str = "stdio", **_kwargs: Any) -> None:
        runs.append((self.name, transport))

    monkeypatch.setattr(MCPServer, "run", run)
    main(["--voice", str(mine)])
    assert runs == [("voice-learner", "stdio")]


def test_without_the_sdk_the_server_module_names_the_extra() -> None:
    # The console script is in every install; the SDK is an extra. The failure says which.
    script = "import sys; sys.modules['mcp'] = None; import voice_learner.adapters.mcp_server"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "pip install 'ai-voice-learner[mcp]'" in result.stderr.splitlines()[-1]


def test_the_console_script_starts_the_server() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)
    scripts = project["project"]["scripts"]
    assert scripts["voice-learner-mcp"] == "voice_learner.adapters.mcp_server:main"
    assert mcp_server.main.__module__ == "voice_learner.adapters.mcp_server"
    assert any(dep.startswith("mcp") for dep in project["project"]["optional-dependencies"]["mcp"])
