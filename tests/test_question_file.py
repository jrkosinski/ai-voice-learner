"""The question log on disk: questions.jsonl, questions and their answers appended in order."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from voice_learner.adapters.question_file import JsonlQuestionLog
from voice_learner.core.pairs import Reason
from voice_learner.core.questions import Answer, Question, QuestionFormatError
from voice_learner.core.reasons import Reading
from voice_learner.ports.questions import QuestionLog

WHEN = datetime(2026, 12, 7, 9, 30, tzinfo=UTC)
ASKED = Question("Was that this once?", ("a" * 16,), WHEN, rule="Banned Words")


def test_it_is_a_question_log(tmp_path: Path) -> None:
    log: QuestionLog = JsonlQuestionLog(tmp_path / "questions.jsonl")
    assert log.read() == []


def test_questions_and_answers_read_back_in_order_each_once(tmp_path: Path) -> None:
    log = JsonlQuestionLog(tmp_path / "voice" / "questions.jsonl")
    answered = Answer(ASKED.id, Reason(text="this once"), WHEN, Reading.ONE_OFF)
    assert log.append([ASKED]) == 1
    assert log.append([ASKED, answered]) == 1
    assert log.read() == [ASKED, answered]
    assert (
        len((tmp_path / "voice" / "questions.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    )


def test_a_bad_line_is_refused_with_the_file_and_its_number(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text('{"v": 1, "kind": "question"}\n', encoding="utf-8")
    with pytest.raises(QuestionFormatError, match=r"questions\.jsonl, line 1"):
        JsonlQuestionLog(path).read()


def test_a_write_cut_short_is_skipped_and_removed_by_the_next_append(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    log = JsonlQuestionLog(path)
    log.append([ASKED])
    with path.open("ab") as file:
        file.write(b'{"v": 1, "kind": "ans')
    assert log.read() == [ASKED]
    answered = Answer(ASKED.id, Reason(text="always"), WHEN)
    log.append([answered])
    assert log.read() == [ASKED, answered]
