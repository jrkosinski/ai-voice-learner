"""PRELUDE's simulated user: it judges the agent's text against its hidden preference, and edits."""

from dataclasses import dataclass, field

import pytest

from voice_eval.prelude.failures import UnfinishedError
from voice_eval.prelude.tasks import SUMMARIZATION, SYSTEM, Message
from voice_eval.prelude.user import SimulatedUser
from voice_learner.ports.model import Completion, ModelCutOffError, Usage

MESSAGE = Message(source="wikipedia", preference="bullet points", article="The article.")


@dataclass
class Scripted:
    """A model that answers from a script and counts one output token per call."""

    answers: list[str]
    calls: list[tuple[str, str]] = field(default_factory=list)

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Answer the next scripted text."""
        self.calls.append((system, prompt))
        return Completion(self.answers.pop(0), Usage(output_tokens=1), "user-model")


@pytest.mark.parametrize(
    "judgement", ["Yes.", "yes", "**Yes**, it fits.", "_Yes_, it fits.", "YES - good"]
)
def test_a_yes_accepts_the_text_as_written(judgement: str) -> None:
    model = Scripted([judgement])
    edit = SimulatedUser(model, SUMMARIZATION).edit(MESSAGE, "The summary.")
    assert (edit.text, edit.accepted, edit.judgement) == ("The summary.", True, judgement)
    assert edit.model == "user-model"
    assert edit.usage.output_tokens == 1
    assert model.calls == [
        (
            SYSTEM,
            SUMMARIZATION.judge.format(
                article="The article.", text="The summary.", preference="bullet points"
            ),
        )
    ]


@pytest.mark.parametrize(
    "judgement", ["No.", "No, it needs bullets. Yes or no: no.", "Eyes on the format: no", "Maybe"]
)
def test_anything_but_a_yes_first_gets_the_text_revised(judgement: str) -> None:
    model = Scripted([judgement, "  - The summary.\n"])
    edit = SimulatedUser(model, SUMMARIZATION).edit(MESSAGE, "The summary.")
    assert (edit.text, edit.accepted, edit.judgement) == ("- The summary.", False, judgement)
    assert edit.usage.output_tokens == 2
    assert model.calls[1] == (
        SYSTEM,
        SUMMARIZATION.revise.format(text="The summary.", preference="bullet points"),
    )


def test_a_revision_that_fails_keeps_the_verdict_and_what_both_calls_used() -> None:
    class Failing(Scripted):
        def complete(self, *, system: str, prompt: str) -> Completion:
            """Judge, then fail to revise."""
            if self.calls:
                raise ModelCutOffError("cut off", usage=Usage(output_tokens=4))
            return super().complete(system=system, prompt=prompt)

    with pytest.raises(UnfinishedError, match="cut off") as failed:
        SimulatedUser(Failing(["No."]), SUMMARIZATION).edit(MESSAGE, "The summary.")
    assert (failed.value.judgement, failed.value.usage.output_tokens) == ("No.", 5)
