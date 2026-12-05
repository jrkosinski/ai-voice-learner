"""The model port: what the core asks of a model, and the fake the tests use for one."""

import pytest

from fakes import FakeModel
from voice_learner.ports.model import (
    Completion,
    Model,
    ModelCutOffError,
    ModelError,
    ModelRefusedError,
    ModelRejectedError,
    ModelUnavailableError,
    Usage,
)


def test_the_fake_is_a_model_and_answers_in_order() -> None:
    model: Model = FakeModel(answers=["one", "two"])
    assert model.complete(system="rules", prompt="a").text == "one"
    assert model.complete(system="rules", prompt="b").text == "two"


def test_the_fake_keeps_every_request() -> None:
    model = FakeModel(answers=["one"])
    model.complete(system="rules", prompt="draft this")
    assert model.calls == [("rules", "draft this")]


def test_the_fake_can_answer_from_a_function() -> None:
    model = FakeModel(answers=lambda _system, prompt: prompt.upper())
    assert model.complete(system="", prompt="shout").text == "SHOUT"


def test_the_fake_refuses_a_call_it_wasnt_scripted_for() -> None:
    with pytest.raises(AssertionError, match="more than it was scripted"):
        FakeModel().complete(system="", prompt="extra")


def test_usage_adds_up() -> None:
    total = Usage(input_tokens=10, output_tokens=5, cache_read_tokens=100) + Usage(
        input_tokens=1, output_tokens=2, cache_write_tokens=50
    )
    assert total == Usage(
        input_tokens=11, output_tokens=7, cache_read_tokens=100, cache_write_tokens=50
    )


def test_usages_can_be_summed() -> None:
    assert sum([Usage(input_tokens=1), Usage(output_tokens=2)], Usage()) == Usage(1, 2)
    assert sum([Usage(input_tokens=1), Usage(output_tokens=2)]) == Usage(1, 2)


def test_usage_adds_only_to_usage() -> None:
    with pytest.raises(TypeError):
        _ = 5 + Usage()


def test_an_error_carries_what_the_call_used() -> None:
    assert ModelError("x").usage == Usage()
    assert ModelCutOffError("x", usage=Usage(output_tokens=9)).usage.output_tokens == 9
    assert ModelRefusedError("x", usage=Usage(input_tokens=3)).usage.input_tokens == 3


def test_the_fake_doesnt_use_up_the_callers_list() -> None:
    answers = ["one"]
    FakeModel(answers=answers).complete(system="", prompt="a")
    assert answers == ["one"]


def test_a_completion_names_the_model_that_answered() -> None:
    assert Completion(text="x", usage=Usage(), model="m").model == "m"


@pytest.mark.parametrize(
    "error", [ModelRefusedError, ModelCutOffError, ModelUnavailableError, ModelRejectedError]
)
def test_every_model_error_is_a_model_error(error: type[ModelError]) -> None:
    assert issubclass(error, ModelError)


def test_a_refusal_keeps_its_category() -> None:
    refused = ModelRefusedError("declined", category="cyber")
    assert refused.category == "cyber"
    assert ModelRefusedError("declined").category is None
