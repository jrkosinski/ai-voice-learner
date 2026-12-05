"""The Claude adapter, tested offline: requests go to a mock transport, never the network."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from voice_learner.adapters.claude import (
    DEFAULT_EFFORT,
    DEFAULT_MODEL,
    FALLBACK_BETA,
    MAX_TOKENS,
    ClaudeModel,
)
from voice_learner.core.voice import Settings
from voice_learner.ports.model import (
    Model,
    ModelCutOffError,
    ModelError,
    ModelRefusedError,
    ModelRejectedError,
    ModelUnavailableError,
    Usage,
)

RULES = "## 1. Fewer Words\n\nSay the thing.\n"


def message(**changes: Any) -> dict[str, Any]:
    """A Messages API response body, as Claude Opus 5.5 sends one."""
    body: dict[str, Any] = {
        "id": "msg_recorded",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "The rollout starts on Monday."},
        ],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 40,
            "output_tokens": 12,
            "cache_read_input_tokens": 3000,
            "cache_creation_input_tokens": 0,
        },
    }
    body.update(changes)
    return body


class Recorder:
    """A mock transport that answers with a recorded response and keeps the requests."""

    def __init__(self, answer: Callable[[httpx2.Request], httpx2.Response]) -> None:
        self.answer = answer
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        """Keep the request, and answer it."""
        self.requests.append(request)
        return self.answer(request)

    @property
    def body(self) -> dict[str, Any]:
        """The last request's JSON body."""
        result: dict[str, Any] = json.loads(self.requests[-1].content)
        return result


def claude(
    answer: Callable[[httpx2.Request], httpx2.Response], **options: Any
) -> tuple[ClaudeModel, Recorder]:
    recorder = Recorder(answer)
    client = anthropic.Anthropic(
        api_key="test-key-not-real",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
        max_retries=0,
    )
    return ClaudeModel(client=client, **options), recorder


def ok(**changes: Any) -> Callable[[httpx2.Request], httpx2.Response]:
    return lambda _request: httpx2.Response(200, json=message(**changes))


# The request.


def test_it_is_a_model() -> None:
    model: Model = claude(ok())[0]
    assert model.complete(system=RULES, prompt="Rewrite: it lands Monday.").text


def test_the_request_is_what_the_voice_needs() -> None:
    model, recorder = claude(ok())
    model.complete(system=RULES, prompt="Rewrite: it lands Monday.")
    body = recorder.body
    assert body["model"] == DEFAULT_MODEL == "claude-opus-5-5"
    assert body["max_tokens"] == MAX_TOKENS
    assert body["output_config"] == {"effort": DEFAULT_EFFORT}
    assert DEFAULT_EFFORT == "medium"
    assert body["messages"] == [{"role": "user", "content": "Rewrite: it lands Monday."}]
    assert "temperature" not in body
    assert "thinking" not in body


def test_the_system_prompt_is_cached() -> None:
    model, recorder = claude(ok())
    model.complete(system=RULES, prompt="x")
    assert recorder.body["system"] == [
        {"type": "text", "text": RULES, "cache_control": {"type": "ephemeral"}}
    ]


def test_a_refusal_falls_back_to_another_model_on_the_server() -> None:
    model, recorder = claude(ok())
    model.complete(system=RULES, prompt="x")
    assert recorder.body["fallbacks"] == "default"
    assert FALLBACK_BETA in recorder.requests[-1].headers["anthropic-beta"]


def test_a_voices_settings_choose_the_model_and_effort() -> None:
    recorder = Recorder(ok())
    client = anthropic.Anthropic(
        api_key="test-key-not-real",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
        max_retries=0,
    )
    settings = Settings(name="board", model="claude-sonnet-5-5", effort="high")
    ClaudeModel.from_settings(settings, client=client).complete(system=RULES, prompt="x")
    assert recorder.body["model"] == "claude-sonnet-5-5"
    assert recorder.body["output_config"] == {"effort": "high"}


def test_a_voice_naming_another_model_without_an_effort_sends_none() -> None:
    recorder = Recorder(ok())
    client = anthropic.Anthropic(
        api_key="test-key-not-real",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
        max_retries=0,
    )
    settings = Settings(name="old", model="claude-haiku-4-5")
    ClaudeModel.from_settings(settings, client=client).complete(system=RULES, prompt="x")
    assert "output_config" not in recorder.body


def test_a_voice_with_no_rules_yet_sends_no_system_prompt() -> None:
    model, recorder = claude(ok())
    model.complete(system="  \n", prompt="x")
    assert "system" not in recorder.body


def test_an_empty_prompt_is_rejected_before_any_call() -> None:
    model, recorder = claude(ok())
    with pytest.raises(ModelRejectedError, match="empty prompt"):
        model.complete(system=RULES, prompt=" ")
    assert recorder.requests == []


def test_settings_that_leave_the_model_out_get_the_defaults() -> None:
    recorder = Recorder(ok())
    client = anthropic.Anthropic(
        api_key="test-key-not-real",
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
        max_retries=0,
    )
    ClaudeModel.from_settings(Settings(name="default"), client=client).complete(
        system="", prompt="x"
    )
    assert recorder.body["model"] == DEFAULT_MODEL
    assert recorder.body["output_config"] == {"effort": DEFAULT_EFFORT}


# The answer.


def test_the_answer_is_the_text_and_thinking_is_left_out() -> None:
    model, _ = claude(
        ok(
            content=[
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": "One. "},
                {"type": "text", "text": "Two."},
            ]
        )
    )
    assert model.complete(system=RULES, prompt="x").text == "One. Two."


def test_the_usage_is_reported_cache_included() -> None:
    model, _ = claude(ok())
    assert model.complete(system=RULES, prompt="x").usage == Usage(
        input_tokens=40, output_tokens=12, cache_read_tokens=3000, cache_write_tokens=0
    )


def test_cache_counts_the_api_leaves_out_are_zero() -> None:
    model, _ = claude(ok(usage={"input_tokens": 5, "output_tokens": 1}))
    assert model.complete(system=RULES, prompt="x").usage == Usage(input_tokens=5, output_tokens=1)


def iteration(kind: str, model: str, output: int) -> dict[str, Any]:
    return {
        "type": kind,
        "model": model,
        "input_tokens": 40,
        "output_tokens": output,
        "cache_read_input_tokens": 3000,
        "cache_creation_input_tokens": 0,
    }


def test_the_usage_counts_every_attempt_when_a_fallback_answered() -> None:
    usage = {
        "input_tokens": 40,
        "output_tokens": 300,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "iterations": [
            iteration("message", "claude-opus-5-5", 800),
            iteration("fallback_message", "claude-opus-4-8", 300),
        ],
    }
    model, _ = claude(ok(model="claude-opus-4-8", usage=usage))
    assert model.complete(system=RULES, prompt="x").usage == Usage(
        input_tokens=80, output_tokens=1100, cache_read_tokens=6000, cache_write_tokens=0
    )


def test_the_model_that_answered_is_named_a_fallback_included() -> None:
    model, _ = claude(ok(model="claude-opus-4-8"))
    assert model.complete(system=RULES, prompt="x").model == "claude-opus-4-8"


REFUSED_TWICE = {
    "input_tokens": 40,
    "output_tokens": 0,
    "iterations": [
        iteration("message", "claude-opus-5-5", 20),
        iteration("fallback_message", "claude-opus-4-8", 10),
    ],
}


@pytest.mark.parametrize("category", ["cyber", None])
def test_a_refusal_the_fallback_declined_too_is_an_error_with_its_category_and_cost(
    category: str | None,
) -> None:
    details = {"type": "refusal", "category": category, "explanation": "declined"}
    model, _ = claude(
        ok(stop_reason="refusal", stop_details=details, content=[], usage=REFUSED_TWICE)
    )
    with pytest.raises(ModelRefusedError, match="so did the fallback") as refused:
        model.complete(system=RULES, prompt="x")
    assert refused.value.category == category
    assert refused.value.usage.output_tokens == 30


def test_a_refusal_with_no_fallback_run_doesnt_claim_one() -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": "declined"}
    model, _ = claude(ok(stop_reason="refusal", stop_details=details, content=[]))
    with pytest.raises(ModelRefusedError) as refused:
        model.complete(system=RULES, prompt="x")
    assert "fallback" not in str(refused.value)


def test_a_refusal_whose_fallback_was_busy_is_worth_trying_again() -> None:
    details = {
        "type": "refusal",
        "category": "cyber",
        "explanation": "declined",
        "recommended_model": "claude-opus-4-8",
    }
    model, _ = claude(ok(stop_reason="refusal", stop_details=details, content=[]))
    with pytest.raises(ModelUnavailableError, match="claude-opus-4-8"):
        model.complete(system=RULES, prompt="x")


def test_a_refusal_with_no_details_has_no_category() -> None:
    model, _ = claude(ok(stop_reason="refusal", content=[]))
    with pytest.raises(ModelRefusedError) as refused:
        model.complete(system=RULES, prompt="x")
    assert refused.value.category is None


def test_an_answer_cut_off_at_the_length_limit_is_an_error_with_its_cost() -> None:
    model, _ = claude(ok(stop_reason="max_tokens"))
    with pytest.raises(ModelCutOffError) as cut:
        model.complete(system=RULES, prompt="x")
    assert cut.value.usage.output_tokens == 12


def test_an_answer_cut_off_by_the_context_window_is_a_cut_off() -> None:
    model, _ = claude(ok(stop_reason="model_context_window_exceeded"))
    with pytest.raises(ModelCutOffError, match="context window"):
        model.complete(system=RULES, prompt="x")


@pytest.mark.parametrize("stop", ["pause_turn", "tool_use"])
def test_a_stop_the_adapter_doesnt_expect_is_an_error(stop: str) -> None:
    model, _ = claude(ok(stop_reason=stop))
    with pytest.raises(ModelError, match=stop):
        model.complete(system=RULES, prompt="x")


def test_an_answer_with_no_text_is_an_error() -> None:
    model, _ = claude(ok(content=[{"type": "thinking", "thinking": "", "signature": "s"}]))
    with pytest.raises(ModelError, match="no text"):
        model.complete(system=RULES, prompt="x")


def test_a_stop_sequence_is_a_finished_answer() -> None:
    model, _ = claude(ok(stop_reason="stop_sequence", stop_sequence="END"))
    assert model.complete(system=RULES, prompt="x").text


# Failures.


def error(status: int, kind: str) -> Callable[[httpx2.Request], httpx2.Response]:
    body = {"type": "error", "error": {"type": kind, "message": f"recorded {kind}"}}
    return lambda _request: httpx2.Response(status, json=body)


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (429, "rate_limit_error"),
        (500, "api_error"),
        (529, "overloaded_error"),
        (408, "timeout_error"),
    ],
)
def test_a_failure_worth_retrying_later_is_unavailable(status: int, kind: str) -> None:
    model, _ = claude(error(status, kind))
    with pytest.raises(ModelUnavailableError, match=str(status)):
        model.complete(system=RULES, prompt="x")


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
    ],
)
def test_a_request_the_api_wont_take_is_rejected(status: int, kind: str) -> None:
    model, _ = claude(error(status, kind))
    with pytest.raises(ModelRejectedError, match=str(status)):
        model.complete(system=RULES, prompt="x")


def test_a_network_failure_is_unavailable() -> None:
    def fail(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route", request=request)

    model, _ = claude(fail)
    with pytest.raises(ModelUnavailableError):
        model.complete(system=RULES, prompt="x")


CREDENTIAL_VARIABLES = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_CONFIG_DIR",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_IDENTITY_TOKEN",
    "ANTHROPIC_IDENTITY_TOKEN_FILE",
    "ANTHROPIC_SERVICE_ACCOUNT_ID",
    "ANTHROPIC_WORKSPACE_ID",
)


@pytest.fixture
def no_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in CREDENTIAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.mark.usefixtures("no_credentials")
def test_no_credentials_is_rejected_before_any_call_saying_how_to_add_them() -> None:
    recorder = Recorder(ok())
    client = anthropic.Anthropic(
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
        max_retries=0,
    )
    with pytest.raises(ModelRejectedError, match="ANTHROPIC_API_KEY"):
        ClaudeModel(client=client).complete(system=RULES, prompt="x")
    assert recorder.requests == []


@pytest.mark.usefixtures("no_credentials")
def test_a_profile_that_doesnt_exist_is_rejected_saying_how_to_add_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_PROFILE", "nosuch")
    with pytest.raises(ModelRejectedError, match="ANTHROPIC_API_KEY"):
        ClaudeModel()


def test_a_request_the_sdk_wont_send_is_rejected_saying_why() -> None:
    model, recorder = claude(ok(), model="claude-opus-4-0", max_tokens=64000)
    with pytest.raises(ModelRejectedError, match="couldn't be made"):
        model.complete(system=RULES, prompt="x")
    assert recorder.requests == []


def test_a_response_the_sdk_cant_read_is_a_model_error() -> None:
    model, _ = claude(lambda _request: httpx2.Response(200, content=b"not json"))
    with pytest.raises(ModelError):
        model.complete(system=RULES, prompt="x")


@pytest.mark.parametrize("effort", ["", "extreme", "MEDIUM"])
def test_an_effort_claude_doesnt_know_is_refused_before_any_call(effort: str) -> None:
    with pytest.raises(ValueError, match="effort"):
        claude(ok(), effort=effort)


def test_a_voices_unknown_effort_is_refused_by_the_adapter() -> None:
    with pytest.raises(ValueError, match="effort"):
        ClaudeModel.from_settings(
            Settings(name="x", effort="extreme"), client=anthropic.Anthropic(api_key="x")
        )


@pytest.mark.parametrize(
    ("raised", "expected"),
    [
        (anthropic.CredentialsError("the token expired"), ModelRejectedError),
        (anthropic.AnthropicError("something else"), ModelError),
    ],
)
def test_an_sdk_error_raised_on_the_way_is_a_model_error(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, expected: type[ModelError]
) -> None:
    model, _ = claude(ok())

    def fail(**_kwargs: Any) -> None:
        raise raised

    monkeypatch.setattr(model._client.beta.messages, "create", fail)
    with pytest.raises(expected):
        model.complete(system=RULES, prompt="x")
