"""The model port on Claude, through Anthropic's Python SDK."""

from __future__ import annotations

from typing import Literal, TypeGuard, get_args

import anthropic
from anthropic.types.beta import (
    BetaMessage,
    BetaMessageParam,
    BetaOutputConfigParam,
    BetaTextBlockParam,
)

from voice_learner.core.voice import Settings
from voice_learner.ports.model import (
    Completion,
    ModelCutOffError,
    ModelError,
    ModelRefusedError,
    ModelRejectedError,
    ModelUnavailableError,
    Usage,
)

type Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORTS: tuple[str, ...] = get_args(Effort.__value__)

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT: Effort = "medium"
MAX_TOKENS = 16000
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Statuses worth trying again later: a timeout, a conflict, the rate limit, and every server error.
RETRYABLE = frozenset({408, 409, 429})

NO_CREDENTIALS = "no Claude credentials: set ANTHROPIC_API_KEY, or sign in with `ant auth login`"


def is_effort(value: object) -> TypeGuard[Effort]:
    """Say whether a value is an effort level Claude takes."""
    return value in EFFORTS


class ClaudeModel:
    """A `Model` that asks Claude.

    The system prompt (a voice's rules) is the same on every call for a voice and runs to thousands
    of tokens, and it's marked for caching: a cached read costs a tenth of a fresh one. A voice
    with no rules yet sends none. `effort` sets how hard Claude thinks; Claude Opus 5.5 thinks as
    it sees fit within that, and other models keep their own defaults. Effort is sent for the
    default model, or when a voice sets one; models that don't take it are left without.

    If Claude declines a request, the API runs it again on a fallback model it picks by the
    refusal's category (`fallbacks: "default"`). A refusal reaches the caller only when the fallback
    declined too, or when there was none to run. When the fallback was too busy to run, the call is
    worth trying again, and the error says so.

    Credentials come from the environment, the way the SDK finds them: `ANTHROPIC_API_KEY`,
    `ANTHROPIC_AUTH_TOKEN` or an `ant auth login` profile. Requests the SDK can retry, it retries.
    No exception from the SDK gets past this class; every failure is a `ModelError`.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        effort: str | None = DEFAULT_EFFORT,
        max_tokens: int = MAX_TOKENS,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        """Set up a Claude model; nothing is sent until the first call."""
        if effort is not None and not is_effort(effort):
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, not {effort!r}")
        self.model = model
        self.effort: Effort | None = effort
        self.max_tokens = max_tokens
        if client is None:
            try:
                client = anthropic.Anthropic()
            except anthropic.CredentialsError as error:
                raise ModelRejectedError(f"{NO_CREDENTIALS} ({error})") from error
        self._client = client

    @classmethod
    def from_settings(
        cls, settings: Settings, *, client: anthropic.Anthropic | None = None
    ) -> ClaudeModel:
        """A Claude model as a voice's settings ask for, with defaults for what they leave out."""
        model = settings.model or DEFAULT_MODEL
        effort = settings.effort
        if effort is None and model == DEFAULT_MODEL:
            effort = DEFAULT_EFFORT
        return cls(model=model, effort=effort, client=client)

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Ask Claude, and return its text, or raise the `ModelError` that says what went wrong."""
        if not prompt.strip():
            raise ModelRejectedError("an empty prompt asks for nothing")
        client = self._client
        if client.api_key is None and client.auth_token is None and client.credentials is None:
            raise ModelRejectedError(NO_CREDENTIALS)
        response = self._send(system, prompt)
        if not isinstance(response, BetaMessage):
            # The SDK hands back the body as it came when it isn't a message it can read.
            raise ModelError(f"Claude's answer couldn't be read: {str(response)[:200]!r}")
        usage = _usage(response)
        self._check_stop(response, usage)
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text.strip():
            raise ModelError("Claude's answer had no text in it", usage=usage)
        return Completion(text=text, usage=usage, model=response.model)

    def _send(self, system: str, prompt: str) -> BetaMessage:
        rules: list[BetaTextBlockParam] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
        messages: list[BetaMessageParam] = [{"role": "user", "content": prompt}]
        output_config: BetaOutputConfigParam = {"effort": self.effort} if self.effort else {}
        try:
            return self._client.beta.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=rules if system.strip() else anthropic.omit,
                messages=messages,
                output_config=output_config or anthropic.omit,
                betas=[FALLBACK_BETA],
                fallbacks="default",
            )
        except anthropic.CredentialsError as error:
            raise ModelRejectedError(f"{NO_CREDENTIALS} ({error})") from error
        except anthropic.APIConnectionError as error:
            raise ModelUnavailableError(f"Claude couldn't be reached: {error}") from error
        except anthropic.APIStatusError as error:
            status = error.status_code
            message = f"Claude answered {status}: {error.message}"
            if status in RETRYABLE or status >= 500:
                raise ModelUnavailableError(message) from error
            raise ModelRejectedError(message) from error
        except anthropic.AnthropicError as error:
            raise ModelError(f"Claude's SDK failed: {error}") from error
        except (TypeError, ValueError) as error:
            # The SDK checks a request before sending it, and raises these when it won't send one.
            raise ModelRejectedError(f"the request couldn't be made: {error}") from error

    @staticmethod
    def _check_stop(response: BetaMessage, usage: Usage) -> None:
        stop = response.stop_reason
        if stop == "refusal":
            details = response.stop_details
            iterations = response.usage.iterations or []
            fallback_ran = any(step.type == "fallback_message" for step in iterations)
            if details is not None and details.recommended_model and not fallback_ran:
                raise ModelUnavailableError(
                    f"Claude declined, and the fallback ({details.recommended_model}) was too "
                    "busy to try; the same call may work later",
                    usage=usage,
                )
            message = (
                "Claude declined, and so did the fallback" if fallback_ran else "Claude declined"
            )
            category = details.category if details is not None else None
            raise ModelRefusedError(message, category=category, usage=usage)
        if stop == "max_tokens":
            raise ModelCutOffError("the answer reached the token limit unfinished", usage=usage)
        if stop == "model_context_window_exceeded":
            raise ModelCutOffError("the answer filled the model's context window", usage=usage)
        if stop not in ("end_turn", "stop_sequence"):
            raise ModelError(f"Claude stopped with {stop!r}, which isn't an answer", usage=usage)


def _usage(response: BetaMessage) -> Usage:
    """The tokens a call used, across every attempt when a fallback ran."""
    reported = response.usage
    if not reported.iterations:
        return Usage(
            input_tokens=reported.input_tokens,
            output_tokens=reported.output_tokens,
            cache_read_tokens=reported.cache_read_input_tokens or 0,
            cache_write_tokens=reported.cache_creation_input_tokens or 0,
        )
    return sum(
        (
            Usage(
                input_tokens=step.input_tokens,
                output_tokens=step.output_tokens,
                cache_read_tokens=step.cache_read_input_tokens or 0,
                cache_write_tokens=step.cache_creation_input_tokens or 0,
            )
            for step in reported.iterations
        ),
        Usage(),
    )
