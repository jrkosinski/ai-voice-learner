"""A model that's Claude Code run headless: `claude -p` on the person's own Claude login.

It answers on the person's subscription and counts against its usage limit, where `ClaudeModel`
needs an API key and bills per token. Each call runs one `claude -p` in an empty folder of its own:
the system prompt read from a file there, in place of Claude Code's own; no tools and no MCP
servers; the user's and the project's settings ignored (`--restricted`); no session saved. The
prompt goes in on stdin and the JSON result comes back.

The call's environment keeps only the login. Every `ANTHROPIC_` variable goes, a key or a gateway
Claude Code would bill over the login, and every `CLAUDE` one, which could send it to another
provider, change its effort, or tie it to a Claude Code session the caller runs in. Only
`CLAUDE_CODE_OAUTH_TOKEN`, the login in CI from `claude setup-token`, and `CLAUDE_CONFIG_DIR`, where
the login is kept, stay.

The binary is the one `VOICE_LEARNER_CLAUDE_CODE` names, or the newest that runs of `claude` on the
PATH and the one inside the VS Code extension. Claude Code adds a few hundred tokens of its own to
every call, and spends a few more on a small model for its housekeeping; the usage reported is the
main model's.

Every failure is a `ModelError`, as the port has them, read from the result's stop reason, its
error code and its HTTP status, in that order: a refusal; an answer cut off; a request refused as
made, which won't pass if tried again (no Claude Code, not logged in, a model that isn't there);
or unavailable for now (the usage limit, an outage, a timeout, an answer that isn't JSON).
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from voice_learner.adapters.claude import DEFAULT_EFFORT, DEFAULT_MODEL, EFFORTS, Effort, is_effort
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

BINARY = "VOICE_LEARNER_CLAUDE_CODE"
EXTENSION = "anthropic.claude-code-*/resources/native-binary/claude"
NO_CLAUDE_CODE = (
    f"Claude Code isn't installed: put `claude` on the PATH, or name its binary in {BINARY}"
)
# What the call keeps of the caller's Claude variables: the login, and where it's kept.
KEPT = frozenset({"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"})
# Statuses and error types that say the request itself was wrong: trying again won't help.
REJECTED_STATUSES = frozenset({400, 401, 403, 404, 413, 422})
REJECTED_TYPES = frozenset(
    {
        "authentication_error",
        "permission_error",
        "not_found_error",
        "invalid_request_error",
        "request_too_large",
    }
)
# Claude Code's own error codes, by what they mean for the call.
REFUSED_CODES = frozenset({"safety_monitor_blocked", "dlp_request_denied"})
CUT_OFF_CODES = frozenset({"max_output_tokens", "message_over_context_limit"})
REJECTED_CODES = frozenset(
    {
        "stored_login_refused",
        "oauth_refresh_store_refused",
        "api_key_auth_disabled",
        "org_disabled_credential",
        "invalid_credential_header",
        "provider_credentials",
        "gateway_signin_required",
        "gateway_session_expired",
        "model_requires_usage_credits",
        "long_context_credits_required",
        "claude_code_version_too_old",
        "effort_requires_thinking",
        "field_not_granted",
        "no_allowed_fallback",
        "model_substitution_disabled",
        "consent_unanswered",
        "unattended_start_unconfirmed",
    }
)
NOT_LOGGED_IN = re.compile(r"not logged in|/login", re.IGNORECASE)
ANSWERS = frozenset({"end_turn", "stop_sequence"})


class ClaudeCodeModel:
    """A `Model` that runs Claude Code headless, on the person's own Claude login."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        effort: str | None = DEFAULT_EFFORT,
        binary: str | None = None,
        timeout: float = 900,
    ) -> None:
        """Find Claude Code and set the model up; nothing runs until the first call."""
        if effort is not None and not is_effort(effort):
            raise ValueError(f"effort must be one of {', '.join(EFFORTS)}, not {effort!r}")
        self.model = model
        self.effort: Effort | None = effort
        self.binary = binary or find_binary()
        self.timeout = timeout

    @classmethod
    def from_settings(cls, settings: Settings, *, binary: str | None = None) -> ClaudeCodeModel:
        """Claude Code as a voice's settings ask for, with defaults for what they leave out."""
        model = settings.model or DEFAULT_MODEL
        effort = settings.effort
        if effort is None and model == DEFAULT_MODEL:
            effort = DEFAULT_EFFORT
        return cls(model=model, effort=effort, binary=binary)

    def complete(self, *, system: str, prompt: str) -> Completion:
        """Ask Claude through Claude Code, and return its text, or raise the `ModelError`."""
        if not prompt.strip():
            raise ModelRejectedError("an empty prompt asks for nothing")
        with tempfile.TemporaryDirectory(prefix="voice-learner-") as folder:
            system_file = Path(folder) / "system.txt"
            system_file.write_text(system, encoding="utf-8")
            try:
                done = subprocess.run(
                    self._command(system_file),
                    input=prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    cwd=folder,
                    env=_environment(),
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as error:
                raise ModelUnavailableError(
                    f"Claude Code didn't answer within {self.timeout:g} seconds"
                ) from error
            except OSError as error:
                raise ModelRejectedError(
                    f"Claude Code at {self.binary} can't be run: {error.strerror}"
                ) from error
        return self._answer(done)

    def _command(self, system_file: Path) -> list[str]:
        command = [
            self.binary,
            "-p",
            "--output-format",
            "json",
            "--system-prompt-file",
            str(system_file),
            "--tools",
            "",
            "--restricted",
            "--strict-mcp-config",
            "--mcp-config",
            json.dumps({"mcpServers": {}}),
            "--no-session-persistence",
            "--model",
            self.model,
        ]
        if self.effort is not None:
            command += ["--effort", self.effort]
        return command

    def _answer(self, done: subprocess.CompletedProcess[str]) -> Completion:
        try:
            answer = json.loads(done.stdout)
        except ValueError:
            answer = None
        if not isinstance(answer, dict):
            said = (done.stderr or done.stdout).strip()[-500:] or "nothing"
            raise ModelUnavailableError(f"Claude Code didn't answer in JSON (it said: {said})")
        usage = _usage(answer.get("usage"))
        text = str(answer.get("result") or "")
        stop, code = answer.get("stop_reason"), answer.get("api_error")
        if stop == "refusal" or code in REFUSED_CODES:
            raise ModelRefusedError("Claude declined to answer", usage=usage)
        if stop in ("max_tokens", "model_context_window_exceeded") or code in CUT_OFF_CODES:
            raise ModelCutOffError("Claude's answer was cut off unfinished", usage=usage)
        if answer.get("is_error"):
            message = f"Claude Code: {_cause(answer, text)}"
            if (
                answer.get("api_error_status") in REJECTED_STATUSES
                or answer.get("api_error_type") in REJECTED_TYPES
                or code in REJECTED_CODES
                or NOT_LOGGED_IN.search(text)
            ):
                raise ModelRejectedError(message, usage=usage)
            raise ModelUnavailableError(message, usage=usage)
        if stop not in ANSWERS:
            raise ModelError(f"Claude stopped with {stop!r}, which isn't an answer", usage=usage)
        if not text.strip():
            raise ModelError("Claude's answer had no text in it", usage=usage)
        return Completion(text=text, usage=usage, model=self._answered_by(answer.get("modelUsage")))

    def _answered_by(self, models: object) -> str:
        """The model that answered: the main one, Claude Code's own small calls aside."""
        if not isinstance(models, dict):
            return self.model
        main = {name: data for name, data in models.items() if "haiku" not in str(name)}
        if not main:
            return self.model
        return str(max(main, key=lambda name: _count(main[name], "outputTokens")))


def find_binary() -> str:
    """The Claude Code binary: the one named, or the newest that runs on the PATH and in VS Code."""
    named = os.environ.get(BINARY)
    if named:
        if not (Path(named).is_file() and os.access(named, os.X_OK)):
            raise ModelRejectedError(f"Claude Code at {named} can't be run")
        return named
    extensions = Path.home() / ".vscode" / "extensions"
    candidates = [shutil.which("claude"), *(str(path) for path in extensions.glob(EXTENSION))]
    running = [found for found in candidates if found and _version(found)]
    if not running:
        raise ModelRejectedError(NO_CLAUDE_CODE)
    return max(running, key=_version)


def _environment() -> dict[str, str]:
    """The call's environment: the caller's, less anything that could bill or route elsewhere."""
    return {
        key: value
        for key, value in os.environ.items()
        if key in KEPT or not key.startswith(("ANTHROPIC_", "CLAUDE"))
    }


def _cause(answer: dict[str, Any], text: str) -> str:
    """What an error result says went wrong, from its text, its errors and its codes."""
    errors = answer.get("errors")
    parts = [
        text.strip(),
        "; ".join(str(error) for error in errors) if isinstance(errors, list) else "",
        str(answer.get("api_error") or answer.get("api_error_type") or ""),
    ]
    return "; ".join(part for part in parts if part) or str(
        answer.get("terminal_reason") or "an error"
    )


def _version(binary: str) -> tuple[int, ...]:
    """The binary's version, read again whenever the file changes."""
    try:
        changed = Path(binary).stat().st_mtime_ns
    except OSError:
        return ()
    return _version_at(binary, changed)


@functools.cache
def _version_at(binary: str, _changed: int) -> tuple[int, ...]:
    try:
        said = subprocess.run(
            [binary, "--version"], capture_output=True, text=True, timeout=30, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ()
    found = re.search(r"\d+(?:\.\d+)+", said)
    return tuple(int(part) for part in found.group(0).split(".")) if found else ()


def _usage(raw: object) -> Usage:
    data: dict[str, Any] = raw if isinstance(raw, dict) else {}
    return Usage(
        input_tokens=_count(data, "input_tokens"),
        output_tokens=_count(data, "output_tokens"),
        cache_read_tokens=_count(data, "cache_read_input_tokens"),
        cache_write_tokens=_count(data, "cache_creation_input_tokens"),
    )


def _count(data: object, key: str) -> int:
    value = data.get(key) if isinstance(data, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else 0
