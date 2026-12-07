# 0016: Claude Through Claude Code, on the Subscription

Decided 2026-12-07. Running the eval on the subscription by default, here and in Actions, was the
owner's choice.

## Decision

`ClaudeCodeModel` is a second adapter for the model port: Claude Code run headless (`claude -p`) on
the person's own Claude login, with no API key. Each call runs in an empty folder of its own, with:

- the system prompt from a file there, in place of Claude Code's own
- no tools (`--tools ""`), no MCP servers, and the user's and project's settings ignored
  (`--restricted`)
- no session saved, and the prompt on stdin
- an environment with every `ANTHROPIC_` and `CLAUDE` variable taken out, but the CI login
  (`CLAUDE_CODE_OAUTH_TOKEN`) and where the login is kept (`CLAUDE_CONFIG_DIR`)

The JSON result becomes a `Completion`, and each failure the port's error, read from the stop
reason, Claude Code's error code and the HTTP status, in that order: a refusal; an answer cut off; a
request refused as made, which won't pass if tried again (not logged in, a model that isn't there, a
binary that won't run); or one unavailable for now (the usage limit, an outage, a timeout, no JSON).
An answer with no text, or one that stopped short of an answer, is an error too, as with
`ClaudeModel`. It takes a voice's model and effort as `ClaudeModel` does. The binary is the one
`VOICE_LEARNER_CLAUDE_CODE` names, or the newest that runs on the PATH and in the VS Code extension.

The eval's `--backend` chooses between it, the default, and the API. The workflow's form has the
same choice; for the subscription it installs Claude Code at a pinned release and reads a token
from `claude setup-token` as `CLAUDE_CODE_OAUTH_TOKEN`, a secret of the `eval` environment.

## Why

- The owner has a subscription and no API key; the eval and the live checks shouldn't wait on one
- Claude Code is the supported way to use a subscription from code, headless and in CI
- Confining the call keeps the voice's system prompt the one the model sees, with no tools, no
  servers and none of the owner's own instructions, and no file written anywhere but its folder
- Taking API credentials, gateways and provider switches out of the call's environment keeps the
  subscription the one billed; taking a parent Claude Code session's variables out keeps its
  effort and its session out of the call. A session's `CLAUDE_EFFORT` got in, until the review
- The model port is one call; a second adapter is the design's reason for having it

## Consequences

- Runs count against the subscription's usage limit
- Claude Code adds a few hundred tokens of its own to every call, and spends a little on a small
  model for housekeeping; the usage reported is the main model's
- A Claude Code release can change its flags and its result's shape; the workflow pins one, and
  the adapter's tests run on a fake that answers in the shapes read from the binary
- A confined call leaves no entry in `~/.claude.json`: checked on the binary, before and after a
  call, after the review asked
