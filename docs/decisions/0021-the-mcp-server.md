# 0021: The MCP Server Is a Thin Adapter Over the Verbs

Decided 2026-12-11. Building the server before the Claude Code configuration that points at it,
and starting it from the checkout with uv, were the owner's choices.

## Decision

`voice_learner.adapters.mcp_server` serves the verbs as MCP tools over stdio, with the `mcp` SDK's
`MCPServer`: `draft`, `rewrite`, `check`, `learn` and `voice` as the plan has them, `answer` for
the questions the learner asks, and `consolidate` for graduating candidates when the voice's
graduation is manual. Each tool is a plain function that calls the core with what the server was
started with and returns a report, a frozen dataclass of plain values, which the SDK publishes as
the tool's output schema and sends back as structured content and as JSON text.

The server holds one or more voices by the name in their settings, one of them active, a workspace
folder, and a way to build the model from a voice's settings: Claude Code on the person's login by
default, or the API. The voice is read on every call, never cached. A draft or a rewrite builds the
model up front, since it will ask it; `learn`, `answer` and `consolidate` get a model built on its
first call, so a one-off reason or a gate switched off never builds one, and the core decides, as it
does as a library, what a voice that can't be read stops. `voice` switches the active voice for
every tool, once the new voice has been read. `main` is the `voice-learner-mcp` console
script: `--voice` (repeated for more), `--workspace`, `--backend`.

What the core refuses (`WritingError`, `LearningError`, `ModelError`, a `ValueError` such as a bad
tag or a voice that can't be read, an `OSError`) becomes a `ToolError` with the core's words; the
core's message says what a refusal after a partial write had saved. Anything else is a fault, which
the SDK reports as one. Importing the module without the SDK fails naming the extra.

The SDK is an optional extra of the package, `mcp`, and a dev dependency, so the checkout and CI
have it and a library install doesn't. The tests drive the server through the SDK's in-memory
client, on the fakes, and pytest's socket block now allows Unix sockets.

## Why

- The plan has the same verbs in the CLI and as MCP tools; a server this thin leaves the CLI the
  same shape, over the same calls
- The client is a model. Structured content it can read field by field beats prose it has to
  parse, and a report of plain values beats the core's own types, which hold datetimes and
  internals the wire shouldn't fix in place
- The SDK hides a plain exception's message from the client ("Error executing tool draft") and
  logs it as a fault. The core's refusals are the thing the client should read and act on: a
  document that exists, a bad tag, a model that's down
- A voice's files are the person's to edit at any time; a server that cached them would draft from
  a stale voice
- The `mcp` SDK brings a web stack with it (starlette, uvicorn, pyjwt, httpx2); a library user
  shouldn't carry it for a server they don't run
- asyncio wakes its event loop through a Unix socket pair, which pytest's socket block refused; a
  Unix socket reaches nothing outside the process, so allowing it keeps the network closed

## Consequences

- A draft asked for from inside Claude Code runs a second Claude Code, headless, confined as
  decision 0016 has it. Checked live on 11 December 2026: the parent's session, effort and
  variables stayed out, and the draft, the cut pass and a learn with a reason all ran
- The SDK runs each tool on a worker thread. The active voice is one field, switched by assignment;
  a switch and a draft sent in one batch race over which voice drafts (`UNKNOWNS.md`)
- `slots=True` keeps a dataclass out of the SDK's schema builder, which reads the slot descriptors
  as defaults; the reports are frozen without slots
- Claude Code starts a stdio server in the folder it runs in, so `--workspace .` in its config is
  the project. Checked on 11 December 2026 with `claude -p` against a `.mcp.json`: Claude Code
  started the server and `check` read a file named by its path in the project
- The SDK is at 2.x and renamed its API at 2.0; the pin is `>=2.3.0`, within the lock's bounds, and
  the next major is a change to review
