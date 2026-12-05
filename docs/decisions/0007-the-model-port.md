# 0007: One Model Port, With Claude Behind It

Decided 2026-12-05. The default model and effort were the owner's choice.

## Decision

The core reaches a language model through one port, `Model.complete(system, prompt)`, which returns
a `Completion`: the text, the tokens used (cache reads and writes apart, every attempt counted),
and the model that answered. A failure is one of the port's errors: refused, cut off (at the length
limit or by the context window), unavailable (worth trying again later), or rejected (the request
as made won't go). Each error holds the usage of the call that raised it. No provider's exception
reaches the core.

`ClaudeModel` implements it on Anthropic's SDK:

- Claude Opus 5.5 at medium effort, unless a voice's settings name another model or effort.
  Effort is sent for the default model, or when a voice sets one; which levels exist is the
  adapter's to check, and the core only stores the word
- the system prompt, which holds the voice's rules, marked for caching; left out while a voice has
  no rules
- thinking left to the model: Claude Opus 5.5 thinks as it sees fit within its effort, and other
  models keep their own defaults
- refusal fallbacks on: if Claude declines, the API runs the request on a fallback model before
  answering, and only a refusal from that one too is an error. A refusal whose fallback was too
  busy to run is unavailable, worth trying again
- the stop reason checked before the text is read: a refusal, a cut-off answer, or any stop that
  isn't a finished answer is an error, and so is an answer with no text

The tests use a fake model in the core and a mock HTTP transport for the adapter; no test reaches
the network.

## Why

- The core decides what a refusal or a cut-off means for a draft; it shouldn't need to know whose
  SDK raised it
- A voice's rules run to thousands of tokens and are the same on every call for that voice; cached,
  a read costs a tenth
- Opus 5.5 is Anthropic's default model. Medium is its default effort, and rewriting prose leans on
  judgment more than long reasoning; the eval can show whether more effort earns its cost
- A mock transport runs the SDK's own request building and response parsing, which a fake client
  wouldn't, and the request's exact shape is checked

## Consequences

- Another provider is one adapter and its tests
- Cost per call depends on the cache being hit, which the usage in every `Completion` shows
- The fallback beta is a dependency on an API feature that can change (`UNKNOWNS.md`)
