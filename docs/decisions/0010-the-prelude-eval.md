# 0010: PRELUDE's Benchmark, Ported, Measures the Rewrite

Decided 2026-12-05. Claude as the user, the eval kept out of the package, and the moved sources read
from their raw files were the owner's choices.

## Decision

The repo runs PRELUDE's benchmark from `eval/`, a folder beside `src/` that isn't packaged. Its
code is the package `voice_eval`; its one third-party need, `datasets`, is in the `eval` dependency
group; its tests run offline with the package's, under the same types, lint and coverage.

PRELUDE's environment is ported, not imported. Its tasks' prompts, its users' preferences, its
sources and its sampling procedure are copied under its MIT license. Its simulated user, its loop
and its cost are rewritten against this package's model port. The departures are listed in
`eval/README.md`; each is marked in the code that makes it.

Claude Opus 5.5 plays the user by default, as GPT-4 did in the paper.

Two agents face the user. `Cold` answers PRELUDE's task prompt. `InVoice` takes a cold answer from
the same model a cold run uses and rewrites it in a voice with `rewrite_in_place`, through a
`MemoryWorkspace`, a workspace adapter that keeps documents in memory. The rewrite uses the model
and effort the voice's settings name, as the package would. Each record names the models that
wrote it. The loop calls each agent's `learn` with the user's edit; neither learns yet.

A failed message is recorded with what it had made and used, and the run goes on; three failures in
a row stop it.

## Why

- PRELUDE is the published benchmark nearest to this project, and the first data set ready
- Its code targets Python 3.6, Azure OpenAI and PyTorch, and isn't on PyPI. Its environment is
  small, and a port runs on this package's ports and tests offline
- Measuring the rewrite of a cold answer gives the cold number and the voice number from one
  procedure: the two agents differ only by the rewrite. A voice's own model writes only the
  rewrite; a cold answer from it would credit the voice with the model's difference
- A failure that keeps coming back would be paid for on every message; three in a row is where it
  stops looking like chance
- The rewrite goes through the package's own verb, the code a user of the package runs, cut pass
  and all
- Keeping the eval out of the package keeps the install small. The data sets package brings in
  Arrow, pandas and the rest of the Hugging Face stack
- One provider plays both roles, as in the paper. CIPHER gets rerun under the same user, which is
  the only comparison that holds with a different user model

## Consequences

- The numbers don't compare with the paper's; the comparison with CIPHER needs CIPHER rerun here
- A run varies from one try to the next: there's no temperature to pin
- `MemoryWorkspace` is in the package, for anyone writing without files
- The data sets package is imported only where the eval reads from Hugging Face, and mypy is told
  to accept it missing; the package's own checks never install it
