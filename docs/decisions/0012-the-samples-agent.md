# 0012: Samples of the User's Writing Are the Comparison, One Person per Source

Decided 2026-12-06. One person per source was the owner's choice.

## Decision

The PRELUDE eval has a third agent, `Samples`. It takes the cold answer and rewrites it after
samples of the user's own writing: each text the user revised earlier in the run, the latest five.
A text the user accepted as written isn't a sample. With none yet, the cold answer goes as it is,
and the summary counts the answers rewritten. The rewrite asks what `rewrite_in_place` asks
(`rewrite_prompt`), with the samples in the system prompt in place of a voice, and with the model
and effort a voice that names none gets. `run_prelude.py --samples` and the workflow's `samples`
input run it.

Each source's user is one person. The agent is told an article's source and keeps each user's
samples apart; the learner will keep a voice per source the same way.

## Why

- The project claims that edits teach more than samples of a writer's work. A rewrite after samples,
  set against a rewrite in a learned voice, tests that claim, on the same cold answers' kind
- Five samples, as PRELUDE's in-context baselines showed five past examples. They took the five
  most like the article, by embedding; the latest five need no embedding model, and with the user
  known, the latest are that user's
- A revision is the user writing; an acceptance is the agent's text
- The package keeps one voice per person. PRELUDE mixes five users and makes the agent infer which
  it serves, a problem the package doesn't try to solve; the plan puts scope learned from context
  after the first release
- The same rewrite prompt, model and effort for samples and a voice that names no model leave the
  samples or the voice as the one difference. A voice that names its own model differs there too,
  and the summary names the models that rewrote

## Consequences

- The numbers are for known users, an easier setting than the paper's. CIPHER, rerun here, needs
  the source too, or the comparison says it didn't have it
- The samples agent has no cut pass; a voice's rewrite does. The samples number is what a samples
  prompt does on its own
- A samples run sends each user's first answer cold. Its mean leans toward the cold number by that
  share, which the summary's count of rewrites shows
