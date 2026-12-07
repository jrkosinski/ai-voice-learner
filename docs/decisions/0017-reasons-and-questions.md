# 0017: Reasons Are Read, Stated Rules Are Added, and Unclear Edits Ask

Decided 2026-12-07. The model reading the words, a stated rule going straight into
`WritingStyle.md`, one-offs recorded and kept from the learner, and questions in the same change
were the owner's choices.

## Decision

A reason given with a learn is read before its pairs are recorded (`voice_learner.core.reasons`).
The tags `this-once` and `fact` settle it in code: the pairs are a one-off. The words are read by
the model, one call per learn, unless the voice sets `read_reasons = false` under `[learning]` or
there's no model; unread, they go with the pairs. The model takes the reason as one of four:

- a one-off: the pairs are recorded and kept from the learner
- a rule: it's added as a new section at the end of `WritingStyle.md`, numbered after the last if
  the rules are numbered, in the person's words as far as they go, then "Stated" and the date. A
  word the rule bans goes in its `voice` block as a `[[banned]]` entry, with what the person wrote
  instead as the alternatives. A reason that says what a rule already says names that rule, by its
  title without a number and in any case, and the rule gains any word the reason bans that it
  didn't
- a note: the pairs are learned from with it
- unclear: the model writes a question, and the pairs wait for the answer

The model's reading goes in each pair's context under `read_as`. An edit with no reason whose after
breaks a rule its before kept, by what `check` finds, files a question too, one for each rule it
breaks.

Questions and their answers are kept in the voice's `questions.jsonl`, appended and never
rewritten, read as strictly as the pairs. A question names the pairs it's about, by id, and the
rule an edit broke, if one did. Pairs with an open question aren't asked about again.
`answer_question` takes an answer as a reason, read the same way with its question and with
"unclear" left out, and keeps it with how it was read. An answer to a question about a broken rule
can say the rule is wrong, or wrong here: it counts once more against the rule, in its evidence.
`learnable` gives the pairs the learner learns from: all but the one-offs, by tag, by reading or by
answer, and those waiting on an answer.

A learn saves the rules first, the questions next and the pairs last. A reason that can't be read,
or a rule or a question that can't be saved, records nothing; the baseline of a file stays where
it was. The voice is read only when the model reads a reason's words, or when edits with no reason
are checked against the rules. A voice that can't be read stops a learn whose reason needs it; with
no reason, the pairs are recorded unchecked, and the learn says why. The learn functions take the
voice store, which holds the pairs, the questions and the rules, and a model.

This changes decision 0006: the system writes into `WritingStyle.md` in two places, its `voice`
blocks and a new rule at the end.

## Why

- Words say what tags can't, and reading them takes judgment: "this once, the client asked" and
  "the client always wants it" differ by a word code wouldn't weigh
- A stated rule is the person's own statement. Waiting for more instances, or for a gate, would
  hold back what they've already said, and they can edit or cut the rule like any other
- Written at the end, a new rule leaves every rule above it as it was, and the numbering goes on
  where the person's left off
- A one-off kept in the record loses nothing if the reading was wrong: it can be let back in.
  Dropped, it would be gone
- An edit that breaks a rule is the clearest case where the learner can't tell what was meant: the
  rule could be wrong, or the edit could be the exception. Asking costs the person a sentence
- Pairs waiting on an answer can't teach the wrong thing in the meantime
- "The rule is wrong" is the answer a broken rule's question exists for, and the rule's evidence is
  where it's kept; a rule that keeps losing is narrowed or retired once consolidation is built
- Reading before recording, and saving the pairs last, means a failure leaves nothing half done: no
  pairs without the rule they stated or the questions they wait on, and nothing that a retry would
  record twice
- Recording edits needs no model and no rules: a voice that doesn't exist yet, or a `WritingStyle.md`
  that doesn't parse, shouldn't lose the person's edits

## Consequences

- A learn with words in its reason makes one model call, on the voice's model and the person's
  subscription or key
- The model's reading is part of each pair's context, and of its id: the same edit read two ways is
  two pairs
- A rule the model states can read differently from how the person would put it; it's dated, and
  theirs to edit
- A rule that holds for one audience is written as a rule, its scope in its text: a rule has no
  field for its scope yet
- Questions about an essence claim an edit contradicts wait for layer 3 to be learned
- The voice has a new file, `questions.jsonl`, and the voice store a new log
