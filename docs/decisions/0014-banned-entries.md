# 0014: A Rule Bans Things One Entry at a Time, With What to Say Instead

Decided 2026-12-07. The entries, their optional descriptions and alternatives, replacing the old
form, and a loose pattern needing an example were the owner's choices.

## Decision

A rule's `voice` block lists what it bans as `[[banned]]` entries, in place of the `check` it had.
Each entry is one of three kinds:

- a word or phrase, `word`, with any other forms of it in a list
- a pattern, `pattern`, a regular expression, with an optional `description` of what it matches
- a loose pattern, too loose for a regular expression: a `description` and at least one of its
  `examples`, any number more

A word takes no description or examples, and a pattern no examples: what would need them is a loose
pattern. Any entry may have `alternatives`, what the voice says instead, one or many. `check` finds
the first two kinds, a word's forms together, and puts the alternatives on each finding. The cut
pass gets each finding with what was found and what to say instead, and the loose patterns with
their examples, for the model to look for. The system prompt still leaves the `voice` blocks out.

## Why

- A banned word is often half of a swap the owner makes again and again. The other half, said
  next to the finding, gives the cut pass the edit to make
- Some of the owner's bans are speech patterns code can't find: "carry" as a verb, where a person
  carrying a box is fine. A description pinned to real examples keeps one tangible; a description
  alone could drift into the too-nebulous
- One entry per banned thing keeps its description and alternatives beside it, where a list of
  words and a list of patterns couldn't
- The Markdown is the voice's source of truth, and the entries stay in it
- Nothing published read the old form

## Consequences

- A voice with the cut pass off never looks for a loose pattern
- The drafting model doesn't see the entries; the rule's prose has to say what they say for the
  first draft to avoid them
