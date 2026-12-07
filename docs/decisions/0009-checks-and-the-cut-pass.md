# 0009: Code Checks What It Can, and a Second Pass Only Cuts

Decided 2026-12-05; the cut pass after every draft was decided in the plan. Decision 0014 replaced
the declared check with banned entries, which add alternatives and loose patterns to what the cut
pass gets.

## Decision

`check(voice, text)` runs every rule's declared check in plain code and returns each place a text
breaks one: the rule, the line, the text found and why. Words are found whole and in any case, a
hyphen counting as part of a word, and a phrase across any spacing. A word's edges are held to that
only where they're letters or digits, and "--" is found in "x--y". Patterns are regular
expressions, run as written; one that can match empty text is refused when it's declared. Only
prose is checked: a match that touches fenced code (in a list or a quote too), a code span, a link
target, a URL or an HTML tag is dropped.

After a draft or a rewrite, unless the voice sets `cut_pass = false` under `[writing]`, the model
gets the draft back under the same system prompt with what `check` found in it, and is told to cut,
or make the smallest change that brings a sentence within the rules, and to add nothing. A
rewrite's cut is also told to keep every fact, number, name, link and quotation the person's text
held. The rules no check covers are the model's to judge in that pass. The edit replaces the draft
unless it came back more than a tenth longer, which means it added something, or fewer than half
its words come from the draft, which means it isn't an edit of it. A cut pass that fails keeps the
draft and counts what it used. A voice with no rules, essence or examples skips the pass. The
baseline names the model whose text went in. `check` runs once more over the text written, and its
findings come back with the result.

## Why

- Code that can decide a rule shouldn't spend a model call on it, and it doesn't miss
- A model follows "don't" rules less well while writing than while editing; a pass with the draft
  in front of it and the breaks pointed out catches what the first pass let through
- Cutting is the edit the owner makes most, and a pass that may only cut can't drift the content
- Every mechanism has a switch, and the ablation measures what the cut pass adds
- A draft that's been paid for isn't thrown away because the second pass failed, or because it
  answered with something other than the draft
- Matching the text as written and dropping what touches code keeps a pattern from matching
  across a code span the way it would across blanked-out text

## Consequences

- A draft or rewrite costs two calls; the second reads the system prompt from the cache
- A text that quotes a banned word to discuss it is flagged like any other
- A code block marked by its indent alone is checked as prose: telling one from an indented
  paragraph takes a full Markdown parser
