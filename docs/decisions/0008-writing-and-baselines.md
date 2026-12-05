# 0008: Drafts and Rewrites Go Into the Document, With a Baseline Beside It

Decided 2026-12-05. A library for now, and a rewrite in place with the original kept, were the
owner's choices.

## Decision

Drafting and rewriting are functions in the core, `draft_into` and `rewrite_in_place`, working
through two ports: the model, and a workspace that holds documents and their baselines.

The model gets one system prompt per voice, built from the voice alone and the same on every call:
an introduction, then the rules, the essence and the illustrative pairs, each in its own tag, with
the `voice` blocks taken out and empty parts left out. The request or the text goes in the prompt,
with an instruction to reply with the text alone. A rewrite is told to keep everything the text
says (facts, numbers, names, links, quotations, the order of its points and its Markdown
structure) and change only how it's said.

What the model wrote, trimmed and ending in one newline, goes into the document. A baseline goes
beside it, at `.voice/<file>.json` in the document's folder: the text, what it started from (the
request for a draft, the person's original for a rewrite), the voice, the model that answered and
the time, as versioned JSON read strictly.

Everything that can be checked is checked before the model is asked, `replace` or not: the path
(inside the workspace by its spelling and through symlinks, not inside a `.voice/` folder, not a
folder), that the document and its baseline can be written (a read-only one is left alone), and
that the time has a zone. Drafting over a document that exists, and writing over a document's
baseline, are refused unless the call passes `replace`.

The document is written only if it still holds the text read before the call, checked again just
before the new file takes its place; an edit the person saved meanwhile wins. A rewrite keeps the
original's Windows line endings. Files are written whole through a temporary file beside them, an
existing one keeping its permissions; a new one takes its name only while the name is still free.
The text or request goes in a tag whose closing form it doesn't contain.

## Why

- The baseline is what learning diffs the person's edits against; without it an edit is just a
  document. Keeping it beside the document means it moves with the folder and needs no database
- A system prompt built only from the voice is identical across calls and caches; anything that
  varied per call (a date, the request) would break the cache
- The `voice` blocks are data for the code. Left in, they'd teach the model to write TOML
- A rewrite in place keeps the person working in one file, and the original in the baseline means
  nothing they wrote is lost
- Refusing to write over a baseline keeps an edit from being lost before it's learned
- A model call costs money; a refusal that could have come first should

## Consequences

- The drafts follow the voice only as well as the model follows a long system prompt; the eval
  measures it
- A document and its baseline are two writes, not one (`UNKNOWNS.md`)
- Every baseline refuses the next write without `replace`, learned from or not: the format has no
  way yet to record that learning ran. Learning will need one before a second draft into the same
  document is routine
