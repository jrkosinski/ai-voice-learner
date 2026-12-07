# 0006: A Voice's Documents Are the Person's Markdown, With One Block Each for the System

Decided 2026-12-05. The block under each rule was the owner's choice, over a sidecar file and over
a structured file with Markdown generated from it.

## Decision

A voice's rules (`WritingStyle.md`) and essence (`Essence.md`) are Markdown. Each `## ` heading
starts a section, and its title (a leading `N.` aside) names it; two sections can't share a title.
Headings inside fenced code don't count.

The system's data about a section lives in one fenced code block with the info string `voice`, its
opening fence at the start of a line, holding TOML: for a rule, `pinned`, `evidence` (the pairs for
and against) and its `[[banned]]` entries (decision 0014 replaced the `check` this first had); for a
claim, `pinned` and the rules it `unifies`. A key it doesn't know, or a value of the wrong kind, is
refused with the section's title.

A document keeps each section's text exactly as read. New data for a section rewrites only its
block: the lines inside, keeping the fences as written; a new block at the end of the section if
there was none; none at all once the data is back to the default. Data the section already has
changes nothing, which keeps a block as the person wrote it. A section that ends inside an open
code block refuses new data: the block would be swallowed by it.

Saving refuses if the file on disk differs from the text the document was read from, checking
again just before the new file takes the old one's place, and writes nothing when the text hasn't
changed. It returns the document as saved, and the next change starts from that. It writes
through a symlink, keeps the file's permissions, and leaves a read-only file alone.

## Why

- The person edits these files by hand, and the system edits them too. A system that reformats
  text it doesn't own makes every save a diff to review, and loses the person's layout
- A block beside its rule moves with it: renaming the heading, reordering or rewording the rule
  can't separate a rule from its data, which a sidecar keyed by title would
- TOML in a fenced block reads as data in any Markdown viewer, and a person can edit it by hand
- Refusing a save over a newer file makes the person's edit win a race with the system, which is
  the rule for pinning too

## Consequences

- The data is written in one fixed form, ASCII only. Hand edits to a block survive until the
  system next writes that block
- Setext headings, indented headings and blocks inside lists or quotes aren't sections or blocks
  (`UNKNOWNS.md`)
- Making a file read-only is how a person stops the system writing to it
