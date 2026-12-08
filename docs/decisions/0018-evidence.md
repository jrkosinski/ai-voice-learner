# 0018: Evidence Is Counted by Code From the Whole Record, Edits and Own Writing Apart

Decided 2026-12-08. What counts, counting after every learn, the samples folder with additions, and
leaving the model's judging to a later change were the owner's choices.

## Decision

Each rule code can check, one with a banned word, phrase or pattern, has its evidence counted
(`voice_learner.core.evidence`), from the pairs the learner learns from (`learnable`) and the
person's samples:

- an edit, with text before and after, that takes out what the rule bans counts for it
- an edit that puts it in counts against it. One edit can do both, once each
- a paragraph the person added, and each paragraph of a sample, quotes left out, is their own
  writing; each one that breaks the rule adds to `own`
- a paragraph cut, and text left alone, count for nothing
- an edit asked about because it broke a rule, once answered, counts against the rule if the answer
  went against it, and for nothing on that rule otherwise

A find is known by the banned entry that found it: another form of a word, or another match of a
pattern, is the same find. One edit, the same text before and after, counts once however often the
record holds it. A Markdown sample is read as Markdown, and a text sample as plain paragraphs
between blank lines. The counts are written into the rule's `voice` block, as
`evidence = { for = N, against = N }`, with `own = N` added when there's any.

The counts are taken again from the whole record after every learn that records pairs and every
answer, and saved with the rules when they changed. `recount` does the same on its own. Counting
that fails leaves the learn or the answer done, and says why; samples that can't be read are left
out, and the edits counted without them. A rule code can't check keeps the counts it has.

Samples are the Markdown (`.md`, `.markdown`) and text (`.txt`) files in the voice's `samples/`
folder, in any case, read in order of name, hidden files left out and a byte order mark dropped;
the voice store gives them as `samples()`, each with its name.

This changes decision 0017: an answer that says a broken rule is wrong no longer adds to the rule's
count itself. The recount counts the edit it lets in against the rule.

## Why

- A ban taken out or put in is the plainest thing an edit says about a rule; text left alone says
  little, and counting it would bury the edits under every document's untouched paragraphs
- A paragraph cut may be about what it said
- Edits show what the person rejects; their own writing shows what they do. Kept apart, the two say
  different things: a rule the person's own writing breaks again and again is wrong or too broad,
  which against alone wouldn't show
- Counting from the whole record each time can't drift: an edited rule, a pair let in by an answer
  and a new sample are all counted the same way, and a learn tried again changes nothing. The same
  edit recorded with another reason or context is still one edit
- An edit that broke a rule, asked about, means what the answer says: against the rule only when the
  person said it was wrong. One that upholds the rule, or explains the edit, says nothing against it
- Quotes are someone else's writing, and an indented paragraph in a text file is prose
- After every learn keeps what the person reads in `WritingStyle.md` current
- Evidence is derived: a failure to count loses nothing the next learn can't count again

## Consequences

- `WritingStyle.md` is saved after a learn whenever a count changes, which an editor with it open
  will notice. Saving writes the rule's whole `voice` block in its fixed form, as decision 0006 has
  it: a comment in a counted rule's block goes, and text other than ASCII is escaped
- A paragraph added to a draft keeps no mark of a quote, and a quote added that way counts as the
  person's own writing
- Most of a voice's rules are prose and have no counts until the model judges which pairs touch them
- Counts don't act on a rule yet; consolidation will narrow or retire one that keeps losing
- The voice store has `samples()`, and a voice folder a `samples/` folder
