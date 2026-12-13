# 0027: The Person's Edits to the Rules Are Recorded and Pinned

Decided 2026-12-14. Pinning the whole of a voice the system has never saved was the owner's choice.

## Decision

Every save of `WritingStyle.md` or `Essence.md` keeps a copy of what it wrote in the voice's
`.written/` folder, even when nothing changed. Before the system saves either document, it compares
the document as read with that copy, section by section, matched by title. A difference is the
person's:

- Each section they edited, added or took out is recorded in `pairs.jsonl` as a pair through the
  `layer_edit` channel: the whole section before and after, its context naming the layer (2 for the
  rules, 3 for the essence) and the section. The learner doesn't learn from these pairs
- Each section they edited or added is pinned, unless they took a pin off it, which stays off
- The pairs are recorded before the save, and the save writes the pins

A voice with no copy, one the system has never saved, is all the person's: on the first save every
rule and claim is pinned, and nothing is recorded.

A pinned rule's bans are the person's. Graduation gives them no new alternatives, and says why in
what it skipped. A new word still graduates into Learned Word Choices, pinned or not: the entry is
added to its `voice` block, and what the person wrote above it stays as it is.

Learns, answers, recounts and consolidations notice the person's edits, even when no count
changed, and report the sections they pinned.

## Why

- The system saves a document whole. A save after the person's edit would take that edit in, and
  the next comparison would find nothing: the edits have to be noticed before every save, or they're
  lost
- A copy of what the system wrote is the baseline trick again (decisions 0008 and 0015). Comparing
  with the last save tells an edit from the system's own changes without asking the person to mark
  anything
- A section is the unit a person thinks in when editing rules, and it's what pinning applies to.
  Smaller pairs would split one rule's rewrite across several records
- A voice written before this change, or by hand, has no copy. Treating every rule in it as the
  person's is the safe reading: the system leaves alone what it can't prove is its own, and the
  person takes a pin off to hand a rule back
- Pairs about the rules aren't edits to drafts. Counted as evidence or as word swaps, a rewritten
  rule would read as the person cutting the words they took out of it

## Consequences

- The first count after this change pins every rule and claim of an existing voice, Learned Word
  Choices included. Its bans then gain no new alternatives until the person takes the pin off
- The past-edits eval copies a person's rules into a new voice, and pins them on its first save:
  graduation adds new words, and grows no existing ban
- A section renamed is a section taken out and one added, and the added one is pinned
- The preamble before the first section isn't compared, and an edit to it isn't recorded
- A copy that can't be read stops every save of its document, and the learn says why. Deleting
  `.written/` makes the next save a first sight: every section pinned
- When the evidence turns against a pinned rule, nothing says so yet: consolidation doesn't act on
  evidence at all
