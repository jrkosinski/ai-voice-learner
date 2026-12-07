# 0015: Edits Are Recorded a Paragraph at a Time, and the Baseline Moves On

Decided 2026-12-07. Moving the baseline on after a learn was the owner's choice.

## Decision

Learning's first step records what the person changed as pairs in the voice's full record. Two
functions in the core do it:

- `learn_from_file` diffs a document the system wrote against its baseline, records the change,
  then moves the baseline's text on to the text it read, everything else in it kept, with the time
  of the learn. The baseline is written beside the document (`keep_baseline`, on the workspace
  port), and the document itself is never written
- `learn_from_texts` records the change from one text to another, made anywhere. The adapters
  `from_files` and `from_git` read the two texts from two files, or from a file at a git ref and as
  it is in the work tree. The ref is resolved to its commit, which is what's recorded

The change is split into hunks by paragraph, in `voice_learner.core.hunks`. Headings and list items
are paragraphs; code, tables, comments and front matter aren't. A paragraph found again word for
word only moved, one for one. The rest are paired by how alike their words are, in any case and
without punctuation, the best fits first, within a window of places of each other (`WINDOW`): a
paragraph moved and edited is an edit. An edited paragraph is a pair of it before and after; one cut
has nothing after, and one added has nothing before. A reason, if given, goes with every pair of the
learn. A pair from a file says whether its before was the model's text or the person's, and the pair
log keeps each pair once.

The past-edits miner uses the same paragraph splitter, headings left out.

## Why

- A paragraph is the smallest piece that keeps a sentence's context, and the largest a person reads
  as one edit
- A heading is writing too: changing its case is the kind of edit a rule comes from
- A cut is the strongest signal a person gives, and the record has to hold it; an addition is the
  person's own writing, which the learner can use as a sample
- Moving the baseline on means nothing is counted twice: a paragraph edited in two sittings is two
  pairs, draft to first version and first to second, never draft to second as well
- Writing only the baseline leaves the person's file as they keep it: its inode, its links, an
  editor that has it open. A save landing during a learn waits for the next one
- A pair whose before is the person's own text teaches something other than one whose before
  is the model's; the learner needs to know which
- Pairing best-first, anywhere nearby, keeps a better fit later in the document from being
  recorded as a cut; the window keeps a reformatted document from taking minutes
- One splitter for the learner and the miner keeps them reading a document the same way

## Consequences

- A baseline that's been learned from holds the person's text, not the model's; the model's draft
  lives on in the pairs recorded from it
- Two edits in one paragraph are one pair; the learner works out what each taught
- A learn that records its pairs and can't write the baseline says so; the next learn finds the
  same pairs, which the log already holds
- A paragraph moved further than the pairing window (`WINDOW`) and edited is a cut and an
  addition
- A workspace has one more thing to do, `keep_baseline`
