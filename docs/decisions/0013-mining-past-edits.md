# 0013: A Writer's Past Edits, Mined by Rules, Kept Private and Clean

Decided 2026-12-06. Both kinds of pair, sorting by code rules with a report to spot-check, and
keeping out anything that names the work were the owner's choices.

## Decision

`eval/mine_edits.py` mines a repo's history into a private eval set, with the code in
`voice_eval.mining`. On the repo's first-parent line, a step from one version of a Markdown document
to the next gives a training pair for each paragraph whose words were only swapped or cut, unless
the later commit has a Claude co-author line or is a merge. Paragraphs added, cut, moved, rewritten,
grown, or with a fact changed are dropped and counted. The curated pairs in the repo's patterns file
are the test set, and a mined pair that makes one of their edits is left out of training.

Every pair is checked against a private list of terms, matched at word edges whatever lies between a
term's words. One whose edit touches a term is dropped; other mentions become `[name]`. The miner
won't run without a list that holds a term, won't write inside any git repo, and prints only counts.
Each run writes the set afresh in the user's data folder, in the package's pair format, with a
report of counts and examples.

## Why

- Every commit in the repo mined has one author, the writer; who wrote a paragraph has to be read
  from the change itself. A merge brings a branch's changes with no word on who made them
- A writer editing a draft swaps and cuts words. A model revising its own document adds and
  rewrites, and a document kept current has its facts changed. Rules can keep the first and count
  the rest, with no model and no key
- The curated pairs are the cleanest the writer has, chosen by hand; they make the better test
- The documents are work. The kept-out list is the one the example voice was cleaned with, and the
  owner's rule is that nothing naming the work comes in
- Pairs in the package's format are what the learner reads

## Consequences

- About half the pairs a first spot-check read were voice edits; the rest swap content words the
  rules can't tell from style
- The set exists on one machine and is made again from the history
- Only its numbers leave the machine
