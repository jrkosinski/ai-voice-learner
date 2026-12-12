# 0022: The Model Judges the Rules Code Can't Check, Once Per Text, and Its Verdicts Are Kept

Decided 2026-12-12. Judging in the recount after every learn, under a per-voice cap, and judging a
rule again when its prose changes were the owner's choices.

## Decision

The evidence of the rules code can't check comes from the model (`voice_learner.core.judging`):

- a rule that bans nothing code can find, prose alone, is judged as the person wrote it, its
  heading and `voice` block left out. A rule's loose patterns are judged by their descriptions and
  examples, and code finds the rule's words beside them; a rule with nothing banned and no prose is
  nobody's
- the question is the one code answers: does this text break the rule? The model is asked once per
  edit, about the text before and the text after together, and once per paragraph of the person's
  own writing, about every judged rule it hasn't answered for that text. The rules sit in the system
  prompt, the same for every call. It answers with one JSON object, a verdict per rule
- each verdict is kept in the voice's `judgments.jsonl`: the text's hash, the rule's title, a hash of
  what the model was shown of the rule, the verdict and the time. A text is asked about once; a rule
  whose prose or loose patterns change is judged again, and its counts start over
- the counts work as decision 0018 has them, a verdict a find: an edit counts for a judged rule when
  its before breaks the rule and its after doesn't, against it the other way round, and only once
  both texts are judged; a paragraph of own writing that breaks it counts in `own`
- the recount after every learn, answer and consolidation judges first, given a model, up to the
  voice's `judgments` setting in edits and paragraphs; the edits come first, the newest first, then
  the samples' paragraphs. The rest wait, and each report says how many. 0 switches the judging off,
  the asking and the counting alike, for the ablation
- a text two items share is asked about by the first alone, within a round as across them
- a model that fails, or answers in a form that can't be read, ends the round with nothing kept
  from that call, and the recount says why. Judgments that can't be read count as none, and nothing
  is asked until they can be, since the answers would go into the same file; new ones that can't be
  kept count this once

## Why

- Most of a voice's rules are prose; until now they had no evidence at all. The evidence is what
  consolidation will narrow and retire rules on
- Asking the same question code answers keeps one counting path: the model's find is one more entry
  of the rule, and the counts, the `voice` blocks and the reports stay as they were
- One call per edit over every rule, with the rules cached, is the cheapest shape that asks about
  the whole voice; a call per rule would cost as many times more as there are rules
- A verdict kept per text means a text shared by two edits, or an edit recorded twice, is judged
  once, and a recount costs nothing until new texts arrive
- A verdict is about the rule as the model read it; one on a rewritten rule would be about another
  rule. Hashing what was shown, and not the heading, lets a renumbering keep the verdicts
- A cap keeps a learn's cost bounded on a record with a backlog; the backlog drains over the next
  learns, and the setting raises the pace where someone wants it
- Judging in the recount, with the model the learn already has, needs no new verb

## Consequences

- A learn with a model makes up to `judgments` more calls; a learn without one judges nothing and
  says how many wait. A learn in automatic graduation recounts twice, and judges up to twice the cap
- `judgments.jsonl` is a new file in the voice, and the voice store has a new log
- A prose rule's counts grow as verdicts come in, and a rewritten rule's fall to nothing until it's
  judged again
- A cut paragraph is never judged, as code never counts a cut: an edit that cuts one paragraph and
  adds another gives evidence only on the added one, as own writing
- The verdicts don't name the model that gave them; a model swapped keeps the old ones
- Live, on two paragraphs against my voice's fifteen judged rules, the model found the overclaim, the
  banned sweeping negative and the AI markers, and missed the count-and-rank framing the first
  paragraph opens with, the framing rule's own example
