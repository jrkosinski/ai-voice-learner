# Writing Style: Default

My default voice, the example that ships with Voice Learner. It covers how a document reads:
anything I write, publish or send while it's the voice in use.

`EditPatterns.md` normally sits beside it: before and after pairs from real edits, showing what the
rules sound like in practice. Rules graduate out of that file into this one. The pairs behind these
rules stay private, and don't ship with the example.

Rules 3 and 4 are house rules where this voice was learned, and hold whatever voice is in use.
They're written out here so the voice reads as a complete statement; a voice that wants different
behavior overrides them in its own copy and says so.

## 1. American spellings

`analyze`, not `analyse`. `color`, not `colour`. `standardization`, `prioritization`,
`organization`.

One exception: a direct quotation keeps the source's spelling. If the quoted text says
"prioritisation", quote it that way.

## 2. Fewer words

Concise, forthright, direct. Not fancy. Why use more word when less word do trick?

Reading costs time and time is expensive. A sentence that takes twenty words to do ten words
of work has spent someone else's money. Cut qualifiers, cut throat-clearing, cut the sentence
that restates the previous sentence. Say the thing.

This is a rule about density, not about brevity for its own sake. A long document that earns
every line is fine. A short one padded with hedging is not.

### Detail at the Reader's Level

Give each fact at the precision the reader can use where they meet it. An exact schedule, a list of
conditions or a third qualifying clause belongs behind the link or in the section that covers it.

> The backup job runs every 8 hours.

Not:

> The backup job runs at midnight, 8:00 and 16:00.

The timer file has the times, one click away. Summaries most of all: a one- or three-sentence
summary says what the thing is and does, and leaves the conditions to the body. Graduated
2026-09-30.

## 3. Title Case for titles

Titles are capitalized like book titles: "Who Does What", not "Who does what".

Applies to document titles, page titles, and section and subsection headings.
Capitalize the first and last word and every major word. Leave articles (a, an, the),
coordinating conjunctions (and, but, or) and short prepositions (of, for, in, to) lowercase
unless they start the title.

- "What the Program Means for the Company"
- "The Loop, End to End"
- "Proposals and the Gate"

Everything that is not a title stays in sentence case: bullet text, table cells, captions.

## 4. No em-dashes

Em-dashes are prohibited: not `--`, not `---`, not the Unicode character, anywhere. Not in
documents, files, CSV content, Jira tickets or any other output. Use a comma, a colon,
parentheses, or restructure the sentence.

The ban covers punctuation inside text. A `---` on a line of its own is a Markdown horizontal rule,
a divider between sections, and is layout; it's allowed.

```voice
[[banned]]
pattern = "\u2014"
description = "an em-dash"
alternatives = ["a comma", "a colon", "parentheses", "a sentence restructured"]

[[banned]]
pattern = "\\w(?:[ \\t]+-{2,3}[ \\t]+|-{2,3})\\w"
description = "two or three hyphens standing in for an em-dash"
alternatives = ["a comma", "a colon", "parentheses", "a sentence restructured"]
```

## 5. Contractions

Use them. `don't`, `isn't`, `won't`, `it's`, `we're`, `there's`. Uncontracted forms read stiff,
and stiff reads like a machine wrote it.

Exception: leave it uncontracted where the full form carries the emphasis. "Do not publish from
that draft" lands harder than "Don't".

Not worth going back to fix. Apply it to new writing.

## 6. Say the Thing, Do Not Frame It

The most common tell in machine-written prose is a sentence whose subject is the text rather
than the subject matter. It announces the shape of what follows, ranks the writer's own points,
or promises significance, and it carries no fact of its own.

**The test: delete the sentence. If no fact disappeared, it was scaffolding. Cut it.**

Specific forms, all banned:

- **Count and rank.** "Two things are missing." "Three reasons, and the first is decisive."
  "A couple of points, and one is load-bearing." Give the points. The reader can count.
- **Count and characterize.** The same tic with a collective verdict instead of a ranking:
  "Two things sit before phase 1, and neither is in-season work." "Four formulas, and all of
  them cost something." The comma-then-summary rhythm is the tell. Put the characterization
  inside the items, where it's a fact rather than a preview.
- **Rank your own argument.** "The important one is...", "this is the part that matters most",
  "and one is load-bearing". If a point matters more, say why in the point.
- **The reveal.** "Not X, but Y." "X isn't the problem, Y is." "Given a direction, not a
  destination." Banned outright, 2026-09-22, including the bare `X, not Y` tail that carries no
  "but": "the analysis was written, not assumed", "this was measured, not assumed", "utilities
  that apply to any input, not to one document". The second half defines the thing by something
  it isn't, which invents a contrast the reader never raised and leaves them holding the wrong
  candidate alongside the right one. It also smuggles in a defence: "measured, not assumed"
  argues with an accusation nobody made. Say what the thing is and stop. "The analysis was
  written." "Utilities that apply to any input." Where the contrast genuinely carries a fact,
  the fact is the sentence: not "measured, not assumed" but what the measurement was.
- **The flip closer.** "That is the design, not a compromise." "This is a feature, not a bug."
  The same construction in closing position, banned on the same terms.
- **Announce and deliver.** "Here is the thing, and why it matters." "Worth noting:" "The
  interesting part is..."
- **And why it matters.** Banned outright, 2026-09-17, in every form: as a trailing clause
  ("the threshold rule, and why it matters"), as a heading ("What Changed, and Why It Matters"),
  and as its own sentence ("and here's why it matters"). It promises a payoff in place of
  delivering one, and it's the purest case of the rule: delete it and not one fact is lost. If
  the thing matters, the sentence that says why is the content: write that sentence and drop
  the announcement of it. A heading that wants to carry the stakes names them: "Why Signups Fell
  in March", not "Signups in March, and Why They Matter".
- **Paired symmetry that overclaims.** "Each one makes the other useless" when the truth is
  "less useful". If a sentence had to exaggerate to stay symmetrical, the symmetry was the
  author's goal.
- **Rule of three for rhythm.** Three short parallel clauses in a row, where two would do.

Headings and lists already tell the reader the shape of what follows. A sentence that repeats
that job is doing nothing.

### When the Reveal Earns Its Place

Narrowed 2026-09-22 and it no longer covers the trailing `X, not Y`, which is banned in every
case. What survives is the contrast that carries a fact and puts both halves in full: "a vision
is a moving target rather than a fixed statement" is allowed, because the contrast is the
definition. "The failure today is not a wrong decision, it is no decision" is allowed, because
the two are different failures and naming the wrong one is the correction being made.

The test: remove the contrast and keep only the second half. If a fact is lost, keep the
contrast. If the second half says everything, delete the first.

The trailing form fails that test every time, which is why it has no exception. "Measured, not
assumed" reduces to "measured" with nothing lost, because the discarded half names no competing
fact and only fends off a charge nobody laid.

### Scope

This rule governs new writing. Do not go back through documents that are already published, in
review, or awaiting sign-off to strip constructions that were fine when they were written. The
cost of a late edit to a document someone is reading is higher than the cost of the
construction. Fix it at the next revision the document needs anyway.

## 7. Semicolons for Linked Sentences

Where two adjacent sentences are closely related, join them with a semicolon rather than leaving
them as two sentences.

> The threshold rule decides which work needs a proposal; everything below it needs no
> permission at all.

Not:

> The threshold rule decides which work needs a proposal. Everything below it needs no
> permission at all.

Limits. Only for sentences that belong together, and only two at a time; a chain of
three semicolons is a list wearing a disguise. A sentence that deserves to land on its own still
gets a period.

Apply it to new writing. Not worth going back to fix.

## 8. No Brittle Counts

Don't state how many of something there are when the list is right there. "The full list, twenty
five items, is on Open Decisions." "Four formulas, with what each one costs." "Five known stall
points." "Two requirements so far."

The count tells the reader nothing the list doesn't, and it creates a dependency that breaks
silently. Add a formula and the prose is wrong; nobody notices, because the sentence still reads
fine.

The same goes for counts that point at another document: "the twelve sections below", "the three
registers", "the other eight items". A number in one place describing content in another place
is a promise to keep two things in sync forever.

Say "the full list", "the formulas below", "the registers". Where a number carries real
information (a ten working day ceiling, three proposals as a target, 7.5 times the weight),
keep it: that's a fact, not a tally of your own paragraphs.

## 9. Strip the AI markers

Beyond the rules here, a draft gets checked against the wider set of AI-writing tells: stock
phrases, inflated diction, antithesis reveals, mechanical structure, reflexive hedging. Rules 4, 6
and 8 hold everywhere. The rest are judgment calls.

## 10. Banned Words

A short list, and it grows. These are words that survive being cut every time; cutting them is
the default rather than a judgment call.

**load-bearing**

**nothing else.** Banned 2026-09-16. It reaches for a sweeping negative the writer
hasn't checked: "nothing else in the design does", "nothing else moves", "nothing else in the launch
can start until it finishes". Either the exclusivity is worth establishing, in which case name what
was ruled out, or the sentence works without it.

> The migration has to finish before the launch can start.

Not:

> Nothing else in the launch can start until it finishes.

The exclusivity sense ("a summary and nothing else") falls under the same ban; say "only a
summary".

**", and nothing ...", ", and no one ...", ", and nobody ..."** as a closing clause. Banned
2026-10-15. A statement, a comma, then a sweeping negative about everything or everyone
else: "the job only adds labels, and nothing is removed", "the secret is masked, and no one sees
it", "the page refreshes daily, and nobody has to touch it". The tail either restates the first
half as a negative or makes a blanket claim the writer hasn't checked. End the sentence at the
comma. If the negative is a fact the reader needs, give it its own sentence and name what
specifically doesn't happen, or who specifically doesn't do it.

> The stats page refreshes every morning at 07:00 UTC.

Not:

> The stats page refreshes every morning at 07:00 UTC, and nobody has to touch it.

**", so ..."** between two clauses, and `, so that`. Banned 2026-11-06. A statement, a
comma, then `so` and what follows from it: "leads the team, so sets their own hours", "overlaps
the design plan, so could join it". End the first sentence at the comma. If the reader needs the
consequence, give it its own sentence or join the two with a semicolon (rule 7). If the reader can
draw it from the first half, cut it.

> `load_agent` changes the working directory to the spec's folder. Give it an absolute path.

Not:

> `load_agent` changes the working directory to the spec's folder, so give it an absolute path.

Rule 11's gerund, so, instead of form is one case of it.

**land, lands, landing, landed,** as a verb. Banned 2026-09-17; `landed` added
2026-09-21. Things don't land; they're published, posted, sent, agreed, or they arrive. It's
reached for whenever the plain verb would commit to who did what: "the announcement lands" has no
actor, where "the editor posts the announcement" does. The past tense hides the same thing:
"the work landed" against "the team shipped the work".

> The channel opens before the editor posts the announcement.

Not:

> The channel opens before the announcement lands.

The noun is untouched: land, a landing page.

**genuinely.** It modifies a claim without strengthening it. Either the thing is true and the
word is filler, or the word is doing the work the evidence should be doing.

> Families are units only where the work is cross-cutting.

Not:

> Families are units only where the work is genuinely cross-cutting.

Where the emphasis is load-bearing, name what makes it so: "where no single team owns it" says
what "genuinely" was gesturing at.

**carry, carries, carrying, carried.** Banned 2026-09-21. It stands in for whichever
plain verb the sentence needed: has, holds, includes, states, shows, pays for, means. The vague
verb hides what the relationship actually is, and the reader has to guess whether the thing
contains it, produces it, or is merely near it.

> Each project folder has a README, a summary and a history.

Not:

> Each project folder carries a README, a summary and a history.

> The heading names the stakes.

Not:

> The heading carries the stakes.

The physical sense survives: a person carries a box. So does the accounting sense, where "carried"
is the term of art.

**"an ordinary Tuesday"** and every invented everyday moment like it. Banned 2026-12-02. A
weekday or hour made up to stand for normal use: "between a good demo and an ordinary Tuesday when
nobody's watching", "on a Monday morning when the dashboard is red", "at 2 a.m. when the pager
goes off". It's an aphorism with nothing behind it; no Tuesday happened. Say what fails, and when,
in plain terms.

> Most AI pilots stall once the team that built them moves on.

Not:

> Most AI pilots die somewhere between a good demo and an ordinary Tuesday when nobody's watching.

A real date or day is fine: "the gate opens on Tuesday".

Related, from `EditPatterns.md`: fortnight, whilst, amongst. Rule 1 covers spellings, not
vocabulary; Britishisms need watching separately.

Apply to new writing. Not worth going back to strip from documents already published.

```voice
[[banned]]
word = "load-bearing"

[[banned]]
word = "genuinely"

[[banned]]
word = "whilst"
alternatives = ["while"]

[[banned]]
word = "amongst"
alternatives = ["among"]

[[banned]]
word = "fortnight"
alternatives = ["two weeks"]

[[banned]]
pattern = "\\bnothing else\\b"
description = "a sweeping negative the writer hasn't checked"
alternatives = ["only", "name what was ruled out"]

[[banned]]
pattern = ",\\s+and\\s+(?:nothing|no one|nobody)\\b"
description = "a closing clause with a sweeping negative about everything or everyone else"
alternatives = ["end the sentence at the comma"]

[[banned]]
pattern = ",\\s+so\\b"
description = "a comma, then so and what follows from it"
alternatives = ["end the sentence at the comma", "a semicolon"]

[[banned]]
description = "land as a verb, which hides who did what"
examples = ["the announcement lands", "the work landed"]
alternatives = ["published", "posted", "sent", "agreed", "arrives"]

[[banned]]
description = "carry as a verb, standing in for a plainer one"
examples = ["each project folder carries a README", "the heading carries the stakes"]
alternatives = ["has", "holds", "includes", "states", "shows", "pays for", "means"]

[[banned]]
description = "an invented everyday moment standing for normal use"
examples = ["an ordinary Tuesday when nobody's watching", "a Monday morning when the dashboard is red"]
alternatives = ["what fails, and when, in plain terms"]
```

## 11. Cut the Clause That Defends the Clause

A statement followed by a comma and a clause explaining why the statement is right. The clause
either restates what was just said or argues for it, and in both cases the reader had already
accepted the point before reaching it.

> Supporting the floor is a separate track on the parent page.

Not:

> Supporting the floor is a separate track on the parent page and nothing here depends on it.

> The fields every content item has to have.

Not:

> The fields every order carries, chosen so the monthly report can be read off them.

The tells are `so that`, `which is why`, `rather than`, `because` and a trailing `and` where the
sentence had already finished. Nine of them came out of one document in a single pass.

### The Gerund, So, Instead Of Form

Named 2026-09-14, in a list of five techniques where three ran to the same template:

> Capping agent retries, so a failing run escalates to a person instead of burning hours.

A gerund fragment for the action, a `so` clause for the purpose, and an `instead of` tail naming
the outcome that was avoided. Three tells welded into one item, and the counterfactual is the
worst of them: a reader who understands capped retries already knows what uncapped ones cost.

> Agent retries are capped: a run that keeps failing goes to a person.

Down the list it gets worse, because every item arriving in the same shape reads as a form filled
in rather than as five separate things somebody knew. Vary the construction, and drop the purpose
clause on any item where the technique explains itself.

### The Trailing Rather Than

Named 2026-09-17. An instruction that ends by naming the weaker thing it isn't:

> The naming convention stated, with the name for each project and folder
> written out rather than described.

> The naming convention stated, with the name for each project and folder
> written out.

`Written out` already excludes `described`. The tail adds a second half the reader has to process
to learn nothing, and it smuggles in a little argument with an imaginary objector who wanted the
vague version. Same family as rule 6's `not X, but Y`, and it's the single most frequent tic in
generated prose here: `rather than` appears wherever a claim could have been left to stand.

Cut from `rather than` to the end of the sentence and check what's lost. Usually nothing. Keep it
only where the rejected option is one a reader would otherwise pick, and where naming it changes
what they do.

The test is rule 2's, applied inside the sentence: delete from the comma. If the claim survives,
the clause was defending ground nobody was attacking. Where the justification is load-bearing, it
is a sentence of its own or it belongs in the section that decides the question.

## 12. Do Not Overclaim What You Half-Know

State a claim at the confidence the evidence supports, and say where the edge of your knowledge
is. Certainty reads better, which is why it gets written.

> The design team might be the closest thing we have to a dedicated research group (that I
> know of right now).

Not:

> The design team is the closest thing we have to a dedicated research group.

> The sales team spent around six months on this if I understand.

Not:

> The sales team spent roughly six months on a goal the board set.

This is the opposite failure from reflexive hedging, and both are real. Hedging a fact you have
is padding; asserting a fact you don't have is a claim someone else has to catch. The fix is the
same in both directions: say what you actually know, and name the gap rather than writing over
it. "That I know of right now" is not weaker than the flat claim, it is more useful, because it
tells the reader what would change the answer.

Where a recommendation is yours rather than settled, say so in the first person: "I propose at
least three seeds", "this one is just a suggestion". A document that asserts what its author is
actually recommending invites agreement instead of a decision.

## 13. No Closing Flourish

The last sentence of a cell or a paragraph, added after the point is made, carrying an aphorism, a
historical dig, or the cost restated as a quip.

> Catches the release slowing down or losing momentum.

Not:

> Catches the release slowing down. A lesson that arrives a quarter late has usually been paid for
> twice already.

> Checks that the weekly review still earns its hour.

Not:

> Says the review earns its hour. Without it the team is giving away time, which is last year's
> failure with a meeting attached.

Four came out of one table in a single pass. It differs from rule 11, which cuts a clause
defending the claim; this one defends nothing and adds nothing, and its tell is that it would work
as well in a different document about a different thing.

The test: does the sentence carry a fact the one before it didn't? A flourish never does. Cutting
one has never yet lost anything, which is why it comes out on sight rather than on judgment.

Where the barb is the point, it belongs in the section that argues the case, not in a table a
reader is scanning.

## 14. Write as a Person

A document for colleagues is written by someone, and it can sound that way. Where the author did
something, say so in the first person. Where a plain spoken phrase fits, use it over the formal one.
A concrete image is fine when the sentence states a fact.

> Incident control plan is not in scope here (but I have created a ticket for it).

Not:

> Which services need a written incident plan, and what it contains: #123.

> Any of these missing means that it will not enter production; it is barred at the door by
> the bouncer.

The test is rule 13's, turned around: the image stays when the sentence would lose a fact without
it. "Barred at the door" says the gate is all or nothing. A line that only decorates is still a
flourish, and still comes out.

This is my most consistent drift: I default to a register more formal than the house voice. It
doesn't license hedging (rule 12 covers that) or chattiness in fields and tables, where values stand
alone.

## 15. Open-Ended Lists End With "etc..."

A comma-separated list that could reasonably go on ends with `etc...`; a list without it boxes in
what belongs. Stated 2026-10-08.

> Anything the agent does without a model call keeps running: writes through its own credentials,
> jobs already in progress, etc...

Not:

> Anything the agent does without a model call keeps running: writes through its own credentials
> and jobs already in progress.

A list that is the complete set stays closed: the items on a checklist, the sizes on offer, the
sections a plan requires. The test is rule 12's: if a reader would be wrong to treat the list as
everything, mark it open.

## 16. No End Punctuation on Bullets

A bullet ends without a semicolon, period or comma. Stated 2026-11-03.

> A request goes to review if any of these is true:
>
> - it needs money, of any amount
> - it needs more than 4 hours

Not:

> - it needs money, of any amount;
> - it needs more than 4 hours.

The rule names those three marks; a bullet that's a question keeps its question mark. Apply it
to new writing.
