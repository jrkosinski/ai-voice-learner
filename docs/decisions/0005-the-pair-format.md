# 0005: Pairs Are Content-Addressed Records, One JSON Line Each

Decided 2026-12-05.

## Decision

A pair is an immutable value: before, after, channel, the time it was recorded (in UTC), context
(names to text) and an optional reason (text, tags or both). A pair whose before and after are the
same is refused; it records no correction. So is text that isn't valid Unicode. Its id is the
first 16 hex characters of a SHA-256 of the correction, written canonically: everything but the
time it was recorded.

A voice's pairs live in `pairs.jsonl`, one JSON object a line, with a format version on every
line. The file is appended to and never rewritten. Appending skips a pair whose id is in the file
already, and reading returns a repeated line once. Reading is strict: an unknown field, a version
this code doesn't read, a malformed value, or an id that doesn't match the content is an error
naming the line.

A last line with no newline is a write that didn't finish, unless it reads as a whole pair.
Reading skips it, and the next append cuts it off before writing; it's the only change ever made
to bytes already in the file.

The core never reads the clock. The time a pair was recorded is passed in by whatever made the
pair, and the architecture test refuses `now()`, `today()` and `utcnow()` in the core and the
ports.

## Why

- Layer 1 is the evidence every count, gate and eval rests on. A pair changed after the fact
  isn't the correction that was made; the id check turns a hand edit into an error instead of a
  quietly different record
- An id from the correction makes recording idempotent: an adapter that sees the same edit twice,
  on two runs a day apart, records one pair, keeping the first time, with no bookkeeping. The cost
  is that the same correction made twice in the same context counts once; repeats show up across
  documents and contexts, where the ids differ
- One interrupted write mustn't leave a log nobody can read, and the bytes it left were never a
  record
- JSON lines append without rewriting the file, diff line by line in git, and read in any language
- A version on every line lets a later format sit beside this one, and lets old code refuse a line
  it can't read instead of misreading it
- A core that can't read the clock gives the same answer for the same input, which is what makes
  the replay gate and the eval repeatable

## Consequences

- Correcting a wrong pair means a new pair, or a later format that can retract one
- The id doesn't cover the format version; a later version has to keep the same content producing
  the same id, or say how ids move
