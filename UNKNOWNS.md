# Unknowns

What's open, newest first, dated.

## 2026-12-05

- **Main isn't protected yet.** GitHub offers a check as required only once it has run. After the
  skeleton's pull request runs them, the CI checks can be made required on main; until then a
  failing check doesn't block a merge
- **The core's standard library list is a first guess.** `PURE_STDLIB` in
  `tests/test_architecture.py` holds modules that plainly do no I/O. The first real core code will
  show what's missing, and each addition is a decision for review
- **The purity check guards against accidents.** It catches I/O builtins used directly or passed
  as values, `__builtins__`, and I/O modules reached through an imported module. A deliberate
  bypass still gets past it: `getattr` with a string, or an I/O module reached through an object
  instead of a module. A name bound anywhere in a module counts for the whole module, which errs
  toward missing a shadowed builtin
