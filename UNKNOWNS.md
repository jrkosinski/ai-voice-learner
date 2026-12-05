# Unknowns

What's open, newest first, dated.

## 2026-12-05

- **The release workflow hasn't run.** Its first run is the `v0.0.1` tag, once PyPI knows the
  trusted publisher. The tag check, the on-main check, the build and the metadata check were run
  locally, and actionlint passes the workflow; the CI call, the handoff between jobs, the upload
  and the GitHub release haven't been seen working
- **Nothing in GitHub limits who can tag, or which tags may publish.** Only the owner has write
  access today. A tag ruleset and a `v*` rule on the `pypi` environment would hold that in GitHub's
  settings; they wait with protecting main
- **Main isn't protected yet.** The CI checks have run and can be made required on main; that's put
  off for now. Until then a failing check doesn't block a merge
- **The core's standard library list is a first guess.** `PURE_STDLIB` in
  `tests/test_architecture.py` holds modules that plainly do no I/O. The first real core code will
  show what's missing, and each addition is a decision for review
- **The purity check guards against accidents.** It catches I/O builtins used directly or passed
  as values, `__builtins__`, and I/O modules reached through an imported module. A deliberate
  bypass still gets past it: `getattr` with a string, or an I/O module reached through an object
  instead of a module. A name bound anywhere in a module counts for the whole module, which errs
  toward missing a shadowed builtin
