# Unknowns

What's open, newest first, dated.

## 2026-12-05

- **Dependabot hasn't run yet.** Its config passed the schema hook and GitHub's own check of the
  file on the pull request, but GitHub runs it from main, after the merge. Unseen so far: how its
  pre-commit updater handles the `# frozen:` comments beside the pinned commits
- **Dependabot's uv and `required-version` can drift apart.** Dependabot's uv updater runs the uv
  its image bundles, and a `required-version` that excludes it stops every uv update, security
  updates included. The bound covers the whole uv release line the project uses; when either moves
  to a new line, the two have to be brought back together
- **The Go version for gitleaks is pinned by hand.** `language_version` in `.pre-commit-config.yaml`
  matches gitleaks's go.mod. A Dependabot bump of gitleaks doesn't raise it; Go's own toolchain
  switching covers a newer go.mod, at the cost of a second download
- **gitleaks catches what its rules know.** A key in a format with no gitleaks rule, or one split
  across lines, gets past it. GitHub's push protection, on for this repo, is a second check at push
  time with its own rules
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
