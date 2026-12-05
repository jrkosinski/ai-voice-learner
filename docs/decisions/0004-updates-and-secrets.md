# 0004: Weekly Dependency Updates, and Secrets Caught Before They're Pushed

Decided 2026-12-05.

## Decision

Dependabot proposes updates once a week: one pull request for the Python packages in `uv.lock`,
one for the pinned GitHub Actions, and one for the pre-commit hooks pinned to commits. A release
has to be a week old before it's proposed. Security fixes skip both rules: Dependabot security
updates, a repo setting, opens a pull request as soon as an advisory names a dependency.

Secrets are checked in three places:

- at commit time, by the gitleaks pre-commit hook, on what's staged
- in CI, by the same gitleaks build, on every commit reachable from the checked-out commit
- at push time, by GitHub's secret scanning push protection, on for the repo

## Why

- Grouped weekly updates keep the noise to a few pull requests a week at most, and CI checks each
  one like any other change
- A week's wait means a compromised or broken release is usually pulled before it's proposed.
  Security fixes are the exception, since waiting is the risk there
- A key caught at commit time never reaches the history. The CI scan covers commits made without
  the hooks installed, and covers a key that was committed and then deleted: deleting a file
  doesn't take it out of the history
- The CI scan reads the history behind the commit it checks, and no other branch. A key pushed to
  some other branch fails that branch's runs and leaves the rest alone
- The Claude adapter brings an API key into the working tree. gitleaks has rules for Anthropic's
  key formats

## Consequences

- The first `pre-commit` run builds gitleaks, with a Go toolchain pre-commit downloads at the
  version pinned in `.pre-commit-config.yaml`, whatever Go is installed
- gitleaks comes from its own hook repo, pinned to a commit. It isn't on PyPI, which makes it the
  second exception to decision 0002, after pre-commit's own file checks
- A secret found in the history has to be revoked, not just removed: anyone who saw the commit has
  it. Once it's revoked, the fingerprint the history scan printed for it, which names the commit,
  goes in `.gitleaksignore`, and the scan passes again without rewriting history. A new gitleaks
  rule that matches an old commit is handled the same way. A key caught at commit time never
  reached the history and gets no entry: its fingerprint names no commit, and as an ignore entry it
  would skip every later match at that file and line
- Dependabot's uv has to fall inside `required-version` in `pyproject.toml`, or the uv updates stop
  opening; the bound covers a whole uv release line for that reason
