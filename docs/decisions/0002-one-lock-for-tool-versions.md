# 0002: One Lock File Sets Every Tool Version

Decided 2026-12-05.

## Decision

Every tool the project runs is pinned in `uv.lock`. The ones used everywhere (ruff, mypy, pytest,
pre-commit) are dev dependencies. A tool one job needs gets its own dependency group, installed
only where it's used: `release` for twine, `workflows` for actionlint, the shellcheck it calls and
check-jsonschema for `dependabot.yml`. The dev environment stays small, and a test job never
installs a tool it doesn't run.

The pre-commit hooks for these tools are local hooks that call `uv run --frozen`, with `--isolated`
for a tool in its own group; a hook runs the same version as CI and as a developer's shell. Two
repositories supply hooks of their own instead, pinned to commits: pre-commit's, with the generic
file checks, and gitleaks's, since gitleaks isn't on PyPI (decision 0004). Dependabot updates both
pins.

uv itself can't be in its own lock. `required-version` in `pyproject.toml` bounds it to the release
line the build backend comes from, and CI's setup step reads it from there.

GitHub Actions are pinned to commit hashes, with the release tag in a comment.

## Why

A tool pinned in `.pre-commit-config.yaml` and again in `uv.lock` drifts apart over time, and then
the hook and CI disagree about the same file. One lock file leaves one version to update.

A tag can be moved to other code; a commit hash can't. A pinned action runs the code that was
reviewed.
