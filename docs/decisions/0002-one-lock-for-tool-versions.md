# 0002: One Lock File Sets Every Tool Version

Decided 2026-12-05.

## Decision

Every tool the project runs (ruff, mypy, pytest, pre-commit) is a dev dependency, pinned in
`uv.lock`. Their pre-commit hooks are local hooks that call `uv run --frozen`; a hook runs the same
version as CI and as a developer's shell. Only the generic file checks come from pre-commit's own
repository, pinned to a commit.

uv itself can't be in its own lock. `required-version` in `pyproject.toml` bounds it to the release
line the build backend comes from, and CI's setup step reads it from there.

GitHub Actions are pinned to commit hashes, with the release tag in a comment.

## Why

A tool pinned in `.pre-commit-config.yaml` and again in `uv.lock` drifts apart over time, and then
the hook and CI disagree about the same file. One lock file leaves one version to update.

A tag can be moved to other code; a commit hash can't. A pinned action runs the code that was
reviewed.
