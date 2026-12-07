"""A before and an after for learning, from outside the workspace: two files, or a git ref.

Each gives the two texts and the context to record with them, for `learn_from_texts`. Two files are
named by their full paths. A git ref gives the before as the file was at that commit and the after
as it is in the work tree, for a repo that commits a draft before editing it; the ref is resolved
to its commit first, which is the one recorded, and a ref that git would read as an option is
refused. A failure to read either side, or no git at all, is a `LearningError`.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from voice_learner.core.learning import LearningError


def from_files(before: Path, after: Path) -> tuple[str, str, dict[str, str]]:
    """The two files' texts, and their full paths as context."""
    return (
        _read(before),
        _read(after),
        {"before": str(before.resolve()), "after": str(after.resolve())},
    )


def from_git(repo: Path, path: str, ref: str) -> tuple[str, str, dict[str, str]]:
    """The file as it was at `ref`, and as it is in the work tree, with its commit as context."""
    if not ref or ref.startswith("-"):
        raise LearningError(f"{ref!r} isn't a ref git can be asked for")
    try:
        found = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
    except LearningError as error:
        raise LearningError(f"git can't find {ref} in {repo}") from error
    commit = found.decode("ascii", "replace").strip()
    before = _decode(_git(repo, "show", f"{commit}:./{path}"), f"{path} at {ref}")
    return before, _read(repo / path), {"path": path, "commit": commit}


def _git(repo: Path, *args: str) -> bytes:
    try:
        done = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    except FileNotFoundError as error:
        raise LearningError("git isn't installed, or isn't on the PATH") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode("utf-8", "replace").strip() or "nothing said"
        raise LearningError(f"git {args[0]} failed: {message}") from error
    return done.stdout


def _read(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise LearningError(f"{path} can't be read: {error.strerror}") from error
    return _decode(data, str(path))


def _decode(data: bytes, name: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise LearningError(f"{name} isn't valid UTF-8") from error
