"""Reading a document's history out of a git repo, with the `git` command.

A version is a commit on the repo's first-parent line that changed the document, with the
document's text there, the commit's time, whether a Claude co-author line says Claude made it, and
whether it's a merge. A side branch's own commits aren't on the line; its changes reach the line in
the merge, which says nothing about who made them. A commit that deleted the document isn't a
version. The log is read with signatures turned off, whatever the user's git config says.
"""

from __future__ import annotations

import fnmatch
import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath

CLAUDE = "co-authored-by: claude"
RECORD, FIELD = "\x1e", "\x1f"


@dataclass(frozen=True, slots=True)
class Version:
    """One version of a document."""

    commit: str
    time: datetime
    text: str
    by_claude: bool
    merge: bool = False


def toplevel(path: Path) -> Path:
    """The top folder of the git work tree that holds `path`."""
    return Path(_git(path, "rev-parse", "--show-toplevel").strip()).resolve()


def inside_work_tree(path: Path) -> bool:
    """Whether `path`, or the nearest folder above it that exists, is inside a git work tree."""
    existing = path.absolute()
    while not existing.exists():
        existing = existing.parent
    if existing.is_file():
        existing = existing.parent
    try:
        return _git(existing, "rev-parse", "--is-inside-work-tree").strip() == "true"
    except subprocess.CalledProcessError:
        return False


def tracked(top: Path, path: str) -> str:
    """The repo's own name for a file it tracks, from a path relative to its top or absolute."""
    given = Path(path)
    if given.is_absolute():
        given = given.resolve().relative_to(top)
    name = PurePosixPath(os.path.normpath(given)).as_posix()
    try:
        _git(top, "ls-files", "--error-unmatch", "--", name)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"{path} isn't tracked in the repo") from error
    return name


def markdown_files(repo: Path, *, exclude: Sequence[str]) -> list[str]:
    """The Markdown files the repo tracks now, less those matching an excluded pattern."""
    names = _git(repo, "ls-files", "-z", "--", "*.md").split("\0")
    return [
        name
        for name in names
        if name and not any(fnmatch.fnmatch(name, pattern) for pattern in exclude)
    ]


def versions(repo: Path, path: str) -> list[Version]:
    """Every version of the document on the first-parent line, oldest first."""
    log = _git(
        repo,
        "-c",
        "log.showSignature=false",
        "log",
        "--no-show-signature",
        "--first-parent",
        "--reverse",
        f"--format=%H{FIELD}%P{FIELD}%aI{FIELD}%B{RECORD}",
        "--",
        path,
    )
    found: list[Version] = []
    for record in log.split(RECORD):
        if not record.strip():
            continue
        commit, parents, time, message = record.strip("\n").split(FIELD, 3)
        try:
            text = _git(repo, "show", f"{commit}:{path}")
        except subprocess.CalledProcessError:
            continue
        by_claude = CLAUDE in message.lower()
        merge = len(parents.split()) > 1
        found.append(Version(commit, datetime.fromisoformat(time), text, by_claude, merge))
    return found


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    return done.stdout
