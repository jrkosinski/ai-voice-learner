"""A made-up git repo for the mining tests: documents drafted, edited and patterned."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

CLAUDE = "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"


class Repo:
    """A git repo in a folder, with commits at fixed times."""

    def __init__(self, root: Path) -> None:
        """Start an empty repo at `root`."""
        self.root = root
        self.day = 0
        root.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str) -> str:
        """Run git in the repo and return what it printed."""
        env = {
            **os.environ,
            "GIT_AUTHOR_NAME": "Writer",
            "GIT_AUTHOR_EMAIL": "writer@example.com",
            "GIT_COMMITTER_NAME": "Writer",
            "GIT_COMMITTER_EMAIL": "writer@example.com",
            "GIT_AUTHOR_DATE": f"2026-01-{self.day + 1:02d}T10:00:00+00:00",
            "GIT_COMMITTER_DATE": f"2026-01-{self.day + 1:02d}T10:00:00+00:00",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        done = subprocess.run(
            ["git", *args], cwd=self.root, env=env, check=True, capture_output=True, text=True
        )
        return done.stdout

    def commit(self, files: dict[str, str | None], message: str, *, claude: bool = False) -> str:
        """Write (or, for None, remove) the files and commit them; return the commit's hash."""
        self.day += 1
        for name, text in files.items():
            path = self.root / name
            if text is None:
                self.git("rm", "-q", name)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            self.git("add", name)
        body = f"{message}\n\n{CLAUDE}\n" if claude else f"{message}\n"
        self.git("commit", "-q", "-m", body)
        return self.git("rev-parse", "HEAD").strip()

    def switch(self, branch: str, *, new: bool = False) -> None:
        """Switch to a branch, starting it here if it's new."""
        self.git("switch", "-q", *(["-c"] if new else []), branch)

    def merge(self, branch: str) -> str:
        """Merge a branch into this one, always with a merge commit."""
        self.day += 1
        self.git("merge", "-q", "--no-ff", "--no-edit", branch)
        return self.git("rev-parse", "HEAD").strip()
