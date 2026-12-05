"""A step that failed partway: its error, what it used, and what it had made before it failed."""

from __future__ import annotations

from voice_learner.ports.model import Usage


class UnfinishedError(Exception):
    """A step of a message that failed after part of it was done.

    `draft` is the cold answer an agent had made before its rewrite failed; `judgement` is the
    user's verdict before its revision failed. `usage` counts every call the step made.
    """

    def __init__(
        self,
        message: str,
        *,
        usage: Usage,
        draft: str | None = None,
        judgement: str | None = None,
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.draft = draft
        self.judgement = judgement
