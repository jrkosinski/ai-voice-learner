"""The workspace port: the documents a person writes in, and the baselines kept beside them."""

from __future__ import annotations

from typing import Protocol

from voice_learner.core.baselines import Baseline


class Workspace(Protocol):
    """Documents by name, each with the baseline of what the model last wrote into it."""

    def check(self, document: str) -> None:
        """Raise `WritingError` for a document that can't be written.

        Outside the workspace, inside its baselines, not a file, or read-only: each is refused, so
        a caller can check before paying for the model.
        """
        ...

    def exists(self, document: str) -> bool:
        """Say whether the document is there."""
        ...

    def read(self, document: str) -> str:
        """Return the document's text, raising `WritingError` if it isn't there."""
        ...

    def baseline(self, document: str) -> Baseline | None:
        """Return the document's baseline, or None if nothing has been written into it."""
        ...

    def keep(
        self, document: str, baseline: Baseline, *, expected: str | None, replace: bool = False
    ) -> None:
        """Write the baseline's text into the document, and keep the baseline beside it.

        `expected` is the document's text when it was read, or None when there was no document.
        If the document no longer matches it, the person changed it while the model was answering,
        and nothing is written. A document with a baseline already is refused unless `replace`.
        Failures are `WritingError`.
        """
        ...

    def keep_baseline(self, document: str, baseline: Baseline) -> None:
        """Keep a new baseline beside the document, leaving the document itself alone.

        A learn moves a baseline on this way. A failure to write it is an `OSError`.
        """
        ...
