"""A workspace in memory: documents and their baselines held in dictionaries, no files."""

from __future__ import annotations

from collections.abc import Mapping

from voice_learner.core.baselines import Baseline
from voice_learner.core.writing import WritingError


class MemoryWorkspace:
    """A `Workspace` that keeps everything in memory, for an eval or a test.

    Documents are named by any non-blank text. It keeps the port's promises as the folder does: a
    document that changed since it was read isn't written, and a baseline is written over only
    when asked. It holds no lock; one thread uses it at a time.
    """

    def __init__(self, documents: Mapping[str, str] | None = None) -> None:
        """Start with these documents, copied; none, by default."""
        self.documents: dict[str, str] = dict(documents or {})
        self.baselines: dict[str, Baseline] = {}

    def check(self, document: str) -> None:
        """Refuse a blank name; any other can be written."""
        if not document.strip():
            raise WritingError("a document needs a name")

    def exists(self, document: str) -> bool:
        """Say whether the document is there."""
        return document in self.documents

    def read(self, document: str) -> str:
        """Return the document's text."""
        if document not in self.documents:
            raise WritingError(f"no document {document}")
        return self.documents[document]

    def baseline(self, document: str) -> Baseline | None:
        """Return the document's baseline, or None if nothing has been written into it."""
        return self.baselines.get(document)

    def keep(
        self, document: str, baseline: Baseline, *, expected: str | None, replace: bool = False
    ) -> None:
        """Write the baseline's text into the document, and keep the baseline beside it."""
        self.check(document)
        if document in self.baselines and not replace:
            raise WritingError(f"{document} has a baseline already; pass replace to write over it")
        if self.documents.get(document) != expected:
            raise WritingError(
                f"{document} changed while the model was answering; nothing was written"
            )
        self.documents[document] = baseline.text
        self.baselines[document] = baseline

    def keep_baseline(self, document: str, baseline: Baseline) -> None:
        """Keep a new baseline for the document, leaving the document alone."""
        self.check(document)
        self.baselines[document] = baseline
