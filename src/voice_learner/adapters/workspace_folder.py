"""A workspace on disk: documents in a folder, each baseline in a `.voice/` folder beside it."""

from __future__ import annotations

import os
import secrets
import stat
from collections.abc import Callable
from pathlib import Path

from voice_learner.core.baselines import (
    Baseline,
    BaselineFormatError,
    baseline_from_json,
    baseline_to_json,
)
from voice_learner.core.writing import WritingError

BASELINES = ".voice"


class FolderWorkspace:
    """A `Workspace` rooted at a folder.

    Documents are named by their path inside the folder. A path that leads outside it, by its
    spelling or through a symlink, is refused, and so is one inside a `.voice/` folder: those hold
    baselines. The baseline for `notes/update.md` is `notes/.voice/update.md.json`.

    Files are written whole: the new text goes to a temporary file beside the old one, which then
    takes its place (or, for a new file, takes the name only while it's still free). An existing
    file keeps its permissions; a read-only one is left alone. The document is checked once more
    just before its write, and an edit the person saved since it was read wins.
    """

    def __init__(self, root: Path) -> None:
        """Keep documents in the folder at `root`."""
        self.root = root

    def check(self, document: str) -> None:
        """Refuse a document that can't be written."""
        path = self._path(document)
        if path.exists() and not path.is_file():
            raise WritingError(f"{document} is not a file")
        for target, name in ((path, document), (self._baseline_path(document), "its baseline")):
            if target.exists() and not os.access(target, os.W_OK):
                raise WritingError(f"{name} is read-only; the system leaves it alone")

    def exists(self, document: str) -> bool:
        """Say whether the document is there."""
        return self._path(document).is_file()

    def read(self, document: str) -> str:
        """Return the document's text."""
        path = self._path(document)
        if not path.is_file():
            raise WritingError(f"no file at {document}")
        return _text(path, document, WritingError)

    def baseline(self, document: str) -> Baseline | None:
        """Return the document's baseline, or None if nothing has been written into it."""
        path = self._baseline_path(document)
        if not path.is_file():
            return None
        text = _text(path, path.name, BaselineFormatError)
        try:
            return baseline_from_json(text)
        except BaselineFormatError as error:
            raise BaselineFormatError(f"{path.name}: {error}") from error

    def keep(
        self, document: str, baseline: Baseline, *, expected: str | None, replace: bool = False
    ) -> None:
        """Write the baseline's text into the document, then the baseline beside it."""
        self.check(document)
        path, baseline_path = self._path(document), self._baseline_path(document)
        if baseline_path.is_file() and not replace:
            raise WritingError(f"{document} has a baseline already; pass replace to write over it")
        document_bytes = baseline.text.encode("utf-8")
        baseline_bytes = baseline_to_json(baseline).encode("utf-8")

        def unchanged() -> None:
            current = self.read(document) if path.is_file() else None
            if current != expected:
                raise WritingError(
                    f"{document} changed while the model was answering; nothing was written"
                )

        unchanged()
        _write(path, document_bytes, before_swap=unchanged)
        _write(baseline_path, baseline_bytes)

    def keep_baseline(self, document: str, baseline: Baseline) -> None:
        """Write the baseline beside the document, whole, without touching the document."""
        _write(self._baseline_path(document), baseline_to_json(baseline).encode("utf-8"))

    def _path(self, document: str) -> Path:
        root = self.root.absolute()
        path = Path(os.path.normpath(root / document))
        if not document.strip() or path == root or not path.is_relative_to(root):
            raise WritingError(f"{document!r} is outside the workspace")
        if not path.resolve().is_relative_to(root.resolve()):
            raise WritingError(f"{document} leads outside the workspace through a symlink")
        if BASELINES in path.relative_to(root).parts:
            raise WritingError(f"{document} is inside a {BASELINES} folder, which holds baselines")
        return path

    def _baseline_path(self, document: str) -> Path:
        path = self._path(document)
        baseline = path.parent / BASELINES / f"{path.name}.json"
        if not baseline.resolve().is_relative_to(self.root.resolve()):
            raise WritingError(f"{document}'s baseline leads outside the workspace")
        return baseline


def _text(path: Path, name: str, error: type[Exception]) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as failure:
        raise error(f"{name}: not valid UTF-8") from failure
    except OSError as failure:
        raise error(f"{name}: can't be read: {failure.strerror}") from failure


def _write(path: Path, data: bytes, *, before_swap: Callable[[], None] | None = None) -> None:
    """Write a file whole through a temporary file beside it, keeping an existing file's mode."""
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.parent / f".{target.name}.{secrets.token_hex(4)}.tmp"
    handle = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        if target.exists():
            temporary.chmod(stat.S_IMODE(target.stat().st_mode))
        if before_swap is not None:
            before_swap()
        if target.exists():
            temporary.replace(target)
        else:
            os.link(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
