"""Learns a writer's voice from the edits they make to machine drafts, then drafts in it.

The package has three parts. `core` holds the logic and is pure: pairs in, the voice's layers out,
with no file, network or model calls. `ports` declares what the core needs from the outside.
`adapters` implements the ports and turns each way of interacting into pairs.
`tests/test_architecture.py` holds the line between them.
"""

from importlib.metadata import PackageNotFoundError, version

UNKNOWN_VERSION = "0+unknown"


def __getattr__(name: str) -> str:
    """Read `__version__` from the installed metadata when it's asked for, not at import.

    Importing the core then never touches the disk, and a source tree with nothing installed
    still imports.
    """
    if name == "__version__":
        try:
            return version("ai-voice-learner")
        except PackageNotFoundError:
            return UNKNOWN_VERSION
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
