"""What every test runs under."""

import pytest


@pytest.fixture(autouse=True)
def no_real_claude_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """Name a Claude Code that isn't there, so no test can run the real one by accident.

    A test that needs Claude Code names a fake in `VOICE_LEARNER_CLAUDE_CODE`; one that tests the
    search takes the variable away and sets PATH and HOME to folders of its own.
    """
    monkeypatch.setenv("VOICE_LEARNER_CLAUDE_CODE", "/nonexistent/claude-for-tests")
