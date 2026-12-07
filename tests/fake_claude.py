"""A stand-in for the `claude` binary, for the Claude Code adapter's tests. It never calls a model.

`make(folder, scenario)` writes an executable script that records its arguments, its stdin, its
working folder, the system prompt file's text and its environment to `calls.jsonl` beside it, then
answers as the scenario says: a JSON result, an error, text that isn't JSON, or a long sleep.
"""

from __future__ import annotations

import json
import stat
import sys
from pathlib import Path

SCRIPT = """#!{python}
import json, os, sys, time
from pathlib import Path

args = sys.argv[1:]
if args == ["--version"]:
    print("{version} (Claude Code)")
    sys.exit(0)
system = None
if "--system-prompt-file" in args:
    system = Path(args[args.index("--system-prompt-file") + 1]).read_text(encoding="utf-8")
record = {{
    "args": args,
    "stdin": sys.stdin.read(),
    "cwd": os.getcwd(),
    "cwd_files": sorted(os.listdir(os.getcwd())),
    "system": system,
    "env_api_key": os.environ.get("ANTHROPIC_API_KEY"),
    "env": {{key: value for key, value in os.environ.items()
            if key.startswith(("ANTHROPIC_", "CLAUDE"))}},
}}
with open(Path(__file__).with_name("calls.jsonl"), "a", encoding="utf-8") as log:
    log.write(json.dumps(record) + "\\n")
scenario = {scenario!r}
if scenario == "sleep":
    time.sleep(30)
if scenario == "not json":
    print("Something went wrong before any JSON.")
    print("details on stderr", file=sys.stderr)
    sys.exit(2)
usage = {{"input_tokens": 3, "output_tokens": 7, "cache_read_input_tokens": 11,
          "cache_creation_input_tokens": 13}}
answer = {{"type": "result", "subtype": "success", "is_error": False, "result": "  Drafted.\\n",
           "stop_reason": "end_turn", "terminal_reason": "completed", "api_error_status": None,
           "usage": usage, "modelUsage": {{"claude-haiku-5-5": {{"outputTokens": 40}},
                                           "claude-opus-5-5": {{"outputTokens": 7}}}}}}
errors = {{
    "404": (404, "There's an issue with the selected model."),
    "401": (401, "Not logged in."),
    "429": (429, "You've hit your usage limit."),
    "529": (529, "Overloaded."),
}}
if scenario in errors:
    status, message = errors[scenario]
    answer.update(is_error=True, terminal_reason="api_error", api_error_status=status,
                  result=message, stop_reason="stop_sequence")
if scenario == "refusal":
    answer.update(is_error=True, stop_reason="refusal", result="", api_error_status=None)
if scenario == "max_tokens":
    answer.update(is_error=True, api_error="max_output_tokens", result="Cut",
                  stop_reason="max_tokens")
if scenario == "not logged in":
    answer.update(is_error=True, api_error_status=None, result="Not logged in · Please run /login")
if scenario == "login refused":
    answer.update(is_error=True, api_error_status=None, api_error="stored_login_refused",
                  result="The stored login was refused.")
if scenario == "usage limit":
    answer.update(is_error=True, api_error_status=None, api_error="usage_limit_reached",
                  result="You've reached your usage limit.")
if scenario == "invalid":
    answer.update(is_error=True, api_error_status=None, api_error_type="invalid_request_error",
                  result="The request is invalid.")
if scenario == "empty":
    answer.update(result="")
if scenario == "odd stop":
    answer.update(stop_reason="pause_turn")
if scenario == "execution error":
    answer.update(is_error=True, subtype="error_during_execution", result=None,
                  errors=["boom happened"], terminal_reason="error")
if scenario == "both models":
    answer["modelUsage"] = {{"claude-opus-5-5": {{"outputTokens": 1}},
                             "claude-sonnet-5-5": {{"outputTokens": 7}},
                             "claude-haiku-5-5": {{"outputTokens": 40}}}}
if scenario == "bad bytes":
    sys.stdout.buffer.write(b"\\xff\\xfe not text")
    sys.exit(3)
if scenario == "fallback":
    answer["modelUsage"] = {{"claude-sonnet-5-5": {{"outputTokens": 7}}}}
if scenario == "housekeeping only":
    answer["modelUsage"] = {{"claude-haiku-5-5": {{"outputTokens": 40}}}}
print(json.dumps(answer))
sys.exit(1 if answer["is_error"] else 0)
"""


def make(folder: Path, scenario: str = "ok", *, version: str = "2.1.332") -> Path:
    """Write a fake `claude` into the folder and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    binary = folder / "claude"
    script = SCRIPT.format(python=sys.executable, scenario=scenario, version=version)
    binary.write_text(script, encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    return binary


def calls(binary: Path) -> list[dict[str, object]]:
    """Every call the fake was given, in order."""
    log = binary.with_name("calls.jsonl")
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
