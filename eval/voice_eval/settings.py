"""A voice's settings written as `voice.toml`, for the voices the evals make from nothing."""

from __future__ import annotations

import json

from voice_learner.core.voice import Settings


def toml(settings: Settings) -> str:
    """The settings as `voice.toml`, every one written out, as `parse_settings` reads it back."""
    lines = [f"name = {_text(settings.name)}", ""]
    if settings.model is not None or settings.effort is not None:
        lines.append("[model]")
        if settings.model is not None:
            lines.append(f"name = {_text(settings.model)}")
        if settings.effort is not None:
            lines.append(f"effort = {_text(settings.effort)}")
        lines.append("")
    lines += [
        "[writing]",
        f"cut_pass = {_switch(settings.cut_pass)}",
        "",
        "[learning]",
        f"graduate_after = {settings.graduate_after}",
        f"read_reasons = {_switch(settings.read_reasons)}",
        f"ask_broken_rules = {_switch(settings.ask_broken_rules)}",
        f"count_bans = {_switch(settings.count_bans)}",
        f"count_swaps = {_switch(settings.count_swaps)}",
        f"graduation = {_text(settings.graduation)}",
        f"replays = {settings.replays}",
        f"judgments = {settings.judgments}",
    ]
    return "\n".join(lines) + "\n"


def _text(value: str) -> str:
    # A JSON string is a TOML basic string, escapes and all.
    return json.dumps(value, ensure_ascii=False)


def _switch(value: bool) -> str:
    return "true" if value else "false"
