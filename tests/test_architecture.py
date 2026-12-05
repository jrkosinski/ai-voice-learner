"""The core and the ports stay pure: no adapters, no I/O, no third-party code.

The rule is checked by reading the source, without importing it. A module under
`voice_learner.core` or `voice_learner.ports` may import only other core and port modules and the
standard library modules in `PURE_STDLIB`. It may not use the builtins that do I/O or run code
built at runtime, read the clock, or reach a module the list doesn't allow through one it does
(`json.codecs`). Adding a module to `PURE_STDLIB` is a design decision, and it belongs in review.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import ModuleType

import pytest

PACKAGE = "voice_learner"
SRC = Path(__file__).resolve().parents[1] / "src"
PURE_PARTS = frozenset({"core", "ports"})

# Standard library modules that do no I/O. Grown on purpose, one reviewed addition at a time.
PURE_STDLIB = frozenset(
    {
        "__future__",
        "abc",
        "collections",
        "dataclasses",
        "datetime",
        "difflib",
        "enum",
        "functools",
        "hashlib",
        "itertools",
        "json",
        "math",
        "re",
        "statistics",
        "string",
        "textwrap",
        "tomllib",
        "types",
        "typing",
    }
)

# Builtins that do I/O, and builtins that run code built at runtime. A pure module may not use
# either, called or passed as a value, unless it binds the name itself.
IO_BUILTINS = frozenset({"breakpoint", "exit", "help", "input", "open", "print", "quit"})
DYNAMIC_BUILTINS = frozenset({"__import__", "compile", "eval", "exec"})
FORBIDDEN_BUILTINS = IO_BUILTINS | DYNAMIC_BUILTINS

# Methods that read the clock. `datetime` is allowed for its types; the time itself is passed in.
CLOCK_READS = frozenset({"now", "today", "utcnow"})


def module_name(path: Path) -> str:
    """Return the dotted module name of a source file under `src/`."""
    relative = path.relative_to(SRC).with_suffix("")
    parts = relative.parts[:-1] if relative.name == "__init__" else relative.parts
    return ".".join(parts)


def resolve_relative(module: str, *, is_package: bool, level: int, target: str | None) -> str:
    """Turn a relative import inside `module` into an absolute module name."""
    base = module.split(".")
    if not is_package:
        base = base[:-1]
    base = base[: len(base) - (level - 1)]
    return ".".join([*base, target] if target else base)


def is_allowed(name: str) -> bool:
    """Say whether a pure module may import `name`."""
    parts = name.split(".")
    if parts[0] == PACKAGE:
        return len(parts) > 1 and parts[1] in PURE_PARTS
    return parts[0] in PURE_STDLIB


def import_base(node: ast.ImportFrom, module: str, *, is_package: bool) -> str:
    """The absolute module a `from ... import` reads from."""
    if node.level:
        return resolve_relative(module, is_package=is_package, level=node.level, target=node.module)
    return node.module or ""


def imported_names(
    node: ast.Import | ast.ImportFrom, module: str, *, is_package: bool
) -> list[str]:
    """List the absolute names an import statement brings in."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    source = import_base(node, module, is_package=is_package)
    # `from voice_learner import adapters` names the part in the alias; each alias gets checked.
    if source.split(".")[0] == PACKAGE:
        return [f"{source}.{alias.name}" for alias in node.names]
    return [source]


def import_sources(tree: ast.Module, module: str, *, is_package: bool) -> dict[str, str]:
    """Map each name an import binds to the dotted path it stands for."""
    sources: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                first = alias.name.split(".")[0]
                sources[alias.asname or first] = alias.name if alias.asname else first
        elif isinstance(node, ast.ImportFrom):
            base = import_base(node, module, is_package=is_package)
            for alias in node.names:
                sources[alias.asname or alias.name] = f"{base}.{alias.name}"
    return sources


def bound_names(tree: ast.Module) -> set[str]:
    """Return the names the module binds anywhere: definitions, parameters, assignments, imports.

    Scopes aren't told apart: a name bound in one function counts for the whole module. That errs
    toward letting a shadowing name through, never toward a false alarm.
    """
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store | ast.Del):
            bound.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            bound.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return bound


def attribute_path(node: ast.Attribute) -> list[str] | None:
    """Return `a.b.c` as its parts, or None when the chain doesn't start at a plain name."""
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return [current.id, *reversed(parts)]


def module_outside_the_list(dotted: str) -> str | None:
    """Follow `dotted` from the longest part that imports; name the module it ends at, if refused.

    Only paths that start at an allowed module are followed, and only allowed modules are imported
    to follow them. An allowed module's own imports are reachable as its attributes
    (`json.codecs`, `enum.bltns`), and this finds every one, whatever the Python version.
    """
    if not is_allowed(dotted):
        return None
    parts = dotted.split(".")
    for split in range(len(parts), 0, -1):
        try:
            current: object = importlib.import_module(".".join(parts[:split]))
        except ImportError:
            continue
        for part in parts[split:]:
            current = getattr(current, part, None)
            if not isinstance(current, ModuleType):
                return None
        if isinstance(current, ModuleType) and not is_allowed(current.__name__):
            return current.__name__
        return None
    return None


def violations(source: str, module: str, *, is_package: bool = False) -> list[str]:
    """Return one line for each import or name in `source` that breaks the purity rule."""
    tree = ast.parse(source)
    bound = bound_names(tree)
    sources = import_sources(tree, module, is_package=is_package)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            found += [
                f"{module}:{node.lineno} imports {name}"
                for name in imported_names(node, module, is_package=is_package)
                if not is_allowed(name)
            ]
            if isinstance(node, ast.ImportFrom):
                base = import_base(node, module, is_package=is_package)
                for alias in node.names:
                    reached = module_outside_the_list(f"{base}.{alias.name}")
                    if reached:
                        found.append(f"{module}:{node.lineno} imports {reached} from {base}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id == "__builtins__" or (
                node.id in FORBIDDEN_BUILTINS and node.id not in bound
            ):
                found.append(f"{module}:{node.lineno} uses {node.id}")
        elif isinstance(node, ast.Attribute):
            path = attribute_path(node)
            if path is None or path[0] not in sources:
                continue
            if node.attr in CLOCK_READS:
                found.append(f"{module}:{node.lineno} reads the clock with {node.attr}")
            reached = module_outside_the_list(".".join([sources[path[0]], *path[1:]]))
            if reached:
                found.append(f"{module}:{node.lineno} reaches {reached} through {path[0]}")
    return found


def pure_modules() -> list[Path]:
    """Every source file in the core and the ports."""
    return sorted(path for part in PURE_PARTS for path in (SRC / PACKAGE / part).rglob("*.py"))


@pytest.mark.parametrize("part", sorted(PURE_PARTS))
def test_pure_part_exists(part: str) -> None:
    assert list((SRC / PACKAGE / part).rglob("*.py")), f"no modules found under {part}"


@pytest.mark.parametrize("path", pure_modules(), ids=module_name)
def test_pure_module_stays_pure(path: Path) -> None:
    source = path.read_text(encoding="utf-8")
    is_package = path.name == "__init__.py"
    assert violations(source, module_name(path), is_package=is_package) == []


@pytest.mark.parametrize(
    "source",
    [
        "import os",
        "from pathlib import Path",
        "import anthropic",
        "import importlib",
        "import voice_learner",
        "from voice_learner import __version__",
        "from voice_learner import adapters",
        "from voice_learner.adapters import files",
        "from ..adapters import files",
        "from .. import adapters",
        "open('voice.toml')",
        "print('hello')",
        "__import__('os')",
        "def f() -> None:\n    import socket",
        "list(map(print, rules))",
        "write = open",
        "sorted(rules, key=input)",
        "getattr(__builtins__, 'open')",
        "help(rules)",
        "exit()",
        "import dataclasses\ndataclasses.sys.stdout.write('x')",
        "import typing\ntyping.sys.modules",
        "from dataclasses import sys",
        "eval('1')",
        "from datetime import datetime\ndatetime.now()",
        "from datetime import UTC, datetime\ndatetime.now(UTC)",
        "import datetime\ndatetime.date.today()",
        "from datetime import datetime\ndatetime.utcnow()",
        "import time",
        "import json\njson.codecs.open('voice.toml')",
        "from json import codecs",
        "import enum\nenum.bltns.open('voice.toml')",
        "import statistics\nstatistics.random.random()",
        "import collections\ncollections._sys.stdout",
        "from datetime import datetime\nfrom dataclasses import field\n"
        "field(default_factory=datetime.now)",
        "from datetime import date\nsorted(xs, key=date.today)",
        "from datetime import datetime as dt\nnow = dt.now",
    ],
)
def test_refuses(source: str) -> None:
    assert violations(source, "voice_learner.core.pairs")


@pytest.mark.parametrize(
    "source",
    [
        "from __future__ import annotations",
        "from collections.abc import Iterable",
        "from dataclasses import dataclass",
        "import difflib",
        "from voice_learner.ports import model",
        "from voice_learner.core.pairs import Pair",
        "from .layers import Rule",
        "from . import layers",
        "from ..ports.model import Model",
        "def compile(rules: list[str]) -> str:\n    return ''\ncompile([])",
        "def echo(input: str) -> str:\n    return input",
        "class Draft:\n    def print(self) -> str:\n        return ''\nDraft().print()",
        "import dataclasses\ndataclasses.field",
        "from datetime import UTC, datetime\ndatetime(2026, 12, 5, tzinfo=UTC)",
        "from datetime import datetime\ndatetime.fromisoformat('2026-12-05T09:30:00+00:00')",
        "import hashlib\nhashlib.sha256(b'pair').hexdigest()",
        "import json\njson.dumps({})",
        "import json\njson.decoder.JSONDecodeError",
        "import dataclasses\ndataclasses.re.compile('x')",
        "class Calendar:\n    def today(self) -> str:\n        return ''\nCalendar().today()",
        "def stamp(clock: object) -> object:\n    return clock.now()",
    ],
)
def test_allows(source: str) -> None:
    assert violations(source, "voice_learner.core.pairs") == []


def test_relative_imports_resolve_from_a_package() -> None:
    assert violations("from . import pairs", "voice_learner.core", is_package=True) == []
    assert violations("from .. import adapters", "voice_learner.core", is_package=True)


def module_attributes_outside_the_list() -> list[str]:
    """Every `module.attribute` in PURE_STDLIB that is itself a module the list doesn't allow."""
    reached = []
    for name in sorted(PURE_STDLIB):
        module = importlib.import_module(name)
        for attribute in sorted(dir(module)):
            value = getattr(module, attribute, None)
            if isinstance(value, ModuleType) and not is_allowed(value.__name__):
                reached.append(f"{name}.{attribute}")
    return reached


@pytest.mark.parametrize("dotted", module_attributes_outside_the_list())
def test_every_module_reachable_through_an_allowed_one_is_refused(dotted: str) -> None:
    root, attribute = dotted.split(".", 1)
    assert violations(f"import {root}\n{root}.{attribute}", "voice_learner.core.pairs")
    assert violations(f"from {root} import {attribute}", "voice_learner.core.pairs")
