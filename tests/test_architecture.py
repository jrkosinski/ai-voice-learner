"""The core and the ports stay pure: no adapters, no I/O, no third-party code.

The rule is checked by reading the source, without importing it. A module under
`voice_learner.core` or `voice_learner.ports` may import only other core and port modules and the
standard library modules in `PURE_STDLIB`. It may not use the builtins that do I/O or run code
built at runtime, or reach an I/O module through a module it imports. Adding a module to
`PURE_STDLIB` is a design decision, and it belongs in review.
"""

from __future__ import annotations

import ast
from pathlib import Path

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
        "difflib",
        "enum",
        "functools",
        "itertools",
        "math",
        "re",
        "statistics",
        "string",
        "textwrap",
        "types",
        "typing",
    }
)

# Builtins that do I/O, and builtins that run code built at runtime. A pure module may not use
# either, called or passed as a value, unless it binds the name itself.
IO_BUILTINS = frozenset({"breakpoint", "exit", "help", "input", "open", "print", "quit"})
DYNAMIC_BUILTINS = frozenset({"__import__", "compile", "eval", "exec"})
FORBIDDEN_BUILTINS = IO_BUILTINS | DYNAMIC_BUILTINS

# I/O modules an allowed module happens to import, reachable as its attributes (`dataclasses.sys`).
IO_MODULES = frozenset(
    {
        "builtins",
        "importlib",
        "inspect",
        "io",
        "os",
        "pathlib",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
    }
)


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


def imported_names(
    node: ast.Import | ast.ImportFrom, module: str, *, is_package: bool
) -> list[str]:
    """List the absolute names an import statement brings in."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if node.level:
        source = resolve_relative(
            module, is_package=is_package, level=node.level, target=node.module
        )
    else:
        source = node.module or ""
    # `from voice_learner import adapters` names the part in the alias; each alias gets checked.
    if source.split(".")[0] == PACKAGE:
        return [f"{source}.{alias.name}" for alias in node.names]
    return [source]


def bound_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """Return the names the module binds anywhere, and the subset bound by an import.

    Scopes aren't told apart: a name bound in one function counts for the whole module. That errs
    toward letting a shadowing name through, never toward a false alarm.
    """
    bound: set[str] = set()
    imported: set[str] = set()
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
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                bound.add(name)
                imported.add(name)
    return bound, imported


def root_name(node: ast.expr) -> str | None:
    """Return the name an attribute chain starts from: `dataclasses` for `dataclasses.sys.x`."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def violations(source: str, module: str, *, is_package: bool = False) -> list[str]:
    """Return one line for each import or name in `source` that breaks the purity rule."""
    tree = ast.parse(source)
    bound, imported = bound_names(tree)
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            found += [
                f"{module}:{node.lineno} imports {name}"
                for name in imported_names(node, module, is_package=is_package)
                if not is_allowed(name)
            ]
            if isinstance(node, ast.ImportFrom):
                found += [
                    f"{module}:{node.lineno} imports {alias.name} from {node.module}"
                    for alias in node.names
                    if alias.name in IO_MODULES
                ]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id == "__builtins__" or (
                node.id in FORBIDDEN_BUILTINS and node.id not in bound
            ):
                found.append(f"{module}:{node.lineno} uses {node.id}")
        elif (
            isinstance(node, ast.Attribute)
            and node.attr in IO_MODULES
            and root_name(node) in imported
        ):
            found.append(f"{module}:{node.lineno} reaches {node.attr} through {root_name(node)}")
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
    ],
)
def test_allows(source: str) -> None:
    assert violations(source, "voice_learner.core.pairs") == []


def test_relative_imports_resolve_from_a_package() -> None:
    assert violations("from . import pairs", "voice_learner.core", is_package=True) == []
    assert violations("from .. import adapters", "voice_learner.core", is_package=True)
