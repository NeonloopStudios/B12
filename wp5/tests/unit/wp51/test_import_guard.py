# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""Import guard: wp51 must not import other work packages or sibling wp5*."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

WP51_DIR = Path(__file__).resolve().parents[3] / "src" / "wp51"
FORBIDDEN = (
    "wp2",
    "wp3",
    "wp4",
    "wp41",
    "wp42",
    "wp43",
    "wp52",
    "wp53",
    "configs",
    "b12wp2",
    "b12wp3",
)


def _imported_roots(path: Path) -> set[str]:
    """Return all top-level absolute module names imported by ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_import_guard_scans_wp51_modules() -> None:
    files = sorted(WP51_DIR.glob("*.py"))

    assert {f.name for f in files} >= {
        "__init__.py",
        "config.py",
        "normal_stress.py",
        "section.py",
    }


@pytest.mark.parametrize(
    "path", sorted(WP51_DIR.glob("*.py")), ids=lambda p: p.name
)
def test_wp51_module_imports_no_forbidden_packages(path: Path) -> None:
    roots = _imported_roots(path)

    assert roots.isdisjoint(FORBIDDEN), (
        f"{path.name} imports forbidden modules: {sorted(roots & set(FORBIDDEN))}"
    )
