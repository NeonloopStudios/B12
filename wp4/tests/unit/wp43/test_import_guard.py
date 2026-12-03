# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-03
"""Import guard: wp43 imports no other work package (wp4/README.md, section 2)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

WP43_DIR = Path(__file__).resolve().parents[3] / "src" / "wp43"
FORBIDDEN = ("wp2", "wp3", "wp41", "wp42", "b12wp2", "b12wp3")


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def test_import_guard_scans_the_wp43_modules() -> None:
    files = sorted(WP43_DIR.glob("*.py"))

    assert {f.name for f in files} >= {"atmosphere.py", "speeds.py", "vn_diagram.py"}


@pytest.mark.parametrize("path", sorted(WP43_DIR.glob("*.py")), ids=lambda p: p.name)
def test_wp43_module_imports_no_other_work_package(path: Path) -> None:
    roots = _imported_roots(path)

    assert roots.isdisjoint(FORBIDDEN), f"{path.name} imports {roots & set(FORBIDDEN)}"
