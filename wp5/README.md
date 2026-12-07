<!--
SPDX-License-Identifier: GPL-3.0-or-later
Copyright (C) 2026
-->

# WP5 — Detailed Wing Design: Engineering Structure & Coding Standards

This directory contains the WP5 codebase (`wp51`, `wp52`, `wp53`) for AE2111-I System Design. Because multiple engineers contribute here concurrently, every module and pull request must follow the layout, isolation boundaries, and Python standards below.

---

## 1. Sub-packages (AE2111-I WP5 Reader)

- **`wp51` — Buckling analysis [40%]:** shear buckling of spar webs, skin buckling of wing skins, column buckling of L-shaped stringers, compressive strength failure of each component, and spanwise margin-of-safety plots per bay for each design option in WP5.3.
- **`wp52` — Tension analysis [10%]:** tensional strength failure of each component (crack propagation excluded per reader scope) and spanwise margin-of-safety plots for each design option in WP5.3.
- **`wp53` — Final wing box design [50%]:** completed functional analysis, load cases table, requirement analysis, rib spacing and trade-off across at least two distinct internal wing box layouts, compliance matrix, and root cross-section CAD technical drawing.

---

## 2. Directory Layout

```text
wp5/
├── configs/        # Versioned configuration data (shared + per sub-package)
│   ├── wp51/
│   ├── wp52/
│   └── wp53/
├── scripts/        # Thin, runnable entry-point scripts (one file per step)
├── src/
│   ├── wp51/       # WP5.1 sub-package (self-contained)
│   ├── wp52/       # WP5.2 sub-package (self-contained)
│   └── wp53/       # WP5.3 sub-package (self-contained)
├── tests/          # Unit tests mirroring src/ (no __init__.py at tests/ root)
│   └── unit/
│       ├── wp51/   # Unit tests for wp51
│       ├── wp52/   # Unit tests for wp52
│       └── wp53/   # Unit tests for wp53
└── out/            # Generated outputs (CSVs, plots, reports, CAD exports)
    ├── wp51/
    ├── wp52/
    └── wp53/
```

### Mirroring Rule
- `tests/unit/` must mirror `src/` one-to-one: `src/wp51/foo.py` is tested in `tests/unit/wp51/test_foo.py` (and similarly for `wp52` and `wp53`).
- Do **not** place an `__init__.py` in `wp5/tests/` (the repository uses `pytest --import-mode=importlib` in `pyproject.toml` to avoid test module name collisions across work packages).
- Do **not** create a top-level `configs` Python package under `wp5/` with `wp5/` on `PYTHONPATH`, because `wp4/configs` already owns the `configs` module name in `pyproject.toml`. Use versioned data files (JSON/YAML/CSV) loaded into frozen dataclasses, or a distinct package name if Python config modules are added.

---

## 3. Modularity & Package Boundaries

- **Strict sub-package isolation:** `wp51`, `wp52`, and `wp53` must **never** import from one another, nor from `wp2`, `wp3`, or `wp4`. Each sub-package in `src/` is an independent module.
- **No cross-package data via Python imports:** If a WP5 stage consumes outputs from WP4 (e.g., load diagrams, wing box geometry) or another WP5 stage, exchange data through explicit, versioned files (JSON, YAML, or CSV in `out/` or `configs/`) and validate them into frozen dataclasses on load.
- **One-way dependency flow:** `scripts/` may import from `src/wp5*`, never the reverse. Within a sub-package, shared helpers must not import from higher-level feature modules.
- **Enforce with import-guard tests:** Include tests in `tests/unit/wp5*/test_import_guard.py` that verify no module in `wp51`, `wp52`, or `wp53` imports another work package or sibling `wp5*` sub-package.

---

## 4. Verification Gate (Required Before Commit / Merge)

Always invoke tools through the project environment's Python interpreter (`venv\Scripts\python.exe -m <tool>`), never bare `python`, `pytest`, or `mypy`.

Run in order before submitting changes:

1. **Strict type checking:**
   - `venv\Scripts\python.exe -m mypy --strict wp5/src`
2. **Unit tests:**
   - `venv\Scripts\python.exe -m pytest wp5/tests`

Both gates must pass with zero warnings/errors. `wp5` starts clean and is gated independently of earlier work packages.

---

## 5. Python Coding Standards

Summarized from the project's Python rules (Python 3.13+):

### Style & Imports
- Strict PEP 8, **88-character** line limit.
- Include `from __future__ import annotations` at the top of every module.
- Group imports: stdlib → third-party → first-party, sorted alphabetically within each group.

### Typing
- Full type annotations on all function/method signatures, class attributes, and module constants.
- Use `Final`, `ClassVar`, `TypeAlias`, and `NewType` for identifiers that must not be mixed up.
- Use `NDArray[np.float64]` (from `numpy.typing`) instead of bare `np.ndarray`.
- Avoid `Any`. If genuinely unavoidable, add `# type: ignore[<code>]` with an inline explanation.

### Docstrings
- Google-style docstrings are required on every module, class, and public function (with `Args:`, `Returns:`, and `Raises:` sections as applicable).
- Private `_helper` functions require at least a one-line docstring.

### Data, Config & Structure
- **Frozen dataclasses (`@dataclass(frozen=True)`)** for all configuration and structured data interfaces — never pass raw `dict`s across module boundaries.
- Module-level constants: `UPPER_SNAKE_CASE` with `Final`. Non-user constants belong in versioned config files, loaded and validated into frozen dataclasses.
- **Single Responsibility:** keep functions under ~100 lines (excluding dense numerical math) and refactor overly complex logic.
- Remove dead code (unused imports, unreachable branches, superseded helpers) after every edit.

### Errors & Validation
- Raise specific exception types; wrap all file I/O and subprocess calls.
- **Fail loudly** with the offending values — no silent fallbacks.
- Validate numeric bounds using the **positive form**: `if not (x >= 0): raise ...` (this rejects `NaN`, whereas `x < 0` silently passes `NaN`).

### Numerical & Performance
- Vectorize with NumPy/SciPy; avoid Python loops over large arrays.
- Specify explicit `dtype` on every `np.zeros`, `np.ones`, and `np.empty`. Use `float64` where numerical stability requires it (`float32` only when memory dictates and precision is verified).
- Prefer contiguous C-order (`np.ascontiguousarray`) for FFI/BLAS paths, and use in-place operations/views to avoid unnecessary copies.
- Profile (`cProfile`) before optimizing; only optimize measured bottlenecks.

### Forbidden
- Bare `except:` or `except Exception: pass`.
- `TODO`, `FIXME`, or placeholder implementations in committed code.
- Mutable default arguments (e.g., `def f(x=[]):`).
- Wildcard imports (`from module import *`).
- `time.sleep()` in production paths.

---

## 6. General Software Engineering Principles

- **Functional core, imperative shell:** Keep physics, math, and domain logic as pure, deterministic functions/classes in `src/wp5*/`. Keep CLI parsing, file I/O, and plotting orchestration in `scripts/`.
- **Determinism & no global mutable state:** Seed any random number generator explicitly (`np.random.default_rng(seed)`). Never store state in module-level globals; two independent runs or instances must not interfere.
- **Physical & numerical rigor:** Cite equations, units (SI throughout unless explicitly documented), and assumptions in docstrings. Guard domains before calling `sqrt`, `log`, or dividing.
- **Meaningful unit tests:**
  - Test general, non-trivial inputs (avoid `0`, `1`, or symmetric identity values as the primary test case), plus explicit edge/degenerate cases (zero, empty, `NaN`, out-of-range).
  - Assert array `shape` and `dtype` in addition to values, and assert specific exception types on invalid inputs.
  - Keep tests fast and deterministic (no network calls, no sleeping).
- **Scoped commits & code review:** Keep each commit/PR focused on a single sub-package (`wp51`, `wp52`, or `wp53`) with its matching tests. Do not push broken or untested code.
