# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Javier Cortina Galindo
# Created: 2026-12-15
"""WP5.1 runner: minimum-mass sizing sweep of the wingbox internal structure.

Reads ``wingbox_options.json`` and ``sizing_sweep.json`` from ``wp5/configs/wp51``
and the WP4.1 limit loads: BC-1 and BC-2 (bending and shear), LC-1 and LC-2
(torque). Writes to ``wp5/out/wp51/sizing_sweep/``:

* ``best_designs.csv``: lightest design of each concept,
* ``design_options.csv``: selected design options, one letter each,
* ``designs_<concept>.csv``: all designs that pass,
* ``ribs_<concept>.csv``: rib positions of the lightest design,
* ``sensitivity.csv``: lightest design for other constants.

Usage, from the repository root:
    venv\\Scripts\\python.exe wp5/scripts/wp51_sizing_sweep.py
"""

from __future__ import annotations

import csv
import logging
import sys
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from string import ascii_uppercase
from typing import Final

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WP5_SRC = _REPO_ROOT / "wp5" / "src"
if str(_WP5_SRC) not in sys.path:
    sys.path.insert(0, str(_WP5_SRC))

import numpy as np  # noqa: E402

from wp51.config import load_config  # noqa: E402
from wp51.normal_stress import load_wp4_bending_table  # noqa: E402
from wp51.sizing import (  # noqa: E402
    SizedDesign,
    SizingConcept,
    SizingConstants,
    SizingProblem,
    build_problem,
    design_passes,
    load_sizing_config,
    load_wp4_torque_table,
    rib_stations,
    select_options,
    sweep_concept,
)

logger = logging.getLogger("wp51_sizing_sweep")

CONFIG_DIR: Final[Path] = _REPO_ROOT / "wp5" / "configs" / "wp51"
WP41_OUT_DIR: Final[Path] = _REPO_ROOT / "wp4" / "out" / "wp41"
OUT_DIR: Final[Path] = _REPO_ROOT / "wp5" / "out" / "wp51" / "sizing_sweep"
BENDING_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("BC-1", "worst_positive.txt"),
    ("BC-2", "worst_negative.txt"),
)
TORQUE_CASES: Final[tuple[str, ...]] = ("LC-1", "LC-2")
CHECK_STATIONS: Final[int] = 201
M_TO_MM: Final[float] = 1.0e3

DESIGN_COLUMNS: Final[tuple[str, ...]] = (
    "concept",
    "t_skin_mm",
    "t_spar_mm",
    "t_internal_web_mm",
    "stringer_leg_mm",
    "stringer_thickness_mm",
    "stringers_per_skin_by_zone",
    "rib_bays_by_zone",
    "skins_kg",
    "webs_kg",
    "stringers_kg",
    "ribs_kg",
    "total_kg",
)


def _write_csv(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[object]]
) -> None:
    """Write one CSV file."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    except OSError as exc:
        raise OSError(f"Could not write {path}") from exc


def _load_problem(n_stations: int | None = None) -> SizingProblem:
    """Load the configuration and the WP4.1 loads; n_stations replaces the mesh size."""
    sizing = load_sizing_config(CONFIG_DIR / "sizing_sweep.json")
    if n_stations is not None:
        sizing = replace(sizing, stations_per_zone=n_stations)
    return build_problem(
        load_config(CONFIG_DIR / "wingbox_options.json"),
        sizing,
        tuple(
            load_wp4_bending_table(WP41_OUT_DIR / "bending" / filename, case)
            for case, filename in BENDING_CASES
        ),
        tuple(
            load_wp4_torque_table(WP41_OUT_DIR / case / "torque.csv", case)
            for case in TORQUE_CASES
        ),
    )


def _design_row(design: SizedDesign, constants: SizingConstants) -> list[str]:
    """CSV row of one design, in DESIGN_COLUMNS order."""
    leg = design.stringer_leg_m
    lengths = (
        design.t_skin_m,
        design.webs.spar_m,
        design.webs.internal_m,
        leg,
        leg / constants.stringer_leg_ratio,
    )
    mass = design.mass
    masses = (
        mass.skins_kg,
        mass.webs_kg,
        mass.stringers_kg,
        mass.ribs_kg,
        mass.total_kg,
    )
    return [
        design.concept.name,
        *(f"{length * M_TO_MM:.3f}" for length in lengths),
        "/".join(str(count) for count in design.stringer_counts),
        "/".join(str(count) for count in design.bays),
        *(f"{value:.2f}" for value in masses),
    ]


def _warn_at_grid_edge(design: SizedDesign, max_stringers: int) -> None:
    """Warn if the optimum is on the border of the swept range."""
    if max(design.stringer_counts) >= max_stringers:
        logger.warning(
            "%s: optimum has the maximum of %d stringers per skin",
            design.concept.name,
            max_stringers,
        )
    concept = design.concept
    checks = [("skin thickness", design.t_skin_m, concept.skin_thickness_m)]
    if concept.stringer_leg_m is not None:
        checks.append(("stringer leg", design.stringer_leg_m, concept.stringer_leg_m))
    for name, value, grid in checks:
        if min(abs(value - grid.start), abs(value - grid.stop)) < 0.5 * grid.step:
            logger.warning(
                "%s: optimum %s %.4f m is at the edge of the sweep",
                concept.name,
                name,
                value,
            )


def _run_concept(
    problem: SizingProblem, fine: SizingProblem, concept: SizingConcept
) -> tuple[SizedDesign, ...]:
    """Sweep one concept, write its tables and return its designs."""
    designs = sweep_concept(problem, concept)
    constants = problem.sizing.constants
    _write_csv(
        OUT_DIR / f"designs_{concept.name}.csv",
        DESIGN_COLUMNS,
        (_design_row(design, constants) for design in designs),
    )
    if not designs:
        logger.warning("%s: no design passes", concept.name)
        return designs
    best = designs[0]
    _warn_at_grid_edge(best, problem.sizing.max_stringers_per_skin)
    if not design_passes(fine, best):
        raise RuntimeError(f"{concept.name}: lightest design fails on the fine mesh")
    _write_csv(
        OUT_DIR / f"ribs_{concept.name}.csv",
        ("rib", "y_m"),
        (
            [index, f"{y:.4f}"]
            for index, y in enumerate(rib_stations(problem.mesh, best.bays))
        ),
    )
    row = _design_row(best, constants)
    logger.info("%s (%d pass): %s", concept.name, len(designs), ", ".join(row[1:]))
    return designs


def _write_options(
    problem: SizingProblem, fine: SizingProblem, options: Sequence[SizedDesign]
) -> None:
    """Write the design options with their rib pitch and rib positions."""
    rows: list[list[str]] = []
    for letter, design in zip(ascii_uppercase, options, strict=False):
        if not design_passes(fine, design):
            raise RuntimeError(f"option {letter} fails on the fine mesh")
        ribs = rib_stations(problem.mesh, design.bays)
        pitch = np.diff(problem.mesh.zone_edges_m) / np.array(design.bays)
        rows.append(
            [
                letter,
                *_design_row(design, problem.sizing.constants),
                "/".join(f"{value * M_TO_MM:.0f}" for value in pitch),
                str(ribs.size),
                " ".join(f"{y:.3f}" for y in ribs),
            ]
        )
    columns = ("rib_pitch_by_zone_mm", "ribs_per_half_wing", "rib_positions_m")
    _write_csv(
        OUT_DIR / "design_options.csv", ("option", *DESIGN_COLUMNS, *columns), rows
    )


def _run_sensitivity(problem: SizingProblem) -> None:
    """Repeat the sweep of one concept with one constant changed at a time."""
    sizing = problem.sizing
    settings, base = sizing.sensitivity, sizing.constants
    concept = next(c for c in sizing.concepts if c.name == settings.concept)
    variants = [("baseline", "", base)]
    variants += [
        ("rib_thickness_m", f"{value:g}", replace(base, rib_thickness_m=value))
        for value in settings.rib_thickness_m
    ]
    variants += [
        ("stringer_leg_ratio", f"{value:g}", replace(base, stringer_leg_ratio=value))
        for value in settings.stringer_leg_ratio
    ]
    variants += [
        ("column_fixity", f"{value:g}", replace(base, column_fixity=value))
        for value in settings.column_fixity
    ]
    rows: list[list[str]] = []
    for name, value, constants in variants:
        varied = replace(problem, sizing=replace(sizing, constants=constants))
        designs = sweep_concept(varied, concept)
        if not designs:
            logger.warning("sensitivity %s = %s: no design passes", name, value)
            continue
        _warn_at_grid_edge(designs[0], sizing.max_stringers_per_skin)
        rows.append([name, value, *_design_row(designs[0], constants)])
        logger.info("sensitivity %s", ", ".join(rows[-1]))
    _write_csv(
        OUT_DIR / "sensitivity.csv", ("constant", "value", *DESIGN_COLUMNS), rows
    )


def main() -> None:
    """Run the sweep of all concepts and the sensitivity study."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    problem = _load_problem()
    fine = _load_problem(CHECK_STATIONS)
    summary: list[list[str]] = []
    options: list[SizedDesign] = []
    for concept in problem.sizing.concepts:
        designs = _run_concept(problem, fine, concept)
        if designs:
            summary.append(_design_row(designs[0], problem.sizing.constants))
        options += select_options(designs, concept.option_stringer_limits)
    _write_csv(OUT_DIR / "best_designs.csv", DESIGN_COLUMNS, summary)
    _write_options(problem, fine, options)
    _run_sensitivity(problem)
    logger.info("Wrote results to %s", OUT_DIR)


if __name__ == "__main__":
    main()
