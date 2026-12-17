# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-15
"""WP5.1 and WP5.2: margins of safety per rib bay of the wingbox designs.

Each design has one table of shape (n_bays, 7). The columns are: bay start y
[m], bay end y [m], then the margin of safety of each failure mode in MODES.
Each margin is the lowest one in the bay, over all parts, stations and load
cases. One plot per design goes to wp5/out/wp51/margins/.

Usage, from the repository root:
    venv\\Scripts\\python.exe wp5/scripts/wp51_margin_of_safety.py
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Final

_WP5_DIR = Path(__file__).resolve().parents[1]
_WP4_DIR = _WP5_DIR.parent / "wp4"
sys.path[:0] = [
    str(_WP5_DIR / "src"),
    str(_WP5_DIR / "configs" / "wp51"),
    str(_WP4_DIR),
]

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import spar_buckling_config as cfg  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from wp51.config import WingboxOption, WP51Config, load_config  # noqa: E402
from wp51.margin_of_safety import (  # noqa: E402
    column_buckling_stress,
    margin_of_safety,
    web_buckling_stress,
    web_shear_stress,
)
from wp51.normal_stress import (  # noqa: E402
    BendingMomentTable,
    load_wp4_bending_table,
    section_normal_stress,
)
from wp51.section import section_properties_at  # noqa: E402
from wp51.sizing import (  # noqa: E402
    SizingConstants,
    SizingProblem,
    TorqueTable,
    WebThickness,
    build_problem,
    design_option,
    load_sizing_config,
    load_wp4_torque_table,
    torsion_web_flows,
)
from wp51.spar_buckling import critical_buckling_stress  # noqa: E402

logger = logging.getLogger("wp51_margin_of_safety")

MODES: Final[tuple[str, ...]] = (
    "Web shear buckling",
    "Skin buckling",
    "Stringer column buckling",
    "Compressive strength",
    "Tensile strength",
)
COLORS: Final[tuple[str, ...]] = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
)
LINE_STYLES: Final[tuple[str | tuple[int, tuple[int, ...]], ...]] = (
    "-",
    "--",
    "-.",
    ":",
    (0, (6, 1, 1, 1, 1, 1)),
)
MM_TO_M: Final[float] = 1.0e-3
# Stations are this far inside the bay. Thus a bay gets the stringers and the
# loads of its own side at a stringer drop-off and at the engine [m].
RIB_OFFSET_M: Final[float] = 1.0e-6


def main() -> None:
    """Make the margin table and the plot of each design."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    wb = load_config(cfg.WINGBOX_OPTIONS_JSON)
    sizing = load_sizing_config(cfg.SIZING_SWEEP_JSON)
    bending = [load_wp4_bending_table(path, name) for name, path, _ in cfg.LOAD_CASES]
    torque = [load_wp4_torque_table(path, name) for name, _, path in cfg.LOAD_CASES]
    problem = build_problem(wb, sizing, tuple(bending), tuple(torque))

    for name in cfg.MARGIN_OPTIONS:
        option, leg, ribs = load_design(problem, name)
        table = np.array(
            [
                [
                    start,
                    end,
                    *bay_margins(
                        wb, sizing.constants, option, leg, start, end, bending, torque
                    ),
                ]
                for start, end in zip(ribs[:-1], ribs[1:], strict=True)
            ]
        )
        _log_table(name, table)
        _plot_table(name, table)


def load_design(
    problem: SizingProblem, name: str
) -> tuple[WingboxOption, float, list[float]]:
    """Read one design from the sizing sweep results.

    Args:
        problem: Inputs of the sizing sweep.
        name: Option letter in design_options.csv.

    Returns:
        Wingbox option, stringer leg length [m] and rib positions [m].

    Raises:
        ValueError: If the file does not have the option.
    """
    with cfg.DESIGN_OPTIONS_CSV.open(encoding="utf-8", newline="") as handle:
        rows = {row["option"]: row for row in csv.DictReader(handle)}
    if name not in rows:
        raise ValueError(f"option {name!r} is not in {sorted(rows)}")
    row = rows[name]
    concept = next(c for c in problem.sizing.concepts if c.name == row["concept"])
    leg = float(row["stringer_leg_mm"]) * MM_TO_M
    option = design_option(
        problem,
        concept,
        float(row["t_skin_mm"]) * MM_TO_M,
        WebThickness(
            float(row["t_spar_mm"]) * MM_TO_M,
            float(row["t_internal_web_mm"]) * MM_TO_M,
        ),
        leg,
        tuple(int(n) for n in row["stringers_per_skin_by_zone"].split("/")),
    )
    return option, leg, [float(y) for y in row["rib_positions_m"].split()]


def bay_margins(
    wb: WP51Config,
    constants: SizingConstants,
    option: WingboxOption,
    leg: float,
    start: float,
    end: float,
    bending: list[BendingMomentTable],
    torque: list[TorqueTable],
) -> NDArray[np.float64]:
    """Lowest margin of safety of each failure mode in one bay.

    Args:
        wb: Planform, profile, material and safety factor.
        constants: Buckling coefficients and peak shear factor.
        option: Wingbox design.
        leg: Stringer leg length [m].
        start: Inboard rib position [m].
        end: Outboard rib position [m].
        bending: Limit bending moment and shear force, one table per load case.
        torque: Limit torque, one table per load case.

    Returns:
        Margins in the order of MODES, shape (5,).
    """
    e, nu = wb.material.youngs_modulus_pa, wb.material.poissons_ratio
    y = np.linspace(start + RIB_OFFSET_M, end - RIB_OFFSET_M, cfg.STATIONS_PER_BAY)
    sections = [
        section_properties_at(wb.planform, wb.profile, option, float(v)) for v in y
    ]
    geometry = [section.geometry for section in sections]

    # Failure stresses
    heights = np.array([g.spar_heights_m for g in geometry])
    thicknesses = geometry[0].spar_thicknesses_m
    tau_cr = web_buckling_stress(constants.k_shear, e, nu, heights, thicknesses)
    top_width = np.array([g.top_panel_widths_m.max() for g in geometry])
    bot_width = np.array([g.bot_panel_widths_m.max() for g in geometry])
    top_cr = critical_buckling_stress(
        constants.k_skin, e, nu, option.t_skin_top_m, top_width
    )
    bot_cr = critical_buckling_stress(
        constants.k_skin, e, nu, option.t_skin_bot_m, bot_width
    )
    unit_flows = np.array([torsion_web_flows(g) for g in geometry])
    column_cr = column_buckling_stress(
        constants.column_fixity,
        e,
        leg,
        leg / constants.stringer_leg_ratio,
        end - start,
    )

    margins = []
    for case, torque_case in zip(bending, torque, strict=True):
        # Applied stresses at ultimate load
        stress = [
            section_normal_stress(
                section,
                case.moment_at(float(v)),
                safety_factor=wb.safety_factor,
                case_name=case.case_name,
            )
            for section, v in zip(sections, y, strict=True)
        ]
        shear = wb.safety_factor * np.interp(y, case.y_m, case.shear_limit_n)
        torsion = wb.safety_factor * np.interp(
            y, torque_case.y_m, torque_case.torque_limit_nm
        )
        tau = web_shear_stress(
            shear,
            unit_flows * torsion[:, None],
            heights,
            thicknesses,
            constants.shear_peak_factor,
        )
        top = np.array([s.top_skin_max_comp_pa for s in stress])
        bot = np.array([s.bot_skin_max_comp_pa for s in stress])
        stringer = np.array([s.max_stringer_comp_pa for s in stress])
        compression = np.array([s.max_compression_pa for s in stress])
        tension = np.array([s.max_tension_pa for s in stress])
        margins.append(
            [
                margin_of_safety(tau_cr, tau).min(),
                min(
                    margin_of_safety(top_cr, top).min(),
                    margin_of_safety(bot_cr, bot).min(),
                ),
                margin_of_safety(column_cr, stringer).min(),
                margin_of_safety(wb.material.compressive_yield_pa, compression).min(),
                margin_of_safety(wb.material.tensile_yield_pa, tension).min(),
            ]
        )
    return np.asarray(np.min(margins, axis=0), dtype=np.float64)


def _log_table(name: str, table: NDArray[np.float64]) -> None:
    """Log the lowest margin of each failure mode of one design."""
    for i, mode in enumerate(MODES, start=2):
        worst = int(np.argmin(table[:, i]))
        logger.info(
            "design %s, %s: lowest margin %.3f in the bay %.2f-%.2f m, %d of %d fail",
            name,
            mode,
            table[worst, i],
            table[worst, 0],
            table[worst, 1],
            int(np.sum(table[:, i] < 1.0)),
            len(table),
        )


def _plot_table(name: str, table: NDArray[np.float64]) -> None:
    """Save the spanwise plot of the margins of one design."""
    edges = np.append(table[:, 0], table[-1, 1])
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    for i, mode in enumerate(MODES):
        ax.stairs(
            table[:, i + 2],
            edges,
            baseline=None,
            label=mode,
            color=COLORS[i],
            linestyle=LINE_STYLES[i],
            linewidth=2.0,
        )
    ax.axhline(1.0, color="black", linewidth=1.0)
    ax.text(edges[-1], 0.97, "failure below 1", ha="right", va="top", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(0.8, cfg.MARGIN_PLOT_MAX)
    ax.set_yticks([1, 2, 5, 10, 20], labels=["1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlim(0.0, edges[-1])
    ax.set_xlabel("Spanwise position y [m]")
    ax.set_ylabel(f"Margin of safety [-] (cut at {cfg.MARGIN_PLOT_MAX:g})")
    ax.set_title(f"Design {name}: lowest margin of safety per rib bay")
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    cfg.MARGIN_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    path = cfg.MARGIN_PLOT_DIR / f"margins_design_{name}.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    logger.info("saved %s", path)


if __name__ == "__main__":
    main()
