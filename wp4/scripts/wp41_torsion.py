# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-11-19
"""WP4.1: torque diagram about the wing box centroid axis.

Reads lift.csv, weight.csv and point_loads.csv of each case from
wp4/out/wp41/<case>/ (written by the lift and the weight script). Writes
torque.csv beside them and one PNG with t'(y) and tau(y) of all cases.

    python wp4/scripts/wp41_torsion.py --case LC-1 LC-2
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

from configs.aircraft import ENGINE, WING  # noqa: E402
from configs.wp41 import settings  # noqa: E402
from configs.wp41.load_cases import LoadCase, MassCase, get_case  # noqa: E402
from configs.wp41.torsion import TORSION_INPUTS  # noqa: E402
from wp41 import aero_loads  # noqa: E402
from wp41.contracts import LiftTable, PointLoads, TorqueTable, WeightTable  # noqa: E402
from wp41.torsion import torque_diagram  # noqa: E402

logger = logging.getLogger("wp41_torsion")

N_TO_KN: Final[float] = 1.0e-3
GRID_INK: Final[str] = "#e6e6e6"
ZERO_INK: Final[str] = "#999999"
MARKER_INK: Final[str] = "#777777"
LABEL_INK: Final[str] = "#444444"
MASS_LABELS: Final[dict[MassCase, str]] = {
    "oew": "OEW",
    "mtow": "MTOW",
    "no_fuel": "MZFM",
}


def compute_case(case_name: str) -> TorqueTable:
    """Read the three input files of one case, write torque.csv, return the table."""
    case = get_case(case_name)
    folder = settings.case_dir(case_name)
    lift = LiftTable.from_csv(folder / settings.LIFT_CSV)
    weight = WeightTable.from_csv(folder / settings.WEIGHT_CSV)
    points = PointLoads.from_csv(folder / settings.POINT_LOADS_CSV)
    table = torque_diagram(
        lift,
        weight,
        points,
        f_sc=TORSION_INPUTS.require_f_sc(),
        sweep_c4_deg=WING.sweep_c4_deg,
        thrust_n=case.thrust_n,
        h_thrust_m=TORSION_INPUTS.h_thrust_m,
        half_span_m=aero_loads.planform(WING).half_span_m,
    )
    path = folder / settings.TORQUE_CSV
    table.to_csv(path)
    logger.info("Wrote %s (root torque %.1f N m)", path, table.torque_nm[0])
    return table


def _style_axes(ax: Axes) -> None:
    """Apply clean grid, zero line, and open top/right spines."""
    ax.grid(True, color=GRID_INK, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0.0, color=ZERO_INK, linewidth=0.9)


def _top_label(case: LoadCase) -> str:
    """Format one legend label for t'(y) with mass case, n, speed, and altitude."""
    mass = MASS_LABELS[case.mass_case]
    alt = "0 m" if case.altitude_m == 0.0 else f"{case.altitude_m:.0f} m"
    return f"{case.name}: {mass}, n = {case.n:+g}, V_EAS = {case.v_eas:.1f} m/s, {alt}"


def _bottom_label(case: LoadCase, table: TorqueTable) -> str:
    """Format one legend label for tau(y) with root torque."""
    mass = MASS_LABELS[case.mass_case]
    tau_root_knm = table.torque_nm[0] * N_TO_KN
    return f"{case.name} ({mass}, n = {case.n:+g}): τ₀ = {tau_root_knm:+.1f} kN m"


def plot_cases(
    cases: list[LoadCase],
    tables: list[TorqueTable],
    path: Path,
    engine_y_m: float,
    fuselage_y_m: float,
) -> None:
    """Plot t'(y) and tau(y) of all cases in kN m units and save the PNG.

    Args:
        cases: Load case definitions matching tables.
        tables: One torque table per case.
        path: Output PNG file.
        engine_y_m: Span station of the engine [m].
        fuselage_y_m: Span station of the fuselage side [m].
    """
    fig, (ax_t, ax_tau) = plt.subplots(2, 1, sharex=True, figsize=(8.4, 7.0))
    for case, table in zip(cases, tables, strict=True):
        ax_t.plot(
            table.y_m,
            table.t_prime_nmpm * N_TO_KN,
            linewidth=2.0,
            label=_top_label(case),
        )
        ax_tau.plot(
            table.y_m,
            table.torque_nm * N_TO_KN,
            linewidth=2.0,
            label=_bottom_label(case, table),
        )

    for ax in (ax_t, ax_tau):
        _style_axes(ax)
        ax.axvline(fuselage_y_m, color=MARKER_INK, linestyle=":", linewidth=1.0)
        ax.axvline(engine_y_m, color=MARKER_INK, linestyle="--", linewidth=1.1)

    ax_t.annotate(
        f"fuselage ({fuselage_y_m:.3f} m)",
        xy=(fuselage_y_m, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=LABEL_INK,
    )
    ax_t.annotate(
        f"engine ({engine_y_m:.1f} m)",
        xy=(engine_y_m, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=LABEL_INK,
    )

    ax_t.set_ylabel("torque per unit span t'(y) [kN m/m]")
    ax_tau.set_ylabel("internal torque τ(y) [kN m]")
    ax_tau.set_xlabel("span station y [m]")
    ax_t.set_title(
        "Wing torque about the box centroid axis (nose-up positive)",
        fontsize=11,
        loc="left",
        pad=10,
    )
    half_span = max(float(table.y_m[-1]) for table in tables)
    ax_tau.set_xlim(0.0, half_span * 1.02)
    ax_t.margins(y=0.14)
    ax_tau.margins(y=0.10)
    ax_t.legend(frameon=True, facecolor="white", edgecolor=GRID_INK, loc="lower right")
    ax_tau.legend(
        frameon=True, facecolor="white", edgecolor=GRID_INK, loc="lower right"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Wrote %s", path)


def main(argv: list[str] | None = None) -> None:
    """Compute the torque diagram of each case and plot them together."""
    parser = argparse.ArgumentParser(description="WP4.1 torque diagram")
    parser.add_argument(
        "--case", nargs="+", required=True,
        help="load case names, for example one with n > 0 and one with n < 0",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    cases = [get_case(name) for name in args.case]
    tables = [compute_case(name) for name in args.case]
    plot_path = settings.OUT_DIR / f"torque_{'_'.join(args.case)}.png"
    plot_cases(
        cases,
        tables,
        plot_path,
        engine_y_m=ENGINE.y_m,
        fuselage_y_m=WING.fuselage_diameter_m / 2.0,
    )


if __name__ == "__main__":
    main()
