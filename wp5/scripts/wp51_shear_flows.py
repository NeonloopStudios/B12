# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal, Luca Paraschiv, Rodrigo Rodrigues
# Created: 2026-11-26
"""WP5.1: torsional shear flows in the skins and spar webs of the wing box."""

from __future__ import annotations

import sys
from pathlib import Path

_WP5_DIR = Path(__file__).resolve().parents[1]
_WP4_DIR = _WP5_DIR.parent / "wp4"
REPO = Path(__file__).resolve().parents[2]
# Only wp4 goes on sys.path: both wp4 and wp5 have a `configs` package, so adding
# wp5 as well would make `import configs` ambiguous.
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

WP5_OUT_DIR = _WP5_DIR / "out"

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from configs.mat_props import MATERIAL  # noqa: E402
from configs.paths import OUT_DIR as WP4_OUT_DIR  # noqa: E402
from configs.wp42.wingbox import WINGBOX_GEOM  # noqa: E402
from wp42.chord import chord  # noqa: E402
from wp42.torsional_displacement import (  # noqa: E402
    JDistribution,
    WallShearFlows,
    compute_J_distribution,
    load_torque_csv,
    torsion_shear_flows,
)
from wp51 import transverse_shear


def load_shear(path: Path) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    data = np.loadtxt(path, comments="#", dtype=np.float64)
    return (data[:, 0], data[:, 2])


def build_j_distribution(y_stations: npt.NDArray[np.float64]) -> JDistribution:
    """J(y), GJ(y) and unit wall shear flows for the current WINGBOX_GEOM."""
    dat_to_c = WINGBOX_GEOM.airfoil_tmax_c / WINGBOX_GEOM.airfoil_tmax_dat
    return compute_J_distribution(
        y_stations=y_stations,
        chord_func=chord,
        x_spars_norm=[
            WINGBOX_GEOM.points[0][0],
            *WINGBOX_GEOM.vertical_stiffeners_chordwise_pos,
            WINGBOX_GEOM.points[2][0],
        ],
        t_spars=[
            t * 1e-3
            for t in [
                WINGBOX_GEOM.spar_thickness,
                *WINGBOX_GEOM.vertical_stiffeners_thickness,
                WINGBOX_GEOM.spar_thickness,
            ]
        ],
        t_top=WINGBOX_GEOM.skin_thickness * 1e-3,
        t_bot=WINGBOX_GEOM.skin_thickness * 1e-3,
        z_front_top_norm=WINGBOX_GEOM.points[0][1] * dat_to_c,
        z_front_bot_norm=WINGBOX_GEOM.points[1][1] * dat_to_c,
        z_rear_top_norm=WINGBOX_GEOM.points[3][1] * dat_to_c,
        z_rear_bot_norm=WINGBOX_GEOM.points[2][1] * dat_to_c,
        G=MATERIAL.shear_modulus_pa,
    )


def get_torsion_shear_flows(
    load_case: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], WallShearFlows, dict[str, str]]:
    """
    Import this from the combined-shear script.
    Returns (y, T_ult, flows, case_meta) where flows has keys "top", "bot", "web"
    [N/m, ultimate load], shaped (n_y, n_cells), (n_y, n_cells) and (n_y, n_cells + 1).
    Sign convention: skins + toward rear (+x), webs + downward (+z).
    """
    csv_path = WP4_OUT_DIR / "wp41" / load_case / "torque.csv"
    y_stations, _t_prime, T_stations, case_meta = load_torque_csv(csv_path)
    T_ult = T_stations * WINGBOX_GEOM.safety_factor

    j_dist = build_j_distribution(y_stations)
    flows = torsion_shear_flows(T_ult, j_dist)
    return y_stations, T_ult, flows, case_meta


def save_flows_csv(
    path: Path,
    y: npt.NDArray[np.float64],
    T: npt.NDArray[np.float64],
    flows: WallShearFlows,
) -> None:
    n_cells = flows["top"].shape[1]
    cols = (
        ["y_m", "T_Nm"]
        + [f"q_top_{i + 1}" for i in range(n_cells)]
        + [f"q_bot_{i + 1}" for i in range(n_cells)]
        + [f"q_web_{i + 1}" for i in range(n_cells + 1)]
    )
    data = np.column_stack([y, T, flows["top"], flows["bot"], flows["web"]])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, data, delimiter=",", header=",".join(cols), comments="")


def main_shear_flow(load_case: str) -> None:
    y, T_ult, flows, case_meta = get_torsion_shear_flows(load_case)

    path_pos: Path
    if load_case == "LC-1": path_pos = REPO / "wp4" / "out" / "wp41" / "bending" / "worst_positive.txt"
    else: path_pos = REPO / "wp4" / "out" / "wp41" / "bending" / "worst_negative.txt"
    transverse_web_flows: list[float] = transverse_shear.transverse_shear_flow(
        y = 0,
        shear_distribution = load_shear(path_pos),
        SF = WINGBOX_GEOM.safety_factor,
        points = WINGBOX_GEOM.points,
        spar_thickness = WINGBOX_GEOM.spar_thickness,
        vertical_stiffeners_chordwise_pos = WINGBOX_GEOM.vertical_stiffeners_chordwise_pos,
        vertical_stiffeners_thickness = WINGBOX_GEOM.vertical_stiffeners_thickness,
        tmax_dat = WINGBOX_GEOM.airfoil_tmax_dat,
        tmax_c = WINGBOX_GEOM.airfoil_tmax_c
    )

    csv_path = WP4_OUT_DIR / "wp41" / load_case / "torque.csv"
    y_stations, _ , _, _ = load_torque_csv(csv_path)
    row = 0
    for i in range(y_stations.size):
        transverse_web_flows = transverse_shear.transverse_shear_flow(
            y = float(y_stations[i]),
            shear_distribution = load_shear(path_pos),
            SF = WINGBOX_GEOM.safety_factor,
            points = WINGBOX_GEOM.points,
            spar_thickness = WINGBOX_GEOM.spar_thickness,
            vertical_stiffeners_chordwise_pos = WINGBOX_GEOM.vertical_stiffeners_chordwise_pos,
            vertical_stiffeners_thickness = WINGBOX_GEOM.vertical_stiffeners_thickness,
            tmax_dat = WINGBOX_GEOM.airfoil_tmax_dat,
            tmax_c = WINGBOX_GEOM.airfoil_tmax_c
        )

        for j in range(len(transverse_web_flows)):
            flows["web"][i][j] += transverse_web_flows[j]

    out_path = WP5_OUT_DIR / "wp51" / load_case / "torsion_shear_flows.csv"
    save_flows_csv(out_path, y, T_ult, flows)

    print(f"Case: {case_meta.get('case', 'N/A')} (n = {case_meta.get('n', 'N/A')})")
    for name in ("top", "bot", "web"):
        q = flows[name]
        i_y, i_w = np.unravel_index(np.argmax(np.abs(q)), q.shape)
        print(
            f"Max |q_{name}|: {abs(q[i_y, i_w]):.1f} N/m "
            f"(wall {i_w + 1}, y = {y[i_y]:.3f} m)"
        )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main_shear_flow("LC-1")
    main_shear_flow("LC-2")
