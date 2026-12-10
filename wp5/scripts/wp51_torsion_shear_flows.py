# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal and Rodrigo Rodrigues
# Created: 2026-11-26
"""WP5.1: torsional shear flows in the skins and spar webs of the wing box."""

from __future__ import annotations

import sys
from pathlib import Path

_WP5_DIR = Path(__file__).resolve().parents[1]
_WP4_DIR = _WP5_DIR.parent / "wp4"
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


def main(load_case: str) -> None:
    y, T_ult, flows, case_meta = get_torsion_shear_flows(load_case)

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
    main("LC-1")
    main("LC-2")
