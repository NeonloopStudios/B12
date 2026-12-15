# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal and Rodrigo Rodrigues
# Created: 2026-12-05
"""WP4.2: Generate torsional stiffness and twist diagrams matching bending layout."""

from pathlib import Path
import sys

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

import matplotlib.pyplot as plt
import numpy as np
from configs.mat_props import MATERIAL
from configs.wp42.wingbox import WINGBOX_GEOM
from src.wp42.chord import chord
from src.wp42.torsional_displacement import (
    compute_J_distribution,
    compute_twist,
    load_torque_csv,
)

# ---------------------------------------------------------------------------
# 1. Configuration & Geometry Setup
# ---------------------------------------------------------------------------
OUT_DIR = "out"  # change to "output" if needed
LOAD_CASES = ["LC-1", "LC-2"]
CURVE_COLOR = "#ff7f0e"  # Matplotlib tab:orange

fig_dir = _WP4_DIR / OUT_DIR / "wp42"
fig_dir.mkdir(parents=True, exist_ok=True)

G = MATERIAL.shear_modulus_pa
dat_to_c = WINGBOX_GEOM.airfoil_tmax_c / WINGBOX_GEOM.airfoil_tmax_dat

x_spars_norm = [
    WINGBOX_GEOM.points[0][0],
    *WINGBOX_GEOM.vertical_stiffeners_chordwise_pos,
    WINGBOX_GEOM.points[2][0],
]
t_spars_m = [
    t * 1e-3
    for t in [
        WINGBOX_GEOM.spar_thickness,
        *WINGBOX_GEOM.vertical_stiffeners_thickness,
        WINGBOX_GEOM.spar_thickness,
    ]
]
t_top_m = WINGBOX_GEOM.skin_thickness * 1e-3
t_bot_m = WINGBOX_GEOM.skin_thickness * 1e-3

z_front_top_norm = WINGBOX_GEOM.points[0][1] * dat_to_c
z_front_bot_norm = WINGBOX_GEOM.points[1][1] * dat_to_c
z_rear_top_norm = WINGBOX_GEOM.points[3][1] * dat_to_c
z_rear_bot_norm = WINGBOX_GEOM.points[2][1] * dat_to_c

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.4,
        "grid.linestyle": ":",
        "grid.color": "#cccccc",
    }
)

# ---------------------------------------------------------------------------
# 2. Generate Stacked 2-Panel Figure per Load Case
# ---------------------------------------------------------------------------
for lc in LOAD_CASES:
    csv_path = _WP4_DIR / OUT_DIR / "wp41" / lc / "torque.csv"
    y_stations, _, T_stations, case_meta = load_torque_csv(csv_path)
    T_stations_ult = T_stations * WINGBOX_GEOM.safety_factor

    torsion_data = compute_J_distribution(
        y_stations=y_stations,
        chord_func=chord,
        x_spars_norm=x_spars_norm,
        t_spars=t_spars_m,
        t_top=t_top_m,
        t_bot=t_bot_m,
        z_front_top_norm=z_front_top_norm,
        z_front_bot_norm=z_front_bot_norm,
        z_rear_top_norm=z_rear_top_norm,
        z_rear_bot_norm=z_rear_bot_norm,
        G=G,
    )

    J_stations = torsion_data["J"]
    theta_rad, theta_deg = compute_twist(
        y_stations=y_stations,
        T_stations=T_stations_ult,
        G=G,
        J_func=torsion_data["J_func"],
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.8), constrained_layout=True)

    # Top panel: Torsional Stiffness J [m^4]
    ax1.plot(y_stations, J_stations, color=CURVE_COLOR, linewidth=1.6)
    ax1.set_title("Torsional Stiffness", loc="left", pad=6)
    ax1.set_ylabel("J [m^4]")
    ax1.set_xlim(0.0, float(y_stations[-1]))
    ax1.set_ylim(bottom=0.0)
    ax1.grid(True)

    # Bottom panel: Torsional Displacement theta [deg]
    ax2.plot(y_stations, theta_deg, color=CURVE_COLOR, linewidth=1.6)
    ax2.set_title("Torsional Displacement", loc="left", pad=6)
    ax2.set_xlabel("half-span position [m]")
    ax2.set_ylabel(r"$\theta$ [deg]")
    ax2.set_xlim(0.0, float(y_stations[-1]))
    ax2.grid(True)

    out_file = fig_dir / f"torsion_{lc}.png"
    fig.savefig(out_file, dpi=300)
    plt.close(fig)
    print(f"Saved {out_file} (Tip twist = {theta_deg[-1]:.3f} deg)")