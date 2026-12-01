# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal and Rodrigo Rodrigues
# Created: 2026-11-26
"""WP4.2: torsional stiffness calculations from a given wing geometry."""

from pathlib import Path
import sys

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]
import configs.aircraft as AIRCRAFT
import numpy as np
from configs.mat_props import MATERIAL
from configs.wp42.wingbox import WINGBOX_GEOM
from src.wp42.chord import chord
from src.wp42.torsional_displacement import (
    compute_J_distribution,
    compute_twist,
    load_torque_csv,
)

# 1. Load spanwise stations and torque distribution from WP4.1 CSV first
#    (must run before compute_J_distribution so y_stations is defined)
OUT_DIR = "out"  # change to "output" if needed
LOAD_CASE = "LC-1"
csv_path = _WP4_DIR / OUT_DIR / "wp41" / LOAD_CASE / "torque.csv"
y_stations, t_prime_stations, T_stations, case_meta = load_torque_csv(csv_path)

# 2. Material shear modulus [Pa] and elastic-axis sweep angle [rad]
G = MATERIAL.shear_modulus_pa/WINGBOX_GEOM.safety_factor
sweep_ea_rad = getattr(WINGBOX_GEOM, "sweep_ea_rad", 0.0)  # <-- set np.radians(...) if not in WINGBOX_GEOM
dat_to_c = WINGBOX_GEOM.airfoil_tmax_c/WINGBOX_GEOM.airfoil_tmax_dat
# 3. Compute torsional constant J[y] and stiffness GJ[y] across all stations
torsion_data = compute_J_distribution(
    y_stations=y_stations,
    chord_func=chord,
    x_spars_norm=[WINGBOX_GEOM.points[0][0], *WINGBOX_GEOM.vertical_stiffeners_chordwise_pos, WINGBOX_GEOM.points[2][0]],
    t_spars=[t * 1e-3 for t in [WINGBOX_GEOM.spar_thickness, *WINGBOX_GEOM.vertical_stiffeners_thickness, WINGBOX_GEOM.spar_thickness]],
    t_top=WINGBOX_GEOM.skin_thickness * 1e-3,
    t_bot=WINGBOX_GEOM.skin_thickness * 1e-3,
    z_front_top_norm=WINGBOX_GEOM.points[0][1] * dat_to_c,
    z_front_bot_norm=WINGBOX_GEOM.points[1][1] * dat_to_c,
    z_rear_top_norm=WINGBOX_GEOM.points[3][1] * dat_to_c,
    z_rear_bot_norm=WINGBOX_GEOM.points[2][1] * dat_to_c,
    G=G,
    sweep_ea_rad=AIRCRAFT.WING.sweep_c4_deg * np.pi / 180,
)
J_stations = torsion_data["J"]       # [m^4]
GJ_stations = torsion_data["GJ"]     # [N*m^2]
J_func = torsion_data["J_func"]      # Exact callable J(y) [m^4] for scipy.integrate.quad

# 4. Integrate dtheta/dy = T(y) / (G * J(y) * cos(Lambda_ea)) from y = 0 to tip,
#    splitting across the point-torque step jump at y = 4.40 m
theta_tot, theta_deg = compute_twist(
    y_stations=y_stations,
    T_stations=T_stations,
    G=G,
    J_func=J_func,
    sweep_ea_rad=AIRCRAFT.WING.sweep_c4_deg*np.pi/180,
)

# 5. Summary check against WP4.2 rotational stiffness limit (+/- 10 deg)
max_twist_deg = float(np.max(np.abs(theta_deg)))
print(f"Case: {case_meta.get('case', 'N/A')} (n = {case_meta.get('n', 'N/A')})")
print(f"Tip twist:       {theta_deg[-1]:.3f} deg")
print(f"Max |twist|:     {max_twist_deg:.3f} deg (Limit: <= 10.0 deg)")