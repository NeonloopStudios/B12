# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal and Rodrigo Rodrigues
# Created: 2026-12-05
"""WP4.2: Generate torsional stiffness, twist, shear flow, and cross-section diagrams."""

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
    multicell_geometry,
)

# ---------------------------------------------------------------------------
# 1. Configuration & Data Loading
# ---------------------------------------------------------------------------
OUT_DIR = "out"  # change to "output" if needed
LOAD_CASE = "LC-1"
TWIST_LIMIT_DEG = 10.0

csv_path = _WP4_DIR / OUT_DIR / "wp41" / LOAD_CASE / "torque.csv"
fig_dir = _WP4_DIR / OUT_DIR / "wp42" / LOAD_CASE
fig_dir.mkdir(parents=True, exist_ok=True)

y_stations, t_prime_stations, T_stations, case_meta = load_torque_csv(csv_path)
T_stations_ult = T_stations * WINGBOX_GEOM.safety_factor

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

# ---------------------------------------------------------------------------
# 2. Compute Torsional Properties, Twist & Cell Shear Flows
# ---------------------------------------------------------------------------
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

J_stations = torsion_data["J"]          # [m^4]
GJ_stations = torsion_data["GJ"]        # [N*m^2]
J_func = torsion_data["J_func"]         # Callable J(y) [m^4]
q_unit = torsion_data["q_unit"]        # [1/m^2], shape (n_stations, n_cells)

theta_rad, theta_deg = compute_twist(
    y_stations=y_stations,
    T_stations=T_stations_ult,
    G=G,
    J_func=J_func,
)

# Physical cell shear flows q_i(y) = q_i,unit(y) * T_ult(y) [N/m]
q_cells_ult = q_unit * T_stations_ult[:, np.newaxis]
n_cells = q_cells_ult.shape[1]

# ---------------------------------------------------------------------------
# 3. Matplotlib Styling Defaults
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    }
)

case_label = f"{case_meta.get('case', LOAD_CASE)} (n = {case_meta.get('n', 'N/A')}, SF = {WINGBOX_GEOM.safety_factor})"

# ---------------------------------------------------------------------------
# Figure 1: Spanwise Torsional Constant J(y) and Rigidity GJ(y)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True, constrained_layout=True)

ax1.plot(y_stations, J_stations * 1e4, color="#1f77b4", linewidth=2.0, label=r"$J(y)$")
ax1.set_ylabel(r"Torsional Constant $J(y)$ [$10^{-4}\ \mathrm{m^4}$]")
ax1.set_title(f"Spanwise Torsional Constant and Rigidity ({n_cells}-Cell Wing Box)")
ax1.grid(True)
ax1.legend(loc="upper right")

ax2.plot(y_stations, GJ_stations * 1e-6, color="#2ca02c", linewidth=2.0, label=r"$GJ(y)$")
ax2.set_xlabel(r"Spanwise Coordinate $y$ [m]")
ax2.set_ylabel(r"Torsional Rigidity $GJ(y)$ [$\mathrm{MN\cdot m^2}$]")
ax2.grid(True)
ax2.legend(loc="upper right")

fig.savefig(fig_dir / "torsion_stiffness_distribution.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: Factored Internal Torque T_ult(y) & Spanwise Twist Profile theta(y)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 6.5), sharex=True, constrained_layout=True)

ax1.plot(
    y_stations,
    T_stations_ult * 1e-3,
    color="#d62728",
    linewidth=2.0,
    label=r"$T_{\mathrm{ult}}(y) = \mathrm{SF}\cdot T(y)$",
)
ax1.axhline(0.0, color="black", linewidth=0.8)
ax1.set_ylabel(r"Factored Torque $T_{\mathrm{ult}}(y)$ [$\mathrm{kN\cdot m}$]")
ax1.set_title(f"Spanwise Torque and Torsional Deflection — {case_label}")
ax1.grid(True)
ax1.legend(loc="best")

ax2.plot(y_stations, theta_deg, color="#1f77b4", linewidth=2.2, label=r"Twist Angle $\theta(y)$")
ax2.axhline(TWIST_LIMIT_DEG, color="#ff7f0e", linestyle="--", linewidth=1.4, label=r"Allowable Limit ($\pm 10^\circ$)")
ax2.axhline(-TWIST_LIMIT_DEG, color="#ff7f0e", linestyle="--", linewidth=1.4)
ax2.axhline(0.0, color="black", linewidth=0.8)

peak_idx = int(np.argmax(np.abs(theta_deg)))
ax2.plot(y_stations[peak_idx], theta_deg[peak_idx], "ko", markersize=5)
ax2.annotate(
    f"Max: {theta_deg[peak_idx]:.2f}° at y = {y_stations[peak_idx]:.2f} m",
    xy=(y_stations[peak_idx], theta_deg[peak_idx]),
    xytext=(-130, 12 if theta_deg[peak_idx] < 0 else -18),
    textcoords="offset points",
    arrowprops=dict(arrowstyle="->", lw=0.9),
    fontsize=9,
)

ax2.set_xlabel(r"Spanwise Coordinate $y$ [m]")
ax2.set_ylabel(r"Twist Angle $\theta(y)$ [deg]")
ax2.set_ylim(-TWIST_LIMIT_DEG * 1.15, TWIST_LIMIT_DEG * 1.15)
ax2.grid(True)
ax2.legend(loc="best")

fig.savefig(fig_dir / "torsion_torque_and_twist.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: Spanwise Cell Shear Flows q_i(y)
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 4.2), constrained_layout=True)

for i in range(n_cells):
    ax.plot(
        y_stations,
        q_cells_ult[:, i] * 1e-3,
        linewidth=2.0,
        label=f"Cell {i + 1} ($q_{i + 1}$)",
    )

if n_cells >= 2:
    for k in range(n_cells - 1):
        q_web = (q_cells_ult[:, k] - q_cells_ult[:, k + 1]) * 1e-3
        ax.plot(
            y_stations,
            q_web,
            linestyle="--",
            linewidth=1.5,
            label=f"Internal Spar {k + 1} Net ($q_{k + 1} - q_{k + 2}$)",
        )

ax.axhline(0.0, color="black", linewidth=0.8)
ax.set_xlabel(r"Spanwise Coordinate $y$ [m]")
ax.set_ylabel(r"Shear Flow $q(y)$ [$\mathrm{kN/m}$]")
ax.set_title(f"Spanwise Torsional Shear Flow Distribution — {case_label}")
ax.grid(True)
ax.legend(loc="best")

fig.savefig(fig_dir / "torsion_shear_flows.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4: Root Wing Box Cross-Section Geometry (y = 0)
# ---------------------------------------------------------------------------
c_root = float(chord(0.0))
x_spars_arr = np.asarray(x_spars_norm, dtype=float)
xi = (x_spars_arr - x_spars_arr[0]) / (x_spars_arr[-1] - x_spars_arr[0])

z_top_root = (z_front_top_norm + xi * (z_rear_top_norm - z_front_top_norm)) * c_root
z_bot_root = (z_front_bot_norm + xi * (z_rear_bot_norm - z_front_bot_norm)) * c_root
x_root = x_spars_arr * c_root

_, _, cell_areas_norm = multicell_geometry(
    x_spars_norm=x_spars_norm,
    z_front_top_norm=z_front_top_norm,
    z_front_bot_norm=z_front_bot_norm,
    z_rear_top_norm=z_rear_top_norm,
    z_rear_bot_norm=z_rear_bot_norm,
    t_spars=t_spars_m,
    t_top=t_top_m,
    t_bot=t_bot_m,
)

fig, ax = plt.subplots(figsize=(8.0, 4.0), constrained_layout=True)

# Plot upper and lower skins
ax.plot(x_root, z_top_root, color="#1f77b4", linewidth=2.5, label=f"Skins ($t = {WINGBOX_GEOM.skin_thickness:.1f}$ mm)")
ax.plot(x_root, z_bot_root, color="#1f77b4", linewidth=2.5)

# Plot vertical spars
for k, (xk, zt, zb, tk) in enumerate(zip(x_root, z_top_root, z_bot_root, t_spars_m)):
    is_outer = k == 0 or k == len(x_root) - 1
    ax.plot(
        [xk, xk],
        [zt, zb],
        color="#d62728" if is_outer else "#2ca02c",
        linewidth=2.5 if is_outer else 1.8,
        linestyle="-" if is_outer else "--",
        label=f"Outer Spars ($t = {tk * 1e3:.1f}$ mm)" if k == 0 else (f"Internal Webs ($t = {tk * 1e3:.1f}$ mm)" if k == 1 and not is_outer else None),
    )

# Annotate enclosed cell areas
for i in range(n_cells):
    x_mid = 0.5 * (x_root[i] + x_root[i + 1])
    z_mid = 0.25 * (z_top_root[i] + z_bot_root[i] + z_top_root[i + 1] + z_bot_root[i + 1])
    A_cell = cell_areas_norm[i] * (c_root ** 2)
    ax.text(
        x_mid,
        z_mid,
        f"Cell {i + 1}\n$A_{i + 1} = {A_cell:.3f}\\ \\mathrm{{m^2}}$",
        ha="center",
        va="center",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.85, edgecolor="gray"),
    )

ax.invert_yaxis()  # +z downwards: upper skin (z < 0) at top, lower skin (z > 0) at bottom
ax.set_aspect("equal", adjustable="datalim")
ax.set_xlabel(r"Chordwise Coordinate $x$ [m]")
ax.set_ylabel(r"Vertical Coordinate $z$ [m] ($+z$ downward)")
ax.set_title(f"Idealised Root Wing Box Cross-Section ($y = 0$, $c_r = {c_root:.2f}$ m)")
ax.grid(True)
ax.legend(loc="best")

fig.savefig(fig_dir / "wingbox_cross_section_root.png", dpi=300)
plt.close(fig)

print(f"Saved 4 WP4.2 torsion diagrams to: {fig_dir}")