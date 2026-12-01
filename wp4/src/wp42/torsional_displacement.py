# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Rodrigo and Yajvin
# Created: 2026-11-19
"""WP4.2: Torsional displacement calculations."""

from scipy import interpolate, integrate
import numpy as np
from src.wp42 import chord
from typing import Callable, Sequence, Union
from pathlib import Path


def perimeter_per_chord(y_pos, x1, y1, y2, x2, y3, y4):
    # Normalised value for the lengths of the perimeter
    chordwise_length_top = np.sqrt((x2 - x1) ** 2 + (y3 - y1) ** 2)
    chordwise_length_right = np.sqrt((y4 - y3) ** 2)
    chordwise_length_bottom = np.sqrt((x2 - x1) ** 2 + (y4 - y2) ** 2)
    chordwise_length_left = np.sqrt((y2 - y1) ** 2)

    # Total value based on chord length
    length_bottom = chordwise_length_bottom * chord.chord(y=y_pos)
    length_left = chordwise_length_left * chord.chord(y=y_pos)
    length_right = chordwise_length_right * chord.chord(y=y_pos)
    length_top = chordwise_length_top * chord.chord(y=y_pos)

    return length_bottom, length_left, length_right, length_top


def multicell_geometry(
    x_spars_norm: Sequence[float],
    z_front_top_norm: float,
    z_front_bot_norm: float,
    z_rear_top_norm: float,
    z_rear_bot_norm: float,
    t_spars: Sequence[float],
    t_top: Union[float, Sequence[float]],
    t_bot: Union[float, Sequence[float]],
    sweep_ea_rad: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Solves the Appendix D.1.3 torsion system at unit chord (c = 1.0 m) and unit
    torque (T = 1.0 N*m) for an irregular asymmetric trapezoidal wing box with
    vertical parallel spars and N >= 1 cells.
    """
    x_spars = np.asarray(x_spars_norm, dtype=float)
    t_spars_arr = np.asarray(t_spars, dtype=float)

    if x_spars.ndim != 1 or len(x_spars) < 2:
        raise ValueError("x_spars_norm must be a 1D sequence with at least 2 spars.")
    if np.any(np.diff(x_spars) <= 0.0):
        raise ValueError("x_spars_norm must be strictly increasing from front to rear.")

    cos_sweep = float(np.cos(sweep_ea_rad))
    if cos_sweep <= 0.0:
        raise ValueError("sweep_ea_rad must be in (-pi/2, pi/2).")

    n_cells = len(x_spars) - 1

    if t_spars_arr.shape != (n_cells + 1,):
        raise ValueError(f"Expected {n_cells + 1} spar thicknesses for {n_cells} cells.")

    t_top_arr = np.full(n_cells, t_top, dtype=float) if np.isscalar(t_top) else np.asarray(t_top, dtype=float)
    t_bot_arr = np.full(n_cells, t_bot, dtype=float) if np.isscalar(t_bot) else np.asarray(t_bot, dtype=float)

    if t_top_arr.shape != (n_cells,) or t_bot_arr.shape != (n_cells,):
        raise ValueError(f"Skin thicknesses must be scalars or 1D sequences of length {n_cells}.")

    # Interpolate upper and lower skin z/c coordinates at each spar
    xi = (x_spars - x_spars[0]) / (x_spars[-1] - x_spars[0])
    z_top_norm = z_front_top_norm + xi * (z_rear_top_norm - z_front_top_norm)
    z_bot_norm = z_front_bot_norm + xi * (z_rear_bot_norm - z_front_bot_norm)

    # Normalized vertical spar heights h_k / c (+z downwards -> z_bot > z_top)
    h_spars_norm = z_bot_norm - z_top_norm
    if np.any(h_spars_norm <= 0.0):
        raise ValueError("Computed non-positive spar height; verify +z downwards sign convention.")

    # Normalized cell widths perpendicular to the swept elastic axis (Appendix A.2)
    w_cells_norm = np.diff(x_spars) * cos_sweep
    s_top_norm = np.hypot(w_cells_norm, np.diff(z_top_norm))
    s_bot_norm = np.hypot(w_cells_norm, np.diff(z_bot_norm))
    cell_areas_norm = 0.5 * (h_spars_norm[:-1] + h_spars_norm[1:]) * w_cells_norm

    # Assemble (N + 1) x (N + 1) linear system M * x = rhs (Appendix D.1.3)
    M = np.zeros((n_cells + 1, n_cells + 1), dtype=float)
    rhs = np.zeros(n_cells + 1, dtype=float)

    for i in range(n_cells):
        coeff = 1.0 / (2.0 * cell_areas_norm[i])
        web_left = h_spars_norm[i] / t_spars_arr[i]
        web_right = h_spars_norm[i + 1] / t_spars_arr[i + 1]
        skin_top = s_top_norm[i] / t_top_arr[i]
        skin_bot = s_bot_norm[i] / t_bot_arr[i]

        M[i, i] = coeff * (web_left + web_right + skin_top + skin_bot)
        if i > 0:
            M[i, i - 1] = -coeff * web_left
        if i < n_cells - 1:
            M[i, i + 1] = -coeff * web_right

        M[i, -1] = -1.0
        M[-1, i] = 2.0 * cell_areas_norm[i]

    T_unit = 1.0
    rhs[-1] = T_unit

    solution = np.linalg.solve(M, rhs)
    q_unit_norm = solution[:-1]
    G_dtheta_dy_norm = solution[-1]
    J_norm = float(T_unit / G_dtheta_dy_norm)

    return J_norm, q_unit_norm, cell_areas_norm


def compute_J_distribution(
    y_stations: Sequence[float],
    chord_func: Callable[[float], float],
    x_spars_norm: Sequence[float],
    t_spars: Sequence[float],
    t_top: Union[float, Sequence[float]],
    t_bot: Union[float, Sequence[float]],
    z_front_top_norm: float,
    z_front_bot_norm: float,
    z_rear_top_norm: float,
    z_rear_bot_norm: float,
    G: float,
    sweep_ea_rad: float = 0.0,
) -> dict:
    """
    Computes the torsional constant J[y] across all spanwise stations y_stations
    and returns exact callables J(y) and GJ(y) for scipy.integrate.quad.
    """
    y_arr = np.asarray(y_stations, dtype=float)

    J_norm, q_unit_norm, _ = multicell_geometry(
        x_spars_norm=x_spars_norm,
        z_front_top_norm=z_front_top_norm,
        z_front_bot_norm=z_front_bot_norm,
        z_rear_top_norm=z_rear_top_norm,
        z_rear_bot_norm=z_rear_bot_norm,
        t_spars=t_spars,
        t_top=t_top,
        t_bot=t_bot,
        sweep_ea_rad=sweep_ea_rad,
    )

    c_arr = np.array([float(chord_func(float(y))) for y in y_arr], dtype=float)
    J_arr = J_norm * (c_arr ** 3)
    q_unit_arr = q_unit_norm[np.newaxis, :] / (c_arr[:, np.newaxis] ** 2)

    J_func = lambda y: J_norm * (float(chord_func(float(y))) ** 3)
    GJ_func = lambda y: float(G) * J_norm * (float(chord_func(float(y))) ** 3)

    return {
        "y": y_arr,
        "J": J_arr,
        "GJ": float(G) * J_arr,
        "J_func": J_func,
        "GJ_func": GJ_func,
        "q_unit": q_unit_arr,
    }


def dtheta_dy(y: float, T_func, G: float, J_func, sweep_ea_rad: float = 0.0) -> float:
    T_y = float(T_func(y))
    J_y = float(J_func(y))
    return T_y / (G * J_y * float(np.cos(sweep_ea_rad)))


def load_torque_csv(csv_path: Union[str, Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Reads WP4.1 torque CSV (wp41.torque.v1), preserving step jumps at duplicate y_m rows."""
    metadata = {}
    rows = []

    with Path(csv_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("y_m"):
                continue
            if line.startswith("#"):
                if ":" in line:
                    k, v = line.lstrip("#").split(":", 1)
                    metadata[k.strip()] = v.strip()
                continue
            rows.append([float(val) for val in line.split(",")])

    data = np.asarray(rows, dtype=float)
    return data[:, 0], data[:, 1], data[:, 2], metadata


def compute_twist(
    y_stations: Sequence[float],
    T_stations: Sequence[float],
    G: float,
    J_func: Callable[[float], float],
    sweep_ea_rad: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integrates dtheta_dy from y = 0 (theta(0) = 0) across all stations using
    scipy.integrate.quad, splitting across point-torque jumps (duplicate y values).
    Returns (theta_rad, theta_deg).
    """
    y_arr = np.asarray(y_stations, dtype=float)
    T_arr = np.asarray(T_stations, dtype=float)
    n_pts = len(y_arr)
    theta_rad = np.zeros(n_pts, dtype=float)

    jump_indices = np.where(np.diff(y_arr) <= 1e-12)[0] + 1
    bounds = np.concatenate(([0], jump_indices, [n_pts]))

    for seg in range(len(bounds) - 1):
        start, end = int(bounds[seg]), int(bounds[seg + 1])

        if start > 0:
            theta_rad[start] = theta_rad[start - 1]

        y_seg = y_arr[start:end]
        T_seg = T_arr[start:end]

        keep = np.concatenate(([True], np.diff(y_seg) > 1e-6))
        y_clean, T_clean = y_seg[keep], T_seg[keep]

        kind = "cubic" if len(y_clean) >= 4 else "linear"
        T_func = interpolate.interp1d(y_clean, T_clean, kind=kind, fill_value="extrapolate")

        if start == 0 and y_seg[0] > 0.0:
            theta_rad[0], _ = integrate.quad(
                dtheta_dy, 0.0, float(y_seg[0]), args=(T_func, G, J_func, sweep_ea_rad), limit=100
            )

        for k in range(start + 1, end):
            if y_arr[k] - y_arr[k - 1] <= 1e-12:
                theta_rad[k] = theta_rad[k - 1]
            else:
                d_theta, _ = integrate.quad(
                    dtheta_dy,
                    float(y_arr[k - 1]),
                    float(y_arr[k]),
                    args=(T_func, G, J_func, sweep_ea_rad),
                    limit=100,
                )
                theta_rad[k] = theta_rad[k - 1] + d_theta

    return theta_rad, np.degrees(theta_rad)