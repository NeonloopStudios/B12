# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Rodrigo and Yajvin
# Created: 2026-11-19
"""WP4.2: Torsional displacement calculations."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from scipy import integrate, interpolate


class WallShearFlows(TypedDict):
    """Shear flows [N/m] in each wall. Leading axes follow the input (e.g. stations)."""

    top: npt.NDArray[np.float64]  # (..., n_cells), + toward rear (+x)
    bot: npt.NDArray[np.float64]  # (..., n_cells), + toward rear (+x)
    web: npt.NDArray[np.float64]  # (..., n_cells + 1), + downward (+z), front spar first


class JDistribution(TypedDict):
    """Torsional stiffness distribution and exact callables along the half-span."""

    y: npt.NDArray[np.float64]
    J: npt.NDArray[np.float64]
    GJ: npt.NDArray[np.float64]
    J_func: Callable[[float], float]
    GJ_func: Callable[[float], float]
    q_unit: npt.NDArray[np.float64]  # (n_y, n_cells) cell circulation per 1 N*m
    q_top_unit: npt.NDArray[np.float64]  # (n_y, n_cells) per 1 N*m
    q_bot_unit: npt.NDArray[np.float64]  # (n_y, n_cells) per 1 N*m
    q_web_unit: npt.NDArray[np.float64]  # (n_y, n_cells + 1) per 1 N*m


def cell_to_wall_flows(q_cells: npt.ArrayLike) -> WallShearFlows:
    """
    Converts cell circulation flows (last axis = cells) into wall flows.
    Cell circulation: top skin front->rear, rear spar down, bottom skin rear->front,
    front spar up. Output uses fixed axes (skins +x, webs +z downward), so a spar
    shared by cells k-1 and k carries q_{k-1} - q_k.
    """
    q = np.asarray(q_cells, dtype=np.float64)
    pad = np.zeros(q.shape[:-1] + (1,), dtype=np.float64)
    q_ext = np.concatenate([pad, q, pad], axis=-1)
    return {
        "top": q.copy(),
        "bot": -q,
        "web": q_ext[..., :-1] - q_ext[..., 1:],
    }


def multicell_geometry(
    x_spars_norm: Sequence[float],
    z_front_top_norm: float,
    z_front_bot_norm: float,
    z_rear_top_norm: float,
    z_rear_bot_norm: float,
    t_spars: Sequence[float],
    t_top: float | Sequence[float],
    t_bot: float | Sequence[float],
) -> tuple[float, npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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

    # Normalized cell widths for equivalent unswept wing
    w_cells_norm = np.diff(x_spars)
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
    y_stations: Sequence[float] | npt.NDArray[np.float64],
    chord_func: Callable[[float], float],
    x_spars_norm: Sequence[float],
    t_spars: Sequence[float],
    t_top: float | Sequence[float],
    t_bot: float | Sequence[float],
    z_front_top_norm: float,
    z_front_bot_norm: float,
    z_rear_top_norm: float,
    z_rear_bot_norm: float,
    G: float,
) -> JDistribution:
    """
    Computes the torsional constant J[y] across all spanwise stations y_stations
    and returns exact callables J(y) and GJ(y) for scipy.integrate.quad.
    Also returns the unit-torque shear flows in each wall (per 1 N*m).
    """
    y_arr = np.asarray(y_stations, dtype=np.float64)

    J_norm, q_unit_norm, _ = multicell_geometry(
        x_spars_norm=x_spars_norm,
        z_front_top_norm=z_front_top_norm,
        z_front_bot_norm=z_front_bot_norm,
        z_rear_top_norm=z_rear_top_norm,
        z_rear_bot_norm=z_rear_bot_norm,
        t_spars=t_spars,
        t_top=t_top,
        t_bot=t_bot,
    )

    c_arr = np.array([float(chord_func(float(y))) for y in y_arr], dtype=np.float64)
    J_arr = J_norm * (c_arr ** 3)
    q_unit_arr = q_unit_norm[np.newaxis, :] / (c_arr[:, np.newaxis] ** 2)

    def J_func(y: float) -> float:
        return J_norm * (float(chord_func(float(y))) ** 3)

    def GJ_func(y: float) -> float:
        return float(G) * J_norm * (float(chord_func(float(y))) ** 3)

    walls_unit = cell_to_wall_flows(q_unit_arr)

    return {
        "y": y_arr,
        "J": J_arr,
        "GJ": float(G) * J_arr,
        "J_func": J_func,
        "GJ_func": GJ_func,
        "q_unit": q_unit_arr,
        "q_top_unit": walls_unit["top"],
        "q_bot_unit": walls_unit["bot"],
        "q_web_unit": walls_unit["web"],
    }


def dtheta_dy(
    y: float,
    T_func: Callable[[float], float],
    G: float,
    J_func: Callable[[float], float],
) -> float:
    T_y = float(T_func(y))
    J_y = float(J_func(y))
    return T_y / (G * J_y)


def load_torque_csv(
    csv_path: str | Path,
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    dict[str, str],
]:
    """Reads WP4.1 torque CSV (wp41.torque.v1), preserving step jumps at duplicate y_m rows."""
    metadata: dict[str, str] = {}
    rows: list[list[float]] = []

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

    data = np.asarray(rows, dtype=np.float64)
    return data[:, 0], data[:, 1], data[:, 2], metadata


def compute_twist(
    y_stations: Sequence[float] | npt.NDArray[np.float64],
    T_stations: Sequence[float] | npt.NDArray[np.float64],
    G: float,
    J_func: Callable[[float], float],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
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
                dtheta_dy, 0.0, float(y_seg[0]), args=(T_func, G, J_func), limit=100
            )

        for k in range(start + 1, end):
            if y_arr[k] - y_arr[k - 1] <= 1e-12:
                theta_rad[k] = theta_rad[k - 1]
            else:
                d_theta, _ = integrate.quad(
                    dtheta_dy,
                    float(y_arr[k - 1]),
                    float(y_arr[k]),
                    args=(T_func, G, J_func),
                    limit=100,
                )
                theta_rad[k] = theta_rad[k - 1] + d_theta

    return theta_rad, np.degrees(theta_rad)


def torsion_shear_flows(
    T_stations: Sequence[float] | npt.NDArray[np.float64],
    j_dist: JDistribution,
) -> WallShearFlows:
    """
    Torsional wall shear flows [N/m] at every station of j_dist["y"].
    T_stations must be sampled at the same y stations used for compute_J_distribution
    (same length, same duplicate-y jump rows).
    """
    T = np.asarray(T_stations, dtype=np.float64)
    if T.shape != j_dist["y"].shape:
        raise ValueError("T_stations must match j_dist['y'] in shape.")
    return {
        "top": j_dist["q_top_unit"] * T[:, None],
        "bot": j_dist["q_bot_unit"] * T[:, None],
        "web": j_dist["q_web_unit"] * T[:, None],
    }


def torsion_shear_flows_at(
    y: float,
    T: float,
    chord_func: Callable[[float], float],
    q_cells_norm: npt.ArrayLike,
) -> WallShearFlows:
    """Wall shear flows at one station: q = T * q_unit_norm / c(y)^2."""
    q_cells = float(T) * np.asarray(q_cells_norm, dtype=np.float64) / float(chord_func(float(y))) ** 2
    return cell_to_wall_flows(q_cells)