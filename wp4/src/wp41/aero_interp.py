# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-01
"""Interpolation of the VSPAERO coefficients in Mach, alpha and span.

The VSPAERO database holds a coefficient c(y, M, alpha) (cl or cm_c4) at the
strip centres, at every Mach of a grid and at two angles of attack. This
module evaluates it at any (y, M, alpha). Each direction has its own method:

* Mach: cubic spline (scipy CubicSpline). Prandtl-Glauert makes the
  coefficients smooth in M; a straight line is about 2 % off near M = 0.8.
* alpha: straight line through the two database angles, also outside them.
  The fixed-wake solution is nearly, not exactly, linear in alpha. Direct
  VSPAERO runs at the same CL: lift centroid within 0.3 % for alpha from
  4 to 14 deg, 1 % at -27 deg (README_41, A-4).
* span: monotone cubic (scipy PchipInterpolator) from the strip centres to the
  stations, with the value 0 at the tip. It has no overshoot near the tip.

A single scipy RegularGridInterpolator is not used: it has one method for
all directions, its cubic methods need 4 points per direction (alpha has 2),
and it does not extrapolate in alpha.

Python 3.11-compatible, numpy and scipy only.
"""

from __future__ import annotations

from typing import TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline, PchipInterpolator

FloatArray: TypeAlias = npt.NDArray[np.float64]


def spline_in_mach(
    mach_grid: FloatArray, values: FloatArray, mach: float | FloatArray, axis: int
) -> FloatArray:
    """Cubic spline over the Mach grid, evaluated at one or more Mach numbers.

    Args:
        mach_grid: Mach grid, strictly ascending, shape (n_mach,).
        values: Table with the Mach grid along `axis`.
        mach: Mach number(s) inside the grid.
        axis: Axis of `values` that holds the Mach grid.

    Returns:
        The table at the Mach number(s); the Mach axis is replaced by the
        shape of `mach`.

    Raises:
        ValueError: If a Mach number is outside the grid.
    """
    m = np.atleast_1d(np.asarray(mach, dtype=np.float64))
    if not (np.all(m >= mach_grid[0]) and np.all(m <= mach_grid[-1])):
        raise ValueError(f"Mach {m} outside the grid [{mach_grid[0]}, {mach_grid[-1]}]")
    return np.asarray(CubicSpline(mach_grid, values, axis=axis)(mach), dtype=np.float64)


def alpha_weight(target: float | FloatArray, at_a0: float | FloatArray,
                 at_a1: float | FloatArray) -> FloatArray:
    """Weight s of the straight line in alpha: target = at_a0 + s (at_a1 - at_a0).

    s = 0 at the first database angle, s = 1 at the second. s outside [0, 1]
    is an extrapolation.
    """
    a0 = np.asarray(at_a0, dtype=np.float64)
    a1 = np.asarray(at_a1, dtype=np.float64)
    return np.asarray((np.asarray(target, dtype=np.float64) - a0) / (a1 - a0), dtype=np.float64)


def linear_in_alpha(at_a0: FloatArray, at_a1: FloatArray, s: float) -> FloatArray:
    """Value on the straight line in alpha at weight s (see alpha_weight)."""
    return np.asarray(at_a0 + s * (at_a1 - at_a0), dtype=np.float64)


def strips_to_stations(
    y_strip: FloatArray, strip_values: FloatArray, half_span_m: float, y: FloatArray
) -> FloatArray:
    """Strip values to the stations: PCHIP through the strip centres and 0 at the tip.

    Args:
        y_strip: Strip centres, strictly ascending, below half_span_m [m].
        strip_values: Value at each strip centre (for example cl c or cm c^2).
        half_span_m: b / 2, where the value is 0 [m].
        y: Stations [m].

    Returns:
        The value at the stations.
    """
    y_points = np.append(y_strip, half_span_m)
    v_points = np.append(strip_values, 0.0)
    return np.asarray(PchipInterpolator(y_points, v_points)(y), dtype=np.float64)


def strip_coefficient(
    mach_grid: FloatArray, alpha_grid: FloatArray, table: FloatArray,
    mach: float, alpha_deg: float,
) -> FloatArray:
    """Coefficient at the strip centres at one (M, alpha).

    Args:
        mach_grid: Mach grid, shape (n_mach,).
        alpha_grid: The two database angles, shape (2,) [deg].
        table: Strip coefficient, shape (n_strip, n_mach, 2).
        mach: Mach number inside the grid.
        alpha_deg: Angle of attack, any value [deg].

    Returns:
        The coefficient at the strip centres, shape (n_strip,).
    """
    at_mach = spline_in_mach(mach_grid, table, mach, axis=1)  # (n_strip, 2)
    s = float((alpha_deg - alpha_grid[0]) / (alpha_grid[1] - alpha_grid[0]))
    return linear_in_alpha(at_mach[:, 0], at_mach[:, 1], s)


def coefficient_field(
    mach_grid: FloatArray, alpha_grid: FloatArray, y_strip: FloatArray,
    chord_strip: FloatArray, half_span_m: float, table: FloatArray,
    mach: float, alpha_deg: float, y: FloatArray, chord: FloatArray,
) -> FloatArray:
    """Coefficient c(y, M, alpha) at the stations: the full 3-D interpolation.

    The product coefficient x chord goes to the stations (it is 0 at the tip),
    then it is divided by the station chord.

    Args:
        mach_grid: Mach grid, shape (n_mach,).
        alpha_grid: The two database angles, shape (2,) [deg].
        y_strip: Strip centres, shape (n_strip,) [m].
        chord_strip: Strip chords, shape (n_strip,) [m].
        half_span_m: b / 2 [m].
        table: Strip coefficient, shape (n_strip, n_mach, 2).
        mach: Mach number inside the grid.
        alpha_deg: Angle of attack [deg].
        y: Stations [m].
        chord: Chord at the stations [m], > 0.

    Returns:
        The coefficient at the stations.
    """
    strips = strip_coefficient(mach_grid, alpha_grid, table, mach, alpha_deg)
    return strips_to_stations(y_strip, strips * chord_strip, half_span_m, y) / chord
