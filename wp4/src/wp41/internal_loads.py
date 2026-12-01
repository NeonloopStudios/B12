# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-01
"""WP4.1 shear force and bending moment of the wing (README_41, section 8).

Body axes (README_41, section 3): x forward, y right, z down. Right half-wing,
cantilever root at the centreline. Each diagram value is the resultant of the
loads outboard of the station y:

    f_z(y) = -N'(y) + n w'(y)                  load per unit span, down positive
    S_z(y) = int_y^{b/2} f_z dy  + sum F_j     (point loads outboard of y)
    M_x(y) = int_y^{b/2} S_z dy                (moment of all loads outboard of y)

For n > 0 the lift points up, so S_z and M_x are negative. A point force F_j
at y_j adds F_j to S_z inboard of y_j and F_j (y_j - y) to M_x.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, TypeAlias

import numpy as np
import numpy.typing as npt
from scipy.integrate import trapezoid

from wp41.integrate import integral_from_tip

FloatArray: TypeAlias = npt.NDArray[np.float64]

# A station closer than this to a point load is the same knot (round-off only).
KNOT_MERGE_M: Final[float] = 1.0e-9


@dataclass(frozen=True)
class ShearMoment:
    """Shear force and bending moment diagrams of one load case (body axes).

    The knots are the stations plus the point-load stations. A point-load
    station appears twice: the first row is the inboard side (it includes the
    point force), the second row the outboard side.

    Attributes:
        y_m: Knots [m], non-decreasing, shape (n_knot,).
        fz_npm: Load per unit span along z, down positive [N/m].
        shear_z_n: Shear force S_z [N].
        moment_x_nm: Bending moment M_x [N m].
    """

    y_m: FloatArray
    fz_npm: FloatArray
    shear_z_n: FloatArray
    moment_x_nm: FloatArray

    def strictly_increasing(self) -> ShearMoment:
        """The same diagrams with one row per knot (the inboard row of a point load).

        M_x is continuous at a point load, so only the shear loses its step.
        """
        _, first = np.unique(self.y_m, return_index=True)
        return ShearMoment(
            y_m=self.y_m[first], fz_npm=self.fz_npm[first],
            shear_z_n=self.shear_z_n[first], moment_x_nm=self.moment_x_nm[first],
        )


def shear_moment(
    y: FloatArray,
    n_prime_npm: FloatArray,
    inertial_npm: FloatArray,
    half_span_m: float,
    point_y_m: FloatArray,
    point_fz_n: FloatArray,
) -> ShearMoment:
    """Shear force and bending moment from the distributed and the point loads.

    Args:
        y: Stations [m], strictly increasing, from 0 to half_span_m.
        n_prime_npm: N'(y), lift per unit span, up positive [N/m].
        inertial_npm: n w'(y), weight per unit span times n, down positive [N/m].
        half_span_m: b / 2 [m].
        point_y_m: Stations of the point loads [m], in (0, half_span_m].
        point_fz_n: Point forces along z, down positive, times n [N].

    Returns:
        The diagrams in body axes.

    Raises:
        ValueError: If the shapes differ or a point load is outside the wing.
    """
    if y.ndim != 1 or n_prime_npm.shape != y.shape or inertial_npm.shape != y.shape:
        raise ValueError(
            f"y {y.shape}, N' {n_prime_npm.shape} and n w' {inertial_npm.shape} "
            "need the same 1-D shape"
        )
    if point_y_m.shape != point_fz_n.shape or point_y_m.ndim != 1:
        raise ValueError(
            f"point_y_m {point_y_m.shape} and point_fz_n {point_fz_n.shape} differ"
        )
    if not np.all((point_y_m > 0.0) & (point_y_m <= half_span_m)):
        raise ValueError(f"point loads at {point_y_m} must lie in (0, {half_span_m}]")

    fz = -n_prime_npm + inertial_npm
    grid = np.unique(np.concatenate((y, point_y_m)))
    # a station within round-off of a point load merges into the point-load station
    near = np.abs(grid[:, None] - point_y_m[None, :]) <= KNOT_MERGE_M
    grid = grid[~np.any(near & (grid[:, None] != point_y_m[None, :]), axis=1)]
    shear_cont = integral_from_tip(y, fz, half_span_m, grid)
    moment_cont = integral_from_tip(grid, shear_cont, half_span_m, grid)

    outboard = point_y_m[None, :] > grid[:, None]  # (n_grid, n_point)
    shear_out = shear_cont + (outboard * point_fz_n).sum(axis=1)
    moment = moment_cont + (outboard * point_fz_n * (point_y_m - grid[:, None])).sum(axis=1)
    at_point = point_y_m[None, :] == grid[:, None]
    shear_in = shear_out + (at_point * point_fz_n).sum(axis=1)

    # one row per knot, two rows at a point load: inboard first, then outboard
    repeat = 1 + at_point.any(axis=1).astype(np.int64)
    rows = np.repeat(np.arange(grid.size), repeat)
    second = np.zeros(rows.size, dtype=bool)
    second[1:] = rows[1:] == rows[:-1]
    shear = np.where(second, shear_out[rows], shear_in[rows])
    return ShearMoment(
        y_m=grid[rows],
        fz_npm=np.interp(grid, y, fz)[rows],
        shear_z_n=np.asarray(shear, dtype=np.float64),
        moment_x_nm=moment[rows],
    )


def check_root_equilibrium(
    loads: ShearMoment, load_factor: float, w_fuselage_n: float, tolerance: float
) -> None:
    """Check S_z(0) = -n W_fus / 2: the wing carries the fuselage group (no tail load).

    Args:
        loads: Diagrams of the case.
        load_factor: n [-], not zero.
        w_fuselage_n: Weight of everything not on the wing: W - W_fuel - engines [N].
        tolerance: Largest allowed difference, a fraction of |n W_fus / 2|.

    Raises:
        ValueError: If the root shear differs by more than the tolerance.
    """
    expected = -load_factor * w_fuselage_n / 2.0
    actual = float(loads.shear_z_n[0])
    if not abs(actual - expected) <= tolerance * abs(expected):
        raise ValueError(
            f"root shear S_z(0) = {actual:.1f} N differs from -n W_fus / 2 = "
            f"{expected:.1f} N by more than {tolerance:.1%}"
        )


def tip_deflection_measure(loads: ShearMoment, half_span_m: float) -> float:
    """delta* = int_0^{b/2} M_bend(y) (b/2 - y) dy [N m^3], with M_bend = -M_x.

    For a constant bending stiffness EI, the tip deflection is delta* / EI
    (unit-load method on the cantilever). Positive is tip up. It ranks the load
    cases by deflection before EI(y) is known; it is not the deflection itself.
    """
    knots = loads.strictly_increasing()
    arm = half_span_m - knots.y_m
    return float(trapezoid(-knots.moment_x_nm * arm, knots.y_m))
