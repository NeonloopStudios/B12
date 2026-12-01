# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-01
"""Tests of wp41.internal_loads against closed-form cantilever results.

Uniform load f on a cantilever of length L (root at y = 0, free tip at L):
S(y) = f (L - y), M(y) = f (L - y)^2 / 2, and the unit-load tip deflection
measure int M (L - y) dy = f L^4 / 8 (EI delta_tip for constant EI).
Point force F at y_j: S = F and M = F (y_j - y) inboard of y_j, zero outboard.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from wp41.internal_loads import (
    ShearMoment,
    check_root_equilibrium,
    shear_moment,
    tip_deflection_measure,
)

L = 11.7
F_Z = 37.3
Y_STATION = 4.9


def _stations(extra: float = Y_STATION, n: int = 118) -> np.ndarray:
    return np.unique(np.concatenate((np.linspace(0.0, L, n), [extra])))


def _no_points() -> tuple[np.ndarray, np.ndarray]:
    return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)


def test_shear_moment_uniform_down_load_matches_cantilever() -> None:
    y = _stations()
    zeros = np.zeros_like(y)

    loads = shear_moment(y, zeros, np.full_like(y, F_Z), L, *_no_points())

    i = int(np.flatnonzero(np.isclose(loads.y_m, Y_STATION))[0])
    assert loads.shear_z_n[i] == pytest.approx(F_Z * (L - Y_STATION))
    assert loads.moment_x_nm[i] == pytest.approx(F_Z * (L - Y_STATION) ** 2 / 2.0)
    assert loads.shear_z_n[-1] == pytest.approx(0.0, abs=1e-9)
    assert loads.moment_x_nm[-1] == pytest.approx(0.0, abs=1e-9)
    assert loads.moment_x_nm.dtype == np.float64


def test_shear_moment_upward_lift_gives_negative_body_axis_diagrams() -> None:
    """n > 0: lift up, so S_z < 0 and M_x < 0 inboard of the tip (README_41)."""
    y = _stations()

    loads = shear_moment(y, np.full_like(y, 523.7), np.zeros_like(y), L, *_no_points())

    assert np.all(loads.shear_z_n[:-1] < 0.0)
    assert np.all(loads.moment_x_nm[:-1] < 0.0)


def test_shear_moment_point_force_steps_shear_and_kinks_moment() -> None:
    y = _stations(extra=2.3)
    zeros = np.zeros_like(y)
    y_j, force = 4.4, 1234.5

    loads = shear_moment(y, zeros, zeros, L, np.array([y_j]), np.array([force]))

    rows = np.flatnonzero(np.isclose(loads.y_m, y_j))
    assert rows.size == 2  # inboard row, then outboard row
    assert loads.shear_z_n[rows[0]] == pytest.approx(force)
    assert loads.shear_z_n[rows[1]] == pytest.approx(0.0, abs=1e-9)
    i = int(np.flatnonzero(np.isclose(loads.y_m, 2.3))[0])
    assert loads.shear_z_n[i] == pytest.approx(force)
    assert loads.moment_x_nm[i] == pytest.approx(force * (y_j - 2.3))
    assert np.all(loads.moment_x_nm[loads.y_m >= y_j] == pytest.approx(0.0, abs=1e-9))


def test_strictly_increasing_keeps_the_inboard_row_of_a_point_load() -> None:
    y = _stations()
    zeros = np.zeros_like(y)
    loads = shear_moment(y, zeros, zeros, L, np.array([4.4]), np.array([812.3]))

    knots = loads.strictly_increasing()

    assert np.all(np.diff(knots.y_m) > 0.0)
    assert knots.y_m.size == loads.y_m.size - 1
    i = int(np.flatnonzero(np.isclose(knots.y_m, 4.4))[0])
    assert knots.shear_z_n[i] == pytest.approx(812.3)


@given(
    lift=st.floats(100.0, 5_000.0),
    y_j=st.floats(0.5, L),
    force=st.floats(0.0, 2.0e4),
)
def test_shear_moment_root_values_match_statics(lift: float, y_j: float, force: float) -> None:
    """Uniform lift p up and a force F down at y_j: S(0) = -p L + F, M(0) = -p L^2/2 + F y_j."""
    y = _stations()

    loads = shear_moment(
        y, np.full_like(y, lift), np.zeros_like(y), L, np.array([y_j]), np.array([force])
    )

    assert loads.shear_z_n[0] == pytest.approx(-lift * L + force, rel=1e-9, abs=1e-6)
    assert loads.moment_x_nm[0] == pytest.approx(
        -lift * L**2 / 2.0 + force * y_j, rel=1e-4, abs=1e-3
    )


def test_check_root_equilibrium_correct_fuselage_weight_passes() -> None:
    y = _stations()
    lift, n, w_engine = 523.7, 2.1, 812.3  # one engine per half-wing
    loads = shear_moment(
        y, np.full_like(y, lift), np.zeros_like(y), L, np.array([4.4]),
        np.array([n * w_engine]),
    )
    weight = 2.0 * lift * L / n  # 2 int N' dy = n W
    w_fuselage = weight - 2.0 * w_engine

    check_root_equilibrium(loads, n, w_fuselage, tolerance=1e-9)


def test_check_root_equilibrium_wrong_fuselage_weight_raises() -> None:
    y = _stations()
    loads = shear_moment(y, np.full_like(y, 523.7), np.zeros_like(y), L, *_no_points())
    weight = 2.0 * 523.7 * L / 2.1

    with pytest.raises(ValueError, match="root shear"):
        check_root_equilibrium(loads, 2.1, 1.05 * weight, tolerance=0.01)


def test_tip_deflection_measure_uniform_lift_is_q_l4_over_8() -> None:
    y = np.linspace(0.0, L, 2001)
    loads = shear_moment(y, np.full_like(y, F_Z), np.zeros_like(y), L, *_no_points())

    assert tip_deflection_measure(loads, L) == pytest.approx(F_Z * L**4 / 8.0, rel=1e-5)


def test_tip_deflection_measure_constant_moment_is_m_l2_over_2() -> None:
    y = np.linspace(0.0, L, 7)
    loads = ShearMoment(
        y_m=y, fz_npm=np.zeros_like(y), shear_z_n=np.zeros_like(y),
        moment_x_nm=np.full_like(y, -2_345.6),
    )

    assert tip_deflection_measure(loads, L) == pytest.approx(2_345.6 * L**2 / 2.0)


def test_shear_moment_shape_mismatch_raises() -> None:
    y = _stations()

    with pytest.raises(ValueError, match="same 1-D shape"):
        shear_moment(y, np.zeros(3), np.zeros_like(y), L, *_no_points())


@pytest.mark.parametrize("y_j", [0.0, -1.0, L + 0.1])
def test_shear_moment_point_load_outside_wing_raises(y_j: float) -> None:
    y = _stations()
    zeros = np.zeros_like(y)

    with pytest.raises(ValueError, match="point loads"):
        shear_moment(y, zeros, zeros, L, np.array([y_j]), np.array([100.0]))
