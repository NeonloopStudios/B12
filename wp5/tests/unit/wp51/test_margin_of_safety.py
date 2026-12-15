# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-15
"""Unit tests of the margins of safety: hand values, limits and invalid inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wp51.margin_of_safety import (
    column_buckling_stress,
    margin_of_safety,
    web_buckling_stress,
    web_shear_stress,
)
from wp51.sizing import max_rib_pitch


def test_margin_of_safety_known_stresses_returns_ratio() -> None:
    """300 MPa / 150 MPa = 2. The sign of the applied stress has no effect."""
    applied = np.array([150.0e6, -150.0e6, 600.0e6])

    margin = margin_of_safety(300.0e6, applied)

    np.testing.assert_allclose(margin, [2.0, 2.0, 0.5])


def test_margin_of_safety_zero_stress_returns_infinity() -> None:
    margin = margin_of_safety(300.0e6, np.array([0.0]))

    assert np.isinf(margin[0])


@pytest.mark.parametrize(
    ("critical", "applied"), [(0.0, 1.0), (-1.0, 1.0), (1.0, math.nan)]
)
def test_margin_of_safety_invalid_stress_raises(
    critical: float, applied: float
) -> None:
    with pytest.raises(ValueError):
        margin_of_safety(critical, np.array([applied]))


@pytest.mark.parametrize(
    ("shear", "flow", "expected"),
    [
        # V / sum(h t) = 60 kN / 0.006 m^2 = 10 MPa, times 1.5 = 15 MPa
        (60.0e3, 0.0, [15.0e6, 15.0e6]),
        # q / t = 50 kN/m / 0.01 m = 5 MPa
        (0.0, 50.0e3, [5.0e6, 5.0e6]),
        (60.0e3, 50.0e3, [20.0e6, 20.0e6]),
        # Opposite loads do not relieve each other
        (-60.0e3, 50.0e3, [20.0e6, 20.0e6]),
    ],
)
def test_web_shear_stress_hand_values(
    shear: float, flow: float, expected: list[float]
) -> None:
    """Two webs, h = 0.4 m and 0.2 m, t = 10 mm: sum(h t) = 0.006 m^2."""
    tau = web_shear_stress(
        np.array([shear]),
        np.array([[flow, -flow]]),
        np.array([[0.4, 0.2]]),
        np.array([0.01, 0.01]),
        1.5,
    )

    np.testing.assert_allclose(tau, [expected])


def test_web_shear_stress_zero_thickness_raises() -> None:
    with pytest.raises(ValueError):
        web_shear_stress(
            np.array([1.0]),
            np.array([[0.0]]),
            np.array([[0.4]]),
            np.array([0.0]),
            1.5,
        )


def test_web_buckling_stress_two_webs_matches_hand_values() -> None:
    """k = 12 (1 - nu^2) / pi^2 makes tau_cr = E (t / h)^2."""
    nu = 0.3
    k = 12.0 * (1.0 - nu**2) / math.pi**2

    tau_cr = web_buckling_stress(
        k, 70.0e9, nu, np.array([[0.4, 0.2], [0.2, 0.1]]), np.array([0.004, 0.01])
    )

    np.testing.assert_allclose(tau_cr, [[7.0e6, 175.0e6], [28.0e6, 700.0e6]])


def test_column_buckling_stress_unit_values_returns_euler_stress() -> None:
    """Euler column with I / A = leg^2 / 24 (Megson, thin equal-leg angle)."""
    stress = column_buckling_stress(1.0, 24.0e9 / math.pi**2, 0.05, 0.5)

    assert stress == pytest.approx(1.0e7)


def test_column_buckling_stress_clamped_is_four_times_pinned() -> None:
    pinned = column_buckling_stress(1.0, 72.4e9, 0.04, 0.4)
    clamped = column_buckling_stress(4.0, 72.4e9, 0.04, 0.4)

    assert clamped == pytest.approx(4.0 * pinned)


def test_column_buckling_stress_at_max_rib_pitch_equals_applied_stress() -> None:
    """The sizing sweep and the margins must use the same column."""
    pitch = max_rib_pitch(300.0e6, 0.04, 1.0, 72.4e9)

    assert column_buckling_stress(1.0, 72.4e9, 0.04, pitch) == pytest.approx(300.0e6)


@pytest.mark.parametrize("index", range(4))
def test_column_buckling_stress_zero_input_raises(index: int) -> None:
    inputs = [1.0, 72.4e9, 0.04, 0.4]
    inputs[index] = 0.0

    with pytest.raises(ValueError):
        column_buckling_stress(*inputs)
