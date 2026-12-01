# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-01
"""Tests of wp41.aero_interp on an analytic coefficient table.

The table is c(y, M, alpha) = 1.2 (0.3 + 0.08 alpha) sqrt(1 - (y/b)^2) / sqrt(1 - M^2):
elliptic in y, linear in alpha and Prandtl-Glauert in M, as the VSPAERO data.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from wp41 import aero_interp as ai

HALF_SPAN = 12.19
MACHS = np.round(np.arange(0.10, 0.851, 0.05), 2)  # spacing of the VSPAERO grid
I_055 = int(np.flatnonzero(np.isclose(MACHS, 0.55))[0])
ALPHAS = np.array([0.0, 10.0], dtype=np.float64)
Y_STRIP = (np.arange(80, dtype=np.float64) + 0.5) * HALF_SPAN / 80
CHORD_STRIP = 3.66 - (3.66 - 1.464) * Y_STRIP / HALF_SPAN


def _c(y: np.ndarray, mach: float, alpha: float) -> np.ndarray:
    return 1.2 * (0.3 + 0.08 * alpha) * np.sqrt(1.0 - (y / HALF_SPAN) ** 2) / math.sqrt(
        1.0 - mach**2
    )


TABLE = np.stack(
    [np.stack([_c(Y_STRIP, m, a) for a in ALPHAS], axis=-1) for m in MACHS], axis=1
)  # (n_strip, n_mach, 2)


def test_spline_in_mach_at_grid_node_returns_the_node() -> None:
    values = ai.spline_in_mach(MACHS, TABLE, 0.55, axis=1)

    assert values.shape == (Y_STRIP.size, 2)
    assert values.dtype == np.float64
    np.testing.assert_allclose(values, TABLE[:, I_055, :], rtol=1e-12)


def test_spline_in_mach_between_nodes_follows_prandtl_glauert() -> None:
    values = ai.spline_in_mach(MACHS, TABLE, 0.82, axis=1)  # between 0.80 and 0.85

    np.testing.assert_allclose(values[:, 1], _c(Y_STRIP, 0.82, 10.0), rtol=1e-3)


@pytest.mark.parametrize("mach", [0.05, 0.86])
def test_spline_in_mach_outside_grid_raises(mach: float) -> None:
    with pytest.raises(ValueError, match="outside the grid"):
        ai.spline_in_mach(MACHS, TABLE, mach, axis=1)


@given(s=st.floats(-2.0, 3.0))
def test_linear_in_alpha_and_alpha_weight_are_inverse(s: float) -> None:
    at_a0, at_a1 = TABLE[:, 2, 0], TABLE[:, 2, 1]

    values = ai.linear_in_alpha(at_a0, at_a1, s)

    np.testing.assert_allclose(ai.alpha_weight(values[7], at_a0[7], at_a1[7]), s,
                               rtol=1e-9, atol=1e-12)


def test_strip_coefficient_extrapolated_alpha_is_exact_for_linear_data() -> None:
    """alpha = 13.7 deg lies outside [0, 10]; the data are linear in alpha."""
    values = ai.strip_coefficient(MACHS, ALPHAS, TABLE, 0.4, 13.7)

    np.testing.assert_allclose(values, _c(Y_STRIP, 0.4, 13.7), rtol=1e-12)


def test_strips_to_stations_is_zero_at_the_tip() -> None:
    y = np.linspace(0.0, HALF_SPAN, 120, dtype=np.float64)

    values = ai.strips_to_stations(Y_STRIP, _c(Y_STRIP, 0.4, 5.0), HALF_SPAN, y)

    assert values[-1] == pytest.approx(0.0, abs=1e-12)
    inner = y <= 0.95 * HALF_SPAN
    np.testing.assert_allclose(values[inner], _c(y[inner], 0.4, 5.0), rtol=2e-3)


def test_coefficient_field_matches_the_analytic_coefficient() -> None:
    y = np.linspace(0.0, HALF_SPAN, 120, dtype=np.float64)
    chord = 3.66 - (3.66 - 1.464) * y / HALF_SPAN

    values = ai.coefficient_field(
        MACHS, ALPHAS, Y_STRIP, CHORD_STRIP, HALF_SPAN, TABLE, 0.47, -6.3, y, chord
    )

    inner = y <= 0.95 * HALF_SPAN
    assert values.shape == y.shape
    np.testing.assert_allclose(values[inner], _c(y[inner], 0.47, -6.3), rtol=3e-3)
