# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-07
"""Unit tests for wp51.spar_buckling (plate buckling stress, eq. 9.6)."""

from __future__ import annotations

import numpy as np
import pytest

from wp51.spar_buckling import (
    critical_buckling_stress,
    height_over_chord,
    interpolated_height_over_chord,
    spar_buckling_table,
    spar_heights_over_chord,
)

E_PA = 72.4e9
NU = 0.33


def test_critical_buckling_stress_shear_hand_value_matches() -> None:
    """k_s=5.35, t=2 mm, b=0.25 m: eq. 9.6 gives 22.8804 MPa.

    k_s = 5.35: simply supported plate in shear, a/b -> infinity (Timoshenko & Gere).
    """
    b = np.array([0.25], dtype=np.float64)

    tau = critical_buckling_stress(5.35, E_PA, NU, 2.0e-3, b)

    assert tau.shape == (1,)
    assert tau[0] == pytest.approx(22.88044e6, rel=1e-6)


def test_height_over_chord_front_spar_returns_scaled_height() -> None:
    """Front spar of WP4: (5.46 + 5.4) .dat units, 11.97 .dat units = 0.12 c."""
    h_c = height_over_chord(5.46, -5.4, 11.97, 0.12)

    assert h_c == pytest.approx(10.86 * 0.12 / 11.97)


@pytest.mark.parametrize(
    ("x_c", "expected"),
    [(0.2, 0.10), (0.7, 0.06), (0.45, 0.08), (0.35, 0.088)],
)
def test_interpolated_height_over_chord_linear_between_spars(
    x_c: float, expected: float
) -> None:
    """Height changes linearly from 0.10 c at x/c=0.2 to 0.06 c at x/c=0.7."""
    h_c = interpolated_height_over_chord(x_c, 0.2, 0.10, 0.7, 0.06)

    assert h_c == pytest.approx(expected)


def test_spar_buckling_table_shape_and_span_ends() -> None:
    """Table has one row per station, y from 0 to b/2."""
    tab = spar_buckling_table(4.0, E_PA, NU, 2.0e-3, 0.09, 3.66, 0.4, 12.19, 11)

    assert tab.shape == (11, 2)
    assert tab.dtype == np.float64
    assert tab[0, 0] == pytest.approx(0.0)
    assert tab[-1, 0] == pytest.approx(12.19)


def test_spar_buckling_table_tip_to_root_ratio_is_inverse_taper_squared() -> None:
    """tau_cr scales with 1/c^2, so tau_tip / tau_root = 1 / taper^2."""
    tab = spar_buckling_table(4.0, E_PA, NU, 2.0e-3, 0.09, 3.66, 0.4, 12.19, 11)

    ratio = tab[-1, 1] / tab[0, 1]

    assert ratio == pytest.approx(1.0 / 0.4**2)


def test_spar_buckling_table_root_matches_point_formula() -> None:
    """Root row equals eq. 9.6 with b = height_c * root chord."""
    b_root = np.array([0.09 * 3.66], dtype=np.float64)

    tab = spar_buckling_table(4.0, E_PA, NU, 2.0e-3, 0.09, 3.66, 0.4, 12.19, 11)

    expected = critical_buckling_stress(4.0, E_PA, NU, 2.0e-3, b_root)[0]
    assert tab[0, 1] == pytest.approx(expected)


def test_critical_buckling_stress_zero_thickness_raises() -> None:
    """Degenerate input: t = 0."""
    b = np.array([0.25], dtype=np.float64)

    with pytest.raises(ValueError, match="t must be > 0"):
        critical_buckling_stress(4.0, E_PA, NU, 0.0, b)


def test_critical_buckling_stress_zero_width_raises() -> None:
    """Degenerate input: b = 0 at one station."""
    b = np.array([0.25, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match="b must be > 0"):
        critical_buckling_stress(4.0, E_PA, NU, 2.0e-3, b)


def test_height_over_chord_inverted_corners_raises() -> None:
    """Top corner below the bottom corner."""
    with pytest.raises(ValueError, match="z_top_dat"):
        height_over_chord(-5.4, 5.46, 11.97, 0.12)


@pytest.mark.parametrize("x_c", [0.1, 0.8, float("nan")])
def test_interpolated_height_over_chord_outside_box_raises(x_c: float) -> None:
    """Web position outside the spars, or NaN."""
    with pytest.raises(ValueError, match="x_c"):
        interpolated_height_over_chord(x_c, 0.2, 0.10, 0.7, 0.06)


def test_spar_buckling_table_one_station_raises() -> None:
    """Fewer than two stations."""
    with pytest.raises(ValueError, match="n_stations"):
        spar_buckling_table(4.0, E_PA, NU, 2.0e-3, 0.09, 3.66, 0.4, 12.19, 1)


@pytest.mark.parametrize(
    "points",
    [
        [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8), (0.7, -4.51)],
        [(0.7, -4.51), (0.2, 5.46), (0.7, 2.8), (0.2, -5.4)],
    ],
)
def test_spar_heights_over_chord_any_order_returns_front_and_rear(
    points: list[tuple[float, float]],
) -> None:
    """WP4 corners: front 10.86, rear 7.31 .dat units; 11.97 .dat units = 0.12 c."""
    front_x, front_h, rear_x, rear_h = spar_heights_over_chord(points, 11.97, 0.12)

    assert front_x == pytest.approx(0.2)
    assert front_h == pytest.approx(10.86 * 0.12 / 11.97)
    assert rear_x == pytest.approx(0.7)
    assert rear_h == pytest.approx(7.31 * 0.12 / 11.97)


@pytest.mark.parametrize(
    "points",
    [
        [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8)],
        [(0.2, -5.4), (0.2, 5.46), (0.45, 2.8), (0.7, -4.51)],
    ],
)
def test_spar_heights_over_chord_bad_corners_raises(
    points: list[tuple[float, float]],
) -> None:
    """Three corners, or only one corner at the rear spar."""
    with pytest.raises(ValueError, match="corners"):
        spar_heights_over_chord(points, 11.97, 0.12)
