# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-15
"""Unit tests for wp51.transverse_shear web geometry and shear flow calculation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from wp51.transverse_shear import (
    points_to_verticals,
    transverse_shear_flow,
)

# Asymmetric trapezoidal box in WP4 CCW order: [front_top, front_bot, rear_bot, rear_top]
_ASYM_POINTS: list[tuple[float, float]] = [
    (0.18, -5.7),
    (0.18, 4.9),
    (0.73, 2.3),
    (0.73, -3.8),
]


def test_points_to_verticals_asymmetric_multicell_interpolates_on_box_domain() -> None:
    stiff_xcs = [0.33, 0.58]
    stiff_ts = [3.7, 2.9]
    t_spar = 7.4

    verts = points_to_verticals(_ASYM_POINTS, t_spar, stiff_xcs, stiff_ts)

    h_front = 4.9 - (-5.7)
    h_rear = 2.3 - (-3.8)
    xi_1 = (0.33 - 0.18) / (0.73 - 0.18)
    xi_2 = (0.58 - 0.18) / (0.73 - 0.18)
    h_1 = h_front + xi_1 * (h_rear - h_front)
    h_2 = h_front + xi_2 * (h_rear - h_front)

    assert len(verts) == 4
    assert [v.h for v in verts] == pytest.approx([h_front, h_1, h_2, h_rear])
    assert [v.t for v in verts] == pytest.approx([t_spar, 3.7, 2.9, t_spar])


def test_points_to_verticals_no_stiffeners_returns_front_and_rear_only() -> None:
    verts = points_to_verticals(_ASYM_POINTS, 6.3, [], [])

    assert len(verts) == 2
    assert verts[0].h == pytest.approx(10.6)
    assert verts[1].h == pytest.approx(6.1)
    assert verts[0].t == pytest.approx(6.3)
    assert verts[1].t == pytest.approx(6.3)


def test_transverse_shear_flow_multicell_matches_hand_formula_and_equilibrium() -> None:
    y_grid = np.array([0.0, 3.1, 6.2, 9.3], dtype=np.float64)
    # Quadratic shear distribution S(y) = 185000 - 11000*y - 400*y^2 so spline is exact.
    s_grid = 185_000.0 - 11_000.0 * y_grid - 400.0 * y_grid**2
    y_eval = 2.35
    v_exact = 185_000.0 - 11_000.0 * y_eval - 400.0 * y_eval**2
    chord_m = 2.83
    sf = 1.5
    tmax_dat = 11.3
    tmax_c = 0.131
    t_spar = 7.4
    stiff_xcs = [0.33, 0.58]
    stiff_ts = [3.7, 2.9]

    flows = transverse_shear_flow(
        y=y_eval,
        chord_m=chord_m,
        shear_distribution=(y_grid, s_grid),
        SF=sf,
        points=_ASYM_POINTS,
        spar_thickness=t_spar,
        vertical_stiffeners_chordwise_pos=stiff_xcs,
        vertical_stiffeners_thickness=stiff_ts,
        tmax_dat=tmax_dat,
        tmax_c=tmax_c,
    )

    verts = points_to_verticals(_ASYM_POINTS, t_spar, stiff_xcs, stiff_ts)
    dat_to_m = tmax_c * chord_m / tmax_dat
    h_m = [v.h * dat_to_m for v in verts]
    t_m = [v.t * 1.0e-3 for v in verts]
    area_sum = sum(h * t for h, t in zip(h_m, t_m, strict=True))
    tau_expected = 1.5 * sf * v_exact / area_sum
    expected_flows = [-tau_expected * t for t in t_m]

    assert len(flows) == 4
    assert flows == pytest.approx(expected_flows, rel=1.0e-12)
    # Vertical force equilibrium: sum(-q_k * h_k) = k_v * SF * V.
    net_upward = sum(-q * h for q, h in zip(flows, h_m, strict=True))
    assert net_upward == pytest.approx(1.5 * sf * v_exact, rel=1.0e-12)


def test_transverse_shear_flow_negative_shear_flips_sign_downward() -> None:
    y_grid = np.array([0.0, 4.0, 8.0], dtype=np.float64)
    s_grid = np.array([-92_000.0, -54_000.0, 0.0], dtype=np.float64)

    flows = transverse_shear_flow(
        y=2.0,
        chord_m=3.11,
        shear_distribution=(y_grid, s_grid),
        SF=1.5,
        points=_ASYM_POINTS,
        spar_thickness=5.5,
        vertical_stiffeners_chordwise_pos=[],
        vertical_stiffeners_thickness=[],
        tmax_dat=11.3,
        tmax_c=0.131,
    )

    assert len(flows) == 2
    assert all(q > 0.0 for q in flows)
    assert flows[0] == pytest.approx(flows[1], rel=1.0e-12)


@pytest.mark.parametrize(
    ("points", "t_spar", "st_x", "st_t", "match"),
    [
        (_ASYM_POINTS[:3], 5.0, [], [], "4 corners"),
        (_ASYM_POINTS, 0.0, [], [], "spar_thickness"),
        (_ASYM_POINTS, math.nan, [], [], "spar_thickness"),
        (_ASYM_POINTS, 5.0, [0.35, 0.55], [4.0], "same length"),
        (_ASYM_POINTS, 5.0, [0.80], [4.0], "must lie within"),
        (_ASYM_POINTS, 5.0, [0.35], [-1.0], "stiffener thickness"),
        (
            [(0.70, -5.0), (0.70, 5.0), (0.20, 3.0), (0.20, -3.0)],
            5.0,
            [],
            [],
            "front spar x/c",
        ),
        (
            [(0.20, 1.0), (0.20, 1.0), (0.70, 3.0), (0.70, -3.0)],
            5.0,
            [],
            [],
            "front spar height",
        ),
    ],
)
def test_points_to_verticals_invalid_inputs_raise(
    points: list[tuple[float, float]],
    t_spar: float,
    st_x: list[float],
    st_t: list[float],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        points_to_verticals(points, t_spar, st_x, st_t)


@pytest.mark.parametrize(
    ("y", "chord_m", "sf", "tmax_dat", "tmax_c", "match"),
    [
        (math.nan, 3.0, 1.5, 11.3, 0.12, "y must be finite"),
        (1.0, 0.0, 1.5, 11.3, 0.12, "chord_m"),
        (1.0, 3.0, 0.0, 11.3, 0.12, "SF"),
        (1.0, 3.0, 1.5, -1.0, 0.12, "tmax_dat"),
        (1.0, 3.0, 1.5, 11.3, math.nan, "tmax_c"),
    ],
)
def test_transverse_shear_flow_invalid_scalars_raise(
    y: float,
    chord_m: float,
    sf: float,
    tmax_dat: float,
    tmax_c: float,
    match: str,
) -> None:
    y_grid = np.array([0.0, 4.0, 8.0], dtype=np.float64)
    s_grid = np.array([1.0e5, 5.0e4, 0.0], dtype=np.float64)

    with pytest.raises(ValueError, match=match):
        transverse_shear_flow(
            y=y,
            chord_m=chord_m,
            shear_distribution=(y_grid, s_grid),
            SF=sf,
            points=_ASYM_POINTS,
            spar_thickness=6.0,
            vertical_stiffeners_chordwise_pos=[],
            vertical_stiffeners_thickness=[],
            tmax_dat=tmax_dat,
            tmax_c=tmax_c,
        )
