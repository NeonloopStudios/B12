# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-12-01
"""Unit tests for WP4.2 bending modules: chord, centroid, stiffness, displacement, plots."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import scipy.integrate as spi  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from configs.aircraft import WING  # noqa: E402
from configs.mat_props import AL2024_T81  # noqa: E402
from configs.wp42.wingbox import WingboxGeometry  # noqa: E402
from wp42 import (  # noqa: E402
    bending_displacement,
    bending_figures,
    bending_stiffness,
    centroid,
    chord,
)

UNIFORM_MOMENT_PATH: Final[Path] = Path(__file__).resolve().parent / "uniform_moment.txt"


def test_chord_returns_root_tip_and_interior_linear_taper() -> None:
    half_span = WING.half_span_m
    y_interior = 4.37

    c_root = chord.chord(0.0)
    c_tip = chord.chord(half_span)
    c_mid = chord.chord(y_interior)

    expected_mid = WING.root_chord - (WING.root_chord - WING.taper * WING.root_chord) * (
        y_interior / half_span
    )
    assert c_root == pytest.approx(WING.root_chord, rel=1e-12)
    assert c_tip == pytest.approx(WING.root_chord * WING.taper, rel=1e-12)
    assert c_mid == pytest.approx(expected_mid, rel=1e-12)


def test_centroid_quad_asymmetric_trapezoid_matches_analytical() -> None:
    # Front spar x=0.20, height 10.90 (z in [-5.44, 5.46]); rear spar x=0.70, height 7.31 ([-4.51, 2.80])
    pts = [(0.20, -5.44), (0.20, 5.46), (0.70, 2.80), (0.70, -4.51)]
    tmax_ul = 100.0
    tmax_c = 1.0

    (cx, cz), area = centroid.centroid_quad(pts, tmax_ul=tmax_ul, tmax_c=tmax_c)

    h1 = 10.90
    h2 = 7.31
    w = 0.50
    expected_area = 0.5 * (h1 + h2) * w
    expected_cx = 0.20 + w * (h1 + 2.0 * h2) / (3.0 * (h1 + h2))
    assert area == pytest.approx(expected_area, rel=1e-12)
    assert cx == pytest.approx(expected_cx, rel=1e-12)
    assert -0.02 < cz < 0.02


def test_centroid_quad_collinear_points_raises() -> None:
    collinear = [(0.1, 0.0), (0.3, 0.0), (0.6, 0.0), (0.9, 0.0)]

    with pytest.raises(ValueError, match="collinear"):
        centroid.centroid_quad(collinear, tmax_ul=10.0, tmax_c=0.1)


def test_bending_stiffness_symmetric_rectangle_matches_thin_wall_formula() -> None:
    pts = [(0.15, -3.5), (0.15, 3.5), (0.65, 3.5), (0.65, -3.5)]
    y = 3.7
    t_sp_mm = 6.0
    t_sk_mm = 4.0
    dat_to_c = 0.01
    half_span = WING.half_span_m

    i_xx = bending_stiffness.I_xx(
        points=pts,
        y=y,
        t_sp=t_sp_mm,
        t_sk=t_sk_mm,
        centroid=(0.40, 0.0),
        dat_to_c=dat_to_c,
        stringers=([0], [0]),
        stringer_area=0.0,
        halfspan=half_span,
    )

    c = chord.chord(y)
    h = 7.0 * dat_to_c * c
    w = 0.50 * c
    t_sp = t_sp_mm / 1000.0
    t_sk = t_sk_mm / 1000.0
    expected = 2.0 * (t_sp * h**3 / 12.0) + 2.0 * (t_sk * w * (h / 2.0) ** 2)
    assert i_xx == pytest.approx(expected, rel=1e-12)


def test_bending_stiffness_stringer_step_increases_i_xx() -> None:
    pts = [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8), (0.7, -4.51)]
    dat_to_c = 0.12 / 11.97
    ctr, _ = centroid.centroid_quad(pts, tmax_ul=11.97, tmax_c=0.12)
    half_span = WING.half_span_m
    y = 2.5

    i_no_str = bending_stiffness.I_xx(
        pts, y, 5.0, 4.0, ctr, dat_to_c, ([0], [0]), 400.0, half_span
    )
    i_with_str = bending_stiffness.I_xx(
        pts, y, 5.0, 4.0, ctr, dat_to_c, ([4, 2, 1], [0, 30, 60]), 400.0, half_span
    )

    assert i_with_str > i_no_str


def test_m_x_reproduces_quadratic_moment_exactly() -> None:
    b = np.linspace(0.0, 11.7, 13, dtype=np.float64)
    m = 3.2e5 - 1.7e4 * b + 9.5e2 * b**2
    y_query = 5.31

    val = bending_displacement.M_x(y_query, b, m)

    expected = 3.2e5 - 1.7e4 * y_query + 9.5e2 * y_query**2
    assert val == pytest.approx(expected, rel=1e-10)


def test_uniform_moment_deflection_matches_reference_value() -> None:
    geom = WingboxGeometry(
        points=[(0.0, -10.0), (0.0, 10.0), (1.0, 10.0), (1.0, -10.0)],
        airfoil_tmax_dat=10.0,
        airfoil_tmax_c=0.5,
        safety_factor=1.0,
        spar_thickness=5.0,
        skin_thickness=5.0,
        stringers=([0], [0]),
        stringer_area=0.0,
        vertical_stiffeners_chordwise_pos=[0.0],
        vertical_stiffeners_thickness=[0.0],
    )
    span = 20.0
    e_mod = AL2024_T81.youngs_modulus_pa
    ctr, _ = centroid.centroid_quad(
        geom.points, geom.airfoil_tmax_dat, geom.airfoil_tmax_c
    )
    dat_to_c = geom.airfoil_tmax_c / geom.airfoil_tmax_dat

    def i_xx_fn(y: float) -> float:
        return bending_stiffness.I_xx(
            points=geom.points,
            y=y,
            t_sp=geom.spar_thickness,
            t_sk=geom.skin_thickness,
            centroid=ctr,
            dat_to_c=dat_to_c,
            stringers=geom.stringers,
            stringer_area=geom.stringer_area,
            halfspan=span / 2.0,
        )

    data = np.loadtxt(UNIFORM_MOMENT_PATH, comments="#", dtype=np.float64)
    b_station = data[:, 0]
    m_station = data[:, 1]
    v = np.zeros(b_station.size, dtype=np.float64)
    theta = np.zeros(b_station.size, dtype=np.float64)

    for i in range(b_station.size - 1):
        y0, y1 = float(b_station[i]), float(b_station[i + 1])
        dtheta, _ = spi.quad(
            lambda y: (
                bending_displacement.M_x(y, b_station, m_station * geom.safety_factor)
                / (e_mod * i_xx_fn(y))
            ),
            y0,
            y1,
        )
        theta[i + 1] = theta[i] + dtheta
        dv = 0.5 * (theta[i] + theta[i + 1]) * (y1 - y0)
        v[i + 1] = v[i] - dv

    assert float(v[-1]) == pytest.approx(-0.008329, rel=2e-3)


def test_bending_plot_returns_three_axes_figure() -> None:
    b = np.linspace(0.0, 10.0, 11, dtype=np.float64)
    m = 1.0e5 * (1.0 - b / 10.0) ** 2
    v = -0.05 * (b / 10.0) ** 2

    fig = bending_figures.bending_plot(b, m, lambda y: 5.0e-4 * (1.0 - 0.05 * y), v)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 3
    finally:
        plt.close(fig)


def test_bending_plot_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError, match="same length"):
        bending_figures.bending_plot([0.0, 1.0, 2.0], [10.0, 5.0], lambda _y: 1.0, [0.0, -0.1, -0.2])


def test_bending_plot_too_few_stations_raises() -> None:
    with pytest.raises(ValueError, match="At least two"):
        bending_figures.bending_plot([0.0], [10.0], lambda _y: 1.0, [0.0])
