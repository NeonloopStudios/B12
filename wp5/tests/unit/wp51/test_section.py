# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""Unit tests for wp51.section geometry and bending section properties."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wp51.config import (
    BoxProfile,
    InternalSpar,
    StringerZone,
    WingboxOption,
    WingPlanform,
    load_config,
)
from wp51.section import (
    build_cross_section,
    compute_bending_properties,
    drop_off_stations_m,
    section_properties_at,
    stringer_count_at_eta,
)

CONFIG_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "wp51"
    / "wingbox_options.json"
)


def _asymmetric_test_fixture() -> tuple[WingPlanform, BoxProfile, WingboxOption]:
    """Build a non-trivial asymmetric multi-cell box for analytical checks."""
    planform = WingPlanform(
        area_m2=49.3,
        aspect_ratio=7.7,
        taper=0.43,
        root_chord_m=3.17,
        fuselage_diameter_m=2.6,
        engine_y_m=3.7,
    )
    # Use dat_to_c = 1.0 so dat values equal chord fractions directly.
    profile = BoxProfile(
        front_spar_xc=0.18,
        rear_spar_xc=0.73,
        front_top_z_dat=-0.062,
        front_bot_z_dat=0.049,
        rear_top_z_dat=-0.037,
        rear_bot_z_dat=0.025,
        airfoil_tmax_dat=1.0,
        airfoil_tmax_c=1.0,
    )
    option = WingboxOption(
        name="asym_3cell",
        description="Asymmetric test wingbox",
        t_skin_top_m=0.0027,
        t_skin_bot_m=0.0033,
        t_front_spar_m=0.0041,
        t_rear_spar_m=0.0023,
        stringer_zones=(
            StringerZone(eta_start=0.0, count_per_skin=5),
            StringerZone(eta_start=0.35, count_per_skin=3),
            StringerZone(eta_start=0.70, count_per_skin=1),
        ),
        stringer_area_m2=3.7e-4,
        internal_spars=(
            InternalSpar(xc=0.33, thickness_m=0.0014),
            InternalSpar(xc=0.58, thickness_m=0.0019),
        ),
        include_internal_spars_in_bending=False,
    )
    return planform, profile, option


def test_stringer_count_at_eta_left_and_right_limits_at_step() -> None:
    zones = (
        StringerZone(eta_start=0.0, count_per_skin=10),
        StringerZone(eta_start=0.4, count_per_skin=6),
        StringerZone(eta_start=0.6, count_per_skin=2),
    )

    assert stringer_count_at_eta(zones, 0.0, side="left") == 10
    assert stringer_count_at_eta(zones, 0.0, side="right") == 10
    assert stringer_count_at_eta(zones, 0.4, side="left") == 10
    assert stringer_count_at_eta(zones, 0.4, side="right") == 6
    assert stringer_count_at_eta(zones, 0.6, side="left") == 6
    assert stringer_count_at_eta(zones, 0.6, side="right") == 2
    assert stringer_count_at_eta(zones, 1.0, side="right") == 2


def test_build_cross_section_asymmetric_multicell_matches_hand_geometry() -> None:
    planform, profile, option = _asymmetric_test_fixture()
    y_test = 0.27 * planform.half_span_m
    c = planform.chord_at(y_test)

    geom = build_cross_section(planform, profile, option, y_test)

    assert geom.n_cells == 3
    assert geom.spar_x_m.shape == (4,)
    assert geom.spar_x_m.dtype == np.float64
    assert geom.cell_areas_m2.shape == (3,)
    assert geom.cell_areas_m2.dtype == np.float64
    assert geom.top_stringer_x_m.shape == (5,)
    assert geom.top_stringer_z_m.dtype == np.float64

    # Independent enclosed trapezoid area: 0.5 * (h_front + h_rear) * width.
    h_front = (0.049 - (-0.062)) * c
    h_rear = (0.025 - (-0.037)) * c
    width = (0.73 - 0.18) * c
    expected_total_area = 0.5 * (h_front + h_rear) * width
    assert geom.total_enclosed_area_m2 == pytest.approx(
        expected_total_area, rel=1.0e-12
    )
    assert float(np.sum(geom.cell_top_lengths_m)) == pytest.approx(
        geom.top_skin_length_m, rel=1.0e-12
    )
    assert float(np.sum(geom.cell_bot_lengths_m)) == pytest.approx(
        geom.bot_skin_length_m, rel=1.0e-12
    )
    # Panel widths along top skin sum to total inclined skin length.
    assert float(np.sum(geom.top_panel_widths_m)) == pytest.approx(
        geom.top_skin_length_m, rel=1.0e-12
    )
    assert float(np.sum(geom.bot_panel_widths_m)) == pytest.approx(
        geom.bot_skin_length_m, rel=1.0e-12
    )
    # 5 interior stringers + 2 internal spars (all distinct x) -> 8 panels.
    assert geom.top_panel_widths_m.shape == (8,)


def test_compute_bending_properties_asymmetric_box_matches_independent_formula() -> None:
    planform, profile, option = _asymmetric_test_fixture()
    y_test = 0.27 * planform.half_span_m
    c = planform.chord_at(y_test)
    geom = build_cross_section(planform, profile, option, y_test)

    props = compute_bending_properties(geom, include_internal_spars=False)

    # Independent hand calculation of area-weighted z_c and I_xx.
    x_f, x_r = 0.18 * c, 0.73 * c
    zt_f, zb_f = -0.062 * c, 0.049 * c
    zt_r, zb_r = -0.037 * c, 0.025 * c
    hf, hr = zb_f - zt_f, zb_r - zt_r
    l_top = math.hypot(x_r - x_f, zt_r - zt_f)
    l_bot = math.hypot(x_r - x_f, zb_r - zb_f)

    walls = [
        (option.t_front_spar_m * hf, x_f, 0.5 * (zt_f + zb_f), hf),
        (option.t_rear_spar_m * hr, x_r, 0.5 * (zt_r + zb_r), hr),
        (
            option.t_skin_top_m * l_top,
            0.5 * (x_f + x_r),
            0.5 * (zt_f + zt_r),
            abs(zt_r - zt_f),
        ),
        (
            option.t_skin_bot_m * l_bot,
            0.5 * (x_f + x_r),
            0.5 * (zb_f + zb_r),
            abs(zb_r - zb_f),
        ),
    ]
    st_fracs = [k / 6.0 for k in range(1, 6)]
    st_pts = [
        (x_f + f * (x_r - x_f), zt_f + f * (zt_r - zt_f)) for f in st_fracs
    ] + [
        (x_f + f * (x_r - x_f), zb_f + f * (zb_r - zb_f)) for f in st_fracs
    ]
    a_tot = sum(a for a, _, _, _ in walls) + len(st_pts) * option.stringer_area_m2
    x_c = (
        sum(a * x for a, x, _, _ in walls)
        + sum(x * option.stringer_area_m2 for x, _ in st_pts)
    ) / a_tot
    z_c = (
        sum(a * z for a, _, z, _ in walls)
        + sum(z * option.stringer_area_m2 for _, z in st_pts)
    ) / a_tot
    i_xx = sum(
        a * (dz * dz / 12.0 + (z - z_c) ** 2) for a, _, z, dz in walls
    ) + sum(option.stringer_area_m2 * (z - z_c) ** 2 for _, z in st_pts)

    assert props.total_area_m2 == pytest.approx(a_tot, rel=1.0e-12)
    assert props.x_c_m == pytest.approx(x_c, rel=1.0e-12)
    assert props.z_c_m == pytest.approx(z_c, rel=1.0e-12)
    assert props.i_xx_m4 == pytest.approx(i_xx, rel=1.0e-12)
    # First moment of area about the structural neutral axis must vanish.
    first_moment = sum(a * (z - props.z_c_m) for a, _, z, _ in walls) + sum(
        option.stringer_area_m2 * (z - props.z_c_m) for _, z in st_pts
    )
    assert first_moment == pytest.approx(0.0, abs=1.0e-15)


def test_option2_and_option3_have_identical_bending_properties_under_wp4_assumption() -> (
    None
):
    cfg = load_config(CONFIG_PATH)
    opt2 = cfg.option_by_name("option_2")
    opt3 = cfg.option_by_name("option_3")
    y_test = 3.1

    p2 = section_properties_at(cfg.planform, cfg.profile, opt2, y_test)
    p3 = section_properties_at(cfg.planform, cfg.profile, opt3, y_test)
    p3_with_webs = compute_bending_properties(
        p3.geometry, include_internal_spars=True
    )

    assert p2.i_xx_m4 == pytest.approx(p3.i_xx_m4, rel=1.0e-12)
    assert p2.z_c_m == pytest.approx(p3.z_c_m, rel=1.0e-12)
    assert p3.geometry.n_cells == 3
    assert p2.geometry.n_cells == 1
    assert p3_with_webs.i_xx_m4 > p3.i_xx_m4


def test_drop_off_stations_reduce_ixx_and_shift_centroid() -> None:
    cfg = load_config(CONFIG_PATH)
    opt1 = cfg.option_by_name("option_1")
    opt2 = cfg.option_by_name("option_2")

    assert drop_off_stations_m(cfg.planform, opt1) == ()
    drops = drop_off_stations_m(cfg.planform, opt2)
    assert len(drops) == 2
    assert drops[0] == pytest.approx(0.4 * cfg.planform.half_span_m, rel=1.0e-12)
    assert drops[1] == pytest.approx(0.6 * cfg.planform.half_span_m, rel=1.0e-12)

    inboard = section_properties_at(
        cfg.planform, cfg.profile, opt2, drops[0], side="left"
    )
    outboard = section_properties_at(
        cfg.planform, cfg.profile, opt2, drops[0], side="right"
    )

    assert inboard.geometry.stringer_count_per_skin == 10
    assert outboard.geometry.stringer_count_per_skin == 6
    assert outboard.i_xx_m4 < inboard.i_xx_m4
    assert outboard.z_c_m != inboard.z_c_m


def test_option1_zero_stringers_has_empty_stringer_arrays() -> None:
    cfg = load_config(CONFIG_PATH)
    opt1 = cfg.option_by_name("option_1")

    geom = build_cross_section(cfg.planform, cfg.profile, opt1, 2.3)

    assert geom.stringer_count_per_skin == 0
    assert geom.top_stringer_x_m.shape == (0,)
    assert geom.top_stringer_z_m.dtype == np.float64
    assert geom.top_panel_widths_m.shape == (1,)
    assert geom.top_panel_widths_m[0] == pytest.approx(
        geom.top_skin_length_m, rel=1.0e-12
    )
