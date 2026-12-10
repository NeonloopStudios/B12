# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""Unit tests for wp51.normal_stress loading, stress math, and spanwise sweeps."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from wp51.config import (
    BoxProfile,
    StringerZone,
    WingboxOption,
    WingPlanform,
    load_config,
)
from wp51.normal_stress import (
    BendingMomentTable,
    compute_spanwise_normal_stress,
    load_wp4_bending_table,
    section_normal_stress,
)
from wp51.section import drop_off_stations_m, section_properties_at

REPO_ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = REPO_ROOT / "wp5" / "configs" / "wp51" / "wingbox_options.json"
WP4_BENDING_DIR = REPO_ROOT / "wp4" / "out" / "wp41" / "bending"


def test_section_normal_stress_satisfies_exact_force_and_moment_equilibrium() -> None:
    planform = WingPlanform(
        area_m2=53.1,
        aspect_ratio=8.7,
        taper=0.39,
        root_chord_m=3.37,
        fuselage_diameter_m=2.7,
        engine_y_m=3.8,
    )
    profile = BoxProfile(
        front_spar_xc=0.19,
        rear_spar_xc=0.72,
        front_top_z_dat=-0.061,
        front_bot_z_dat=0.052,
        rear_top_z_dat=-0.039,
        rear_bot_z_dat=0.027,
        airfoil_tmax_dat=1.0,
        airfoil_tmax_c=1.0,
    )
    option = WingboxOption(
        name="asym_check",
        description="Asymmetric equilibrium check",
        t_skin_top_m=0.0029,
        t_skin_bot_m=0.0021,
        t_front_spar_m=0.0037,
        t_rear_spar_m=0.0023,
        stringer_zones=(StringerZone(eta_start=0.0, count_per_skin=7),),
        stringer_area_m2=3.4e-4,
        internal_spars=(),
        include_internal_spars_in_bending=False,
    )
    y_test = 2.45
    m_limit = 743_200.0
    sf = 1.5
    props = section_properties_at(planform, profile, option, y_test)

    sec = section_normal_stress(
        props, m_limit, safety_factor=sf, case_name="EQ-1"
    )

    assert sec.spar_top_stress_pa.shape == (2,)
    assert sec.spar_top_stress_pa.dtype == np.float64
    assert sec.top_stringer_stress_pa.shape == (7,)
    assert sec.bot_stringer_stress_pa.dtype == np.float64

    # Under positive tip-up moment (+z down), top is compressed (<0), bottom tension (>0).
    assert np.all(sec.spar_top_stress_pa < 0.0)
    assert np.all(sec.spar_bot_stress_pa > 0.0)
    assert abs(sec.spar_top_stress_pa[0]) > abs(sec.spar_top_stress_pa[-1])

    # Exact integral of sigma_y dA == 0 and sigma_y (z - z_c) dA == M_ult.
    geom = props.geometry
    z_c = props.z_c_m
    wall_segments = [
        (
            geom.t_skin_top_m * geom.top_skin_length_m,
            float(geom.spar_z_top_m[0]),
            float(geom.spar_z_top_m[-1]),
        ),
        (
            geom.t_skin_bot_m * geom.bot_skin_length_m,
            float(geom.spar_z_bot_m[0]),
            float(geom.spar_z_bot_m[-1]),
        ),
        (
            float(geom.spar_thicknesses_m[0] * geom.spar_heights_m[0]),
            float(geom.spar_z_top_m[0]),
            float(geom.spar_z_bot_m[0]),
        ),
        (
            float(geom.spar_thicknesses_m[-1] * geom.spar_heights_m[-1]),
            float(geom.spar_z_top_m[-1]),
            float(geom.spar_z_bot_m[-1]),
        ),
    ]
    axial_force = 0.0
    moment_internal = 0.0
    for area, z1, z2 in wall_segments:
        s1 = sec.moment_ult_nm * (z1 - z_c) / props.i_xx_m4
        s2 = sec.moment_ult_nm * (z2 - z_c) / props.i_xx_m4
        axial_force += area * 0.5 * (s1 + s2)
        # Exact Simpson/analytical integral of linear sigma(z) * (z - z_c) on segment.
        dz = z2 - z1
        z_mid = 0.5 * (z1 + z2)
        moment_internal += (
            area
            * (sec.moment_ult_nm / props.i_xx_m4)
            * ((z_mid - z_c) ** 2 + dz * dz / 12.0)
        )

    st_all_z = np.concatenate((geom.top_stringer_z_m, geom.bot_stringer_z_m))
    st_all_s = np.concatenate(
        (sec.top_stringer_stress_pa, sec.bot_stringer_stress_pa)
    )
    axial_force += float(np.sum(st_all_s)) * geom.stringer_area_m2
    moment_internal += (
        float(np.sum(st_all_s * (st_all_z - z_c))) * geom.stringer_area_m2
    )

    assert axial_force == pytest.approx(0.0, abs=1.0e-7)
    assert moment_internal == pytest.approx(sf * m_limit, rel=1.0e-12)


def test_negative_moment_flips_compression_to_bottom_skin() -> None:
    cfg = load_config(CONFIG_PATH)
    opt2 = cfg.option_by_name("option_2")
    props = section_properties_at(cfg.planform, cfg.profile, opt2, 2.0)

    sec = section_normal_stress(
        props, -410_000.0, safety_factor=1.5, case_name="BC-2"
    )

    assert np.all(sec.spar_top_stress_pa > 0.0)
    assert np.all(sec.spar_bot_stress_pa < 0.0)
    assert sec.top_skin_max_comp_pa == 0.0
    assert sec.bot_skin_max_comp_pa > 0.0
    assert sec.max_compression_pa == pytest.approx(
        sec.bot_skin_max_comp_pa, rel=1.0e-12
    )


def test_spanwise_normal_stress_captures_step_jump_at_stringer_drop_offs() -> None:
    cfg = load_config(CONFIG_PATH)
    opt2 = cfg.option_by_name("option_2")
    loads = load_wp4_bending_table(WP4_BENDING_DIR / "worst_positive.txt", "BC-1")
    drops = drop_off_stations_m(cfg.planform, opt2)

    res = compute_spanwise_normal_stress(
        cfg.planform,
        cfg.profile,
        opt2,
        loads,
        safety_factor=cfg.safety_factor,
    )

    assert res.y_m.dtype == np.float64
    assert res.stringer_count.dtype == np.int64
    assert res.max_compression_pa.shape == res.y_m.shape
    assert res.max_tension_pa.shape == res.y_m.shape

    # At both drop-offs, outboard ("right") stress must strictly jump above inboard ("left").
    for y_drop in drops:
        matches = [
            idx for idx, y in enumerate(res.y_m) if abs(float(y) - y_drop) <= 1.0e-6
        ]
        assert len(matches) == 2
        i_left, i_right = matches
        assert res.sides[i_left] == "left"
        assert res.sides[i_right] == "right"
        assert res.stringer_count[i_right] < res.stringer_count[i_left]
        assert res.max_compression_pa[i_right] > res.max_compression_pa[i_left]
        assert res.max_tension_pa[i_right] > res.max_tension_pa[i_left]


def test_load_wp4_bending_table_parses_real_bc1_and_bc2_files() -> None:
    bc1 = load_wp4_bending_table(WP4_BENDING_DIR / "worst_positive.txt", "BC-1")
    bc2 = load_wp4_bending_table(WP4_BENDING_DIR / "worst_negative.txt", "BC-2")

    assert bc1.n_load_factor == pytest.approx(2.5)
    assert bc2.n_load_factor == pytest.approx(-1.0)
    assert bc1.y_m.dtype == np.float64
    assert bc1.moment_limit_nm[0] == pytest.approx(1_279_890.68, abs=1.0)
    assert bc2.moment_limit_nm[0] == pytest.approx(-536_311.15, abs=1.0)


def test_spanwise_to_csv_and_validation_errors(tmp_path: Path) -> None:
    cfg = load_config(CONFIG_PATH)
    opt1 = cfg.option_by_name("option_1")
    loads = BendingMomentTable(
        case_name="SYN",
        n_load_factor=2.5,
        y_m=np.array([0.0, 5.0, cfg.planform.half_span_m], dtype=np.float64),
        moment_limit_nm=np.array([9.0e5, 3.0e5, 0.0], dtype=np.float64),
        shear_limit_n=np.array([1.8e5, 8.0e4, 0.0], dtype=np.float64),
    )

    res = compute_spanwise_normal_stress(
        cfg.planform, cfg.profile, opt1, loads, safety_factor=1.5
    )
    csv_path = tmp_path / "syn.csv"
    res.to_csv(csv_path)

    content = csv_path.read_text(encoding="utf-8")
    assert "# schema: wp51.normal_stress.v1" in content
    assert "max_compression_pa" in content

    props = section_properties_at(cfg.planform, cfg.profile, opt1, 1.0)
    with pytest.raises(ValueError, match="moment_limit_nm"):
        section_normal_stress(props, math.nan, safety_factor=1.5, case_name="BAD")
    with pytest.raises(ValueError, match="safety_factor"):
        section_normal_stress(props, 1.0e5, safety_factor=0.0, case_name="BAD")
    with pytest.raises(FileNotFoundError):
        load_wp4_bending_table(tmp_path / "missing.txt", "NONE")
