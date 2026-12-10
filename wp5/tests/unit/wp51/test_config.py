# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""Unit tests for wp51.config loading and validation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from wp51.config import (
    BoxProfile,
    InternalSpar,
    IsotropicMaterial,
    StringerZone,
    WingboxOption,
    WingPlanform,
    WP51Config,
    load_config,
)

CONFIG_PATH = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "wp51"
    / "wingbox_options.json"
)


def test_load_config_versioned_json_loads_three_options() -> None:
    cfg = load_config(CONFIG_PATH)

    assert cfg.schema_version == 1
    assert cfg.safety_factor == pytest.approx(1.5)
    assert cfg.material.name == "AL2024-T81"
    assert [opt.name for opt in cfg.options] == [
        "option_1",
        "option_2",
        "option_3",
    ]
    assert cfg.planform.half_span_m == pytest.approx(
        math.sqrt(62.52 * 9.5) / 2.0, rel=1.0e-12
    )
    assert cfg.option_by_name("option_3").include_internal_spars_in_bending is False


def test_wing_planform_chord_at_interior_station_matches_linear_taper() -> None:
    planform = WingPlanform(
        area_m2=53.7,
        aspect_ratio=8.3,
        taper=0.37,
        root_chord_m=3.41,
        fuselage_diameter_m=2.84,
        engine_y_m=3.91,
    )
    y_test = 0.43 * planform.half_span_m

    c_test = planform.chord_at(y_test)

    expected = 3.41 * (1.0 - (1.0 - 0.37) * 0.43)
    assert c_test == pytest.approx(expected, rel=1.0e-12)
    assert planform.chord_at(0.0) == pytest.approx(3.41, rel=1.0e-12)
    assert planform.chord_at(planform.half_span_m) == pytest.approx(
        3.41 * 0.37, rel=1.0e-12
    )


def test_wing_planform_chord_at_nan_or_out_of_range_raises() -> None:
    cfg = load_config(CONFIG_PATH)

    with pytest.raises(ValueError, match="y_m must be in"):
        cfg.planform.chord_at(math.nan)
    with pytest.raises(ValueError, match="y_m must be in"):
        cfg.planform.chord_at(-0.01)
    with pytest.raises(ValueError, match="y_m must be in"):
        cfg.planform.chord_at(cfg.planform.half_span_m + 0.01)


def test_box_profile_interpolation_at_interior_xc_is_linear() -> None:
    profile = BoxProfile(
        front_spar_xc=0.17,
        rear_spar_xc=0.69,
        front_top_z_dat=-5.7,
        front_bot_z_dat=4.9,
        rear_top_z_dat=-3.8,
        rear_bot_z_dat=2.3,
        airfoil_tmax_dat=11.3,
        airfoil_tmax_c=0.131,
    )
    xc = 0.41
    xi = (0.41 - 0.17) / (0.69 - 0.17)
    scale = 0.131 / 11.3

    z_top = profile.z_top_norm_at(xc)
    z_bot = profile.z_bot_norm_at(xc)

    assert z_top == pytest.approx((-5.7 + xi * (-3.8 + 5.7)) * scale, rel=1.0e-12)
    assert z_bot == pytest.approx((4.9 + xi * (2.3 - 4.9)) * scale, rel=1.0e-12)


def test_option_validation_rejects_bad_zones_and_nan() -> None:
    with pytest.raises(ValueError, match="first stringer zone"):
        WingboxOption(
            name="bad_start",
            description="starts late",
            t_skin_top_m=0.002,
            t_skin_bot_m=0.002,
            t_front_spar_m=0.002,
            t_rear_spar_m=0.002,
            stringer_zones=(StringerZone(eta_start=0.2, count_per_skin=4),),
            stringer_area_m2=3.0e-4,
            internal_spars=(),
            include_internal_spars_in_bending=False,
        )

    with pytest.raises(ValueError, match="strictly increasing"):
        WingboxOption(
            name="bad_order",
            description="unsorted zones",
            t_skin_top_m=0.002,
            t_skin_bot_m=0.002,
            t_front_spar_m=0.002,
            t_rear_spar_m=0.002,
            stringer_zones=(
                StringerZone(eta_start=0.0, count_per_skin=8),
                StringerZone(eta_start=0.6, count_per_skin=4),
                StringerZone(eta_start=0.4, count_per_skin=2),
            ),
            stringer_area_m2=3.0e-4,
            internal_spars=(),
            include_internal_spars_in_bending=False,
        )

    with pytest.raises(ValueError, match="t_skin_top_m"):
        WingboxOption(
            name="nan_skin",
            description="nan thickness",
            t_skin_top_m=math.nan,
            t_skin_bot_m=0.002,
            t_front_spar_m=0.002,
            t_rear_spar_m=0.002,
            stringer_zones=(StringerZone(eta_start=0.0, count_per_skin=0),),
            stringer_area_m2=0.0,
            internal_spars=(),
            include_internal_spars_in_bending=False,
        )


def test_config_rejects_internal_spar_outside_box() -> None:
    cfg = load_config(CONFIG_PATH)
    bad_opt = WingboxOption(
        name="bad_spar",
        description="internal spar aft of rear spar",
        t_skin_top_m=0.002,
        t_skin_bot_m=0.002,
        t_front_spar_m=0.002,
        t_rear_spar_m=0.002,
        stringer_zones=(StringerZone(eta_start=0.0, count_per_skin=0),),
        stringer_area_m2=0.0,
        internal_spars=(InternalSpar(xc=0.75, thickness_m=0.001),),
        include_internal_spars_in_bending=False,
    )

    with pytest.raises(ValueError, match="must lie strictly between"):
        WP51Config(
            schema_version=1,
            safety_factor=1.5,
            planform=cfg.planform,
            material=cfg.material,
            profile=cfg.profile,
            options=(bad_opt,),
        )


def test_material_rejects_invalid_poissons_ratio() -> None:
    with pytest.raises(ValueError, match="poissons_ratio"):
        IsotropicMaterial(
            name="bad",
            density_kgm3=2780.0,
            youngs_modulus_pa=72.4e9,
            shear_modulus_pa=27.6e9,
            poissons_ratio=0.55,
            tensile_yield_pa=407.0e6,
            tensile_ultimate_pa=462.0e6,
            compressive_yield_pa=400.0e6,
            shear_ultimate_pa=276.0e6,
        )


def test_load_config_missing_file_and_unknown_option_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.json")

    cfg = load_config(CONFIG_PATH)
    with pytest.raises(KeyError, match="Unknown wingbox option"):
        cfg.option_by_name("option_99")
