# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Javier Cortina Galindo
# Created: 2026-12-15
"""Unit tests for wp51.sizing (minimum-mass sizing sweep).

Test wing: S = 50 m^2, AR = 8 (b/2 = 10 m), taper 0.5, root chord 3 m.
Test box: spars at x/c = 0.2 and 0.7, front height 0.10 c, rear height 0.08 c.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from wp51.config import (
    BoxProfile,
    InternalSpar,
    IsotropicMaterial,
    StringerZone,
    WingboxOption,
    WingPlanform,
    WP51Config,
)
from wp51.normal_stress import BendingMomentTable, compute_spanwise_normal_stress
from wp51.section import build_cross_section
from wp51.sizing import (
    GridRange,
    SensitivityConfig,
    SizedDesign,
    SizingConcept,
    SizingConfig,
    SizingConstants,
    SizingProblem,
    TorqueTable,
    WebThickness,
    bays_per_zone,
    build_problem,
    design_mass,
    design_option,
    design_passes,
    load_sizing_config,
    load_wp4_torque_table,
    max_rib_pitch,
    rib_stations,
    select_options,
    size_webs,
    stringer_area,
    sweep_concept,
    torsion_web_flows,
)

CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs/wp51/sizing_sweep.json"
E_PA = 72.4e9
PLATE_D = math.pi**2 * E_PA / (12.0 * (1.0 - 0.33**2))
PLANFORM = WingPlanform(
    area_m2=50.0,
    aspect_ratio=8.0,
    taper=0.5,
    root_chord_m=3.0,
    fuselage_diameter_m=2.0,
    engine_y_m=3.0,
)
PROFILE = BoxProfile(
    front_spar_xc=0.2,
    rear_spar_xc=0.7,
    front_top_z_dat=-5.0,
    front_bot_z_dat=5.0,
    rear_top_z_dat=-5.0,
    rear_bot_z_dat=3.0,
    airfoil_tmax_dat=10.0,
    airfoil_tmax_c=0.1,
)
MATERIAL = IsotropicMaterial(
    name="test",
    density_kgm3=2780.0,
    youngs_modulus_pa=E_PA,
    shear_modulus_pa=27.6e9,
    poissons_ratio=0.33,
    tensile_yield_pa=407.0e6,
    tensile_ultimate_pa=462.0e6,
    compressive_yield_pa=400.0e6,
    shear_ultimate_pa=276.0e6,
)
STRINGERED = SizingConcept(
    name="stringered",
    description="test concept",
    skin_thickness_m=GridRange(0.005, 0.007, 0.001),
    stringer_leg_m=GridRange(0.03, 0.05, 0.01),
    internal_web_xc=(),
    internal_web_thickness_m=None,
    option_stringer_limits=(),
)
MULTI_CELL = replace(STRINGERED, name="multi_cell", internal_web_xc=(0.4,))
SIZING = SizingConfig(
    constants=SizingConstants(5.35, 4.0, 1.0, 1.5, 8.0, 0.002),
    zone_starts_m=(0.0, 3.0),
    max_stringers_per_skin=30,
    stations_per_zone=6,
    web_thickness_m=GridRange(0.002, 0.020, 0.0005),
    concepts=(STRINGERED, MULTI_CELL),
    sensitivity=SensitivityConfig("stringered", (), (), ()),
)


def _bending_table(
    name: str, root_moment: float, root_shear: float
) -> BendingMomentTable:
    """Quadratic moment and linear shear, zero at the tip."""
    y = np.linspace(0.0, 10.0, 41, dtype=np.float64)
    return BendingMomentTable(
        case_name=name,
        n_load_factor=math.copysign(2.0, root_moment),
        y_m=y,
        moment_limit_nm=root_moment * (1.0 - y / 10.0) ** 2,
        shear_limit_n=root_shear * (1.0 - y / 10.0),
    )


def _problem() -> SizingProblem:
    """Test problem with one tip-up and one tip-down case."""
    wingbox = WP51Config(
        schema_version=1,
        safety_factor=1.5,
        planform=PLANFORM,
        material=MATERIAL,
        profile=PROFILE,
        options=(_box_option(()),),
    )
    torque = TorqueTable(
        "T",
        np.array([0.0, 3.0, 3.0, 10.0], dtype=np.float64),
        np.array([-90e3, -70e3, -20e3, 0.0], dtype=np.float64),
    )
    cases = (_bending_table("up", 6.0e5, 1.2e5), _bending_table("down", -3.0e5, -6.0e4))
    return build_problem(wingbox, SIZING, cases, (torque,))


def _box_option(internal: tuple[InternalSpar, ...]) -> WingboxOption:
    """Option with 4 mm skins, 5 mm spars and no stringers."""
    return WingboxOption(
        name="box",
        description="box",
        t_skin_top_m=0.004,
        t_skin_bot_m=0.004,
        t_front_spar_m=0.005,
        t_rear_spar_m=0.005,
        stringer_zones=(StringerZone(0.0, 0),),
        stringer_area_m2=0.0,
        internal_spars=internal,
        include_internal_spars_in_bending=False,
    )


def test_grid_range_values_include_both_ends() -> None:
    values = GridRange(0.002, 0.004, 0.0005).values()

    assert values.shape == (5,)
    assert values.dtype == np.float64
    np.testing.assert_allclose(values, [0.002, 0.0025, 0.003, 0.0035, 0.004])


@pytest.mark.parametrize(
    ("start", "stop", "step"),
    [(0.0, 1.0, 0.5), (2.0, 1.0, 0.5), (1.0, 2.0, 0.3), (1.0, math.nan, 0.5)],
)
def test_grid_range_invalid_raises(start: float, stop: float, step: float) -> None:
    with pytest.raises(ValueError):
        GridRange(start, stop, step)


def test_stringer_area_hand_value() -> None:
    """a = 40 mm, t = 5 mm: A = 40 * 5 + 35 * 5 = 375 mm^2."""
    assert stringer_area(0.040, 8.0) == pytest.approx(375.0e-6)
    with pytest.raises(ValueError, match="leg_m"):
        stringer_area(math.nan, 8.0)
    with pytest.raises(ValueError, match="leg_ratio"):
        stringer_area(0.040, 1.0)


def test_max_rib_pitch_matches_euler_column() -> None:
    """At the returned pitch, pi^2 E I / (A s^2) equals the stress.

    Legs 40 mm, t = 5 mm, about the axis parallel to the skin:
    A = 375 mm^2, S = 4437.5 mm^3, I = (40 * 5^3 + 5 * (40^3 - 5^3)) / 3 - S^2 / A.
    """
    leg, ratio, stress = 0.04, 8.0, 250.0e6
    area = 375.0e-6
    inertia = ((5000.0 + 5.0 * 63875.0) / 3.0 - 4437.5**2 / 375.0) * 1.0e-12

    pitch = max_rib_pitch(stress, leg, ratio, 1.0, E_PA)

    euler = math.pi**2 * E_PA * inertia / (area * pitch**2)
    assert euler == pytest.approx(stress)
    assert max_rib_pitch(stress, leg, ratio, 4.0, E_PA) == pytest.approx(2.0 * pitch)


def test_max_rib_pitch_edge_cases() -> None:
    assert max_rib_pitch(0.0, 0.04, 8.0, 1.0, E_PA) == math.inf
    with pytest.raises(ValueError, match="stress_pa"):
        max_rib_pitch(math.nan, 0.04, 8.0, 1.0, E_PA)


def test_torsion_web_flows_single_cell_is_bredt() -> None:
    """q / T = 1 / (2 A), A = 0.5 (0.30 + 0.24) 1.5 = 0.405 m^2 at the root."""
    geometry = build_cross_section(PLANFORM, PROFILE, _box_option(()), 0.0)

    flows = torsion_web_flows(geometry)

    assert flows.shape == (2,)
    assert flows.dtype == np.float64
    np.testing.assert_allclose(flows, 1.0 / 0.81)


def test_torsion_web_flows_two_cells_equal_twist_and_equilibrium() -> None:
    """The cell flows give T = 1 N m and the same twist rate in both cells."""
    option = _box_option((InternalSpar(xc=0.35, thickness_m=0.003),))
    geo = build_cross_section(PLANFORM, PROFILE, option, 2.0)

    front, middle, rear = torsion_web_flows(geo)

    assert 2.0 * float(geo.cell_areas_m2 @ [front, rear]) == pytest.approx(1.0)
    assert middle == pytest.approx(abs(front - rear))
    webs = geo.spar_heights_m / geo.spar_thicknesses_m
    skins = (geo.cell_top_lengths_m + geo.cell_bot_lengths_m) / 0.004
    twist_1 = front * (webs[0] + skins[0]) + (front - rear) * webs[1]
    twist_2 = rear * (webs[2] + skins[1]) - (front - rear) * webs[1]
    assert twist_1 / geo.cell_areas_m2[0] == pytest.approx(
        twist_2 / geo.cell_areas_m2[1]
    )


def test_torque_table_uses_larger_side_at_jump() -> None:
    table = TorqueTable(
        "T", np.array([0.0, 4.0, 4.0, 8.0]), np.array([-9.0, -5.0, 2.0, 0.0])
    )

    torque = table.abs_torque_at(np.array([2.0, 4.0, 6.0], dtype=np.float64))

    assert torque.dtype == np.float64
    np.testing.assert_allclose(torque, [7.0, 5.0, 1.0])
    with pytest.raises(ValueError, match="outside"):
        table.abs_torque_at(np.array([8.5], dtype=np.float64))


def test_load_wp4_torque_table_round_trip_and_errors(tmp_path: Path) -> None:
    path = tmp_path / "torque.csv"
    header = "# schema: wp41.torque.v1\n# case: X\ny_m,t_prime_nmpm,torque_nm\n"
    path.write_text(header + "0,-3,-12.5\n2.5,-1,-4\n", encoding="utf-8")

    table = load_wp4_torque_table(path, "X")

    np.testing.assert_allclose(table.y_m, [0.0, 2.5])
    np.testing.assert_allclose(table.torque_limit_nm, [-12.5, -4.0])
    path.write_text("y_m,torque\n0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_wp4_torque_table(path, "X")
    with pytest.raises(FileNotFoundError):
        load_wp4_torque_table(tmp_path / "missing.csv", "X")


def test_load_sizing_config_repository_file_and_bad_version(tmp_path: Path) -> None:
    config = load_sizing_config(CONFIG_PATH)

    assert config.constants.k_shear == pytest.approx(5.35)
    assert config.zone_starts_m == (0.0, 4.4, 7.311)
    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raw["schema_version"] = 7
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_sizing_config(bad)
    with pytest.raises(FileNotFoundError):
        load_sizing_config(tmp_path / "missing.json")


def test_build_problem_mesh_and_ultimate_loads() -> None:
    """Zones: 0 to 3 m (engine) and 3 to 10 m."""
    problem = _problem()
    mesh = problem.mesh

    np.testing.assert_allclose(mesh.zone_edges_m, [0.0, 3.0, 10.0])
    assert mesh.zone.tolist() == [0] * 6 + [1] * 6
    assert mesh.y_m.shape == (12,)
    assert problem.moments_limit_nm.shape == (2, 12)
    assert problem.shear_ult_n[0] == pytest.approx(1.5 * 1.2e5)
    at_engine = np.isclose(mesh.y_m, 3.0)
    np.testing.assert_allclose(problem.torque_ult_nm[at_engine], 1.5 * 70e3)
    with pytest.raises(ValueError, match="at least one"):
        build_problem(problem.wingbox, SIZING, (), ())


@pytest.mark.parametrize(
    ("starts", "message"), [((0.0, 4.0), "engine"), ((0.0, 3.0, 10.5), "zone starts")]
)
def test_build_problem_invalid_zones_raise(
    starts: tuple[float, ...], message: str
) -> None:
    sizing = replace(SIZING, zone_starts_m=starts)
    torque = TorqueTable("T", np.array([0.0, 10.0]), np.array([-5.0, 0.0]))

    with pytest.raises(ValueError, match=message):
        build_problem(
            _problem().wingbox, sizing, (_bending_table("up", 6e5, 1e5),), (torque,)
        )


def test_size_webs_is_smallest_gauge_by_hand() -> None:
    """Closed form: t^3 = (q_V + q_T) h^2 / (k_s D), front web governs."""
    problem = _problem()
    c = 3.0 * (1.0 - 0.5 * problem.mesh.y_m / 10.0)
    flow = 1.5 * problem.shear_ult_n / (0.18 * c)
    flow += problem.torque_ult_nm / (2.0 * 0.045 * c**2)
    needed = float(np.max((flow * (0.10 * c) ** 2 / (5.35 * PLATE_D)) ** (1.0 / 3.0)))

    webs = size_webs(problem, STRINGERED, 0.005)

    assert webs is not None
    assert webs.spar_m == pytest.approx(math.ceil(needed / 0.0005) * 0.0005)
    assert webs.internal_m == 0.0


def test_size_webs_sized_internal_web_is_not_heavier_than_fixed() -> None:
    problem = _problem()
    fixed_concept = replace(MULTI_CELL, internal_web_thickness_m=0.004)

    sized = size_webs(problem, MULTI_CELL, 0.005)
    fixed = size_webs(problem, fixed_concept, 0.005)

    assert sized is not None and fixed is not None
    assert fixed.internal_m == pytest.approx(0.004)
    heights = 0.10 + 0.08, 0.10 - 0.02 * 0.4
    area_sized = heights[0] * sized.spar_m + heights[1] * sized.internal_m
    area_fixed = heights[0] * fixed.spar_m + heights[1] * fixed.internal_m
    assert area_sized <= area_fixed + 1.0e-12


def test_size_webs_no_gauge_passes_returns_none() -> None:
    problem = _problem()
    thin = replace(SIZING, web_thickness_m=GridRange(0.0005, 0.001, 0.0005))

    assert size_webs(replace(problem, sizing=thin), STRINGERED, 0.005) is None


def test_rib_stations_column_limited_matches_closed_form() -> None:
    """With stress = C^2 / (1 + y)^2 the pitch is f (1 + y).

    Thus 1 + y grows by the factor 1 + f in each bay. From y = 0 to 6 m, f = 1
    gives ribs at 0, 1, 3, 7 m: three bays. Then 1 + f = 7^(1/3). The margin
    C^2 / (stress s^2) is 1 / f^2 in all bays.
    """
    y = np.linspace(0.0, 6.0, 6001, dtype=np.float64)
    constant = 5.0e3
    stress = (constant / (1.0 + y)) ** 2

    ribs = rib_stations(y, stress, constant)

    assert ribs.dtype == np.float64
    growth = 7.0 ** (1.0 / 3.0)
    np.testing.assert_allclose(ribs, growth ** np.arange(4) - 1.0, atol=1.0e-5)
    margin = (constant / np.diff(ribs)) ** 2 / (constant / (1.0 + ribs[:-1])) ** 2
    np.testing.assert_allclose(margin, 1.0 / (growth - 1.0) ** 2, rtol=1.0e-5)


def test_rib_stations_zero_stress_has_ribs_only_at_zone_ends() -> None:
    y = np.linspace(1.0, 3.5, 6, dtype=np.float64)

    ribs = rib_stations(y, np.zeros(6, dtype=np.float64), 5.0e3)

    np.testing.assert_allclose(ribs, [1.0, 3.5])


def test_rib_stations_stress_goes_to_zero_at_tip_ends_at_tip() -> None:
    """The stress falls from C^2 at y = 0 to zero at y = 1.5 m: two bays.

    The first pitch is f. The second is f / sqrt(1 - f / 1.5), up to y = 1.5 m.
    """
    y = np.array([0.0, 1.5], dtype=np.float64)
    constant = 5.0e3

    ribs = rib_stations(y, np.array([constant**2, 0.0]), constant)

    assert ribs.shape == (3,)
    assert ribs[-1] == 1.5
    factor = ribs[1]
    assert factor / math.sqrt(1.0 - factor / 1.5) == pytest.approx(1.5 - factor)


def test_rib_stations_stress_peak_outboard_limits_all_inboard_bays() -> None:
    """The peak of C^2 at the outboard end gives a pitch of 1 m everywhere."""
    y = np.linspace(0.0, 3.0, 4, dtype=np.float64)
    stress = 25.0e6 * np.array([0.1, 0.1, 0.1, 1.0])

    ribs = rib_stations(y, stress, 5.0e3)

    np.testing.assert_allclose(ribs, [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize(
    ("stress", "constant", "message"),
    [
        (math.nan, 1.0, "stress_pa"),
        (-1.0, 1.0, "stress_pa"),
        (1.0, 0.0, "constant"),
        (1.0, math.nan, "constant"),
    ],
)
def test_rib_stations_invalid_input_raises(
    stress: float, constant: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        rib_stations(np.array([0.0, 1.0]), np.array([1.0, stress]), constant)


def test_bays_per_zone_hand_value() -> None:
    """Zones 0 to 3 m and 3 to 10 m."""
    ribs = (0.0, 1.0, 2.0, 3.0, 6.5, 10.0)

    assert bays_per_zone(_problem().mesh, ribs) == (3, 2)


def test_design_mass_hand_value() -> None:
    """Skins 5 mm, spars 6 mm, 375 mm^2 stringers: 4 to y = 3 m, then 2."""
    problem = _problem()
    option = design_option(
        problem, STRINGERED, 0.005, WebThickness(0.006, 0.0), 0.04, (4, 2)
    )

    mass = design_mass(problem, option, (0.0, 3.0, 10.0))

    both, mean_chord = 2.0 * 2780.0, 2.25
    bottom = math.hypot(0.5, 0.02)
    skins = both * 0.005 * (0.5 + bottom) * mean_chord * 10.0
    chords = np.array([3.0, 2.55, 1.5])
    shares = np.array([0.5, 1.0, 1.0])
    assert mass.skins_kg == pytest.approx(skins)
    assert mass.webs_kg == pytest.approx(both * 0.006 * 0.18 * mean_chord * 10.0)
    assert mass.stringers_kg == pytest.approx(both * 375e-6 * 2 * (4 * 3 + 2 * 7))
    assert mass.ribs_kg == pytest.approx(both * 0.002 * 0.045 * shares @ chords**2)
    assert mass.total_kg == pytest.approx(
        mass.skins_kg + mass.webs_kg + mass.stringers_kg + mass.ribs_kg
    )


@pytest.fixture(scope="module")
def designs() -> tuple[SizedDesign, ...]:
    """All designs of the stringered test concept."""
    return sweep_concept(_problem(), STRINGERED)


def test_sweep_designs_pass_all_cases_and_are_sorted(
    designs: tuple[SizedDesign, ...],
) -> None:
    problem = _problem()

    assert len(designs) > 1
    masses = [design.mass.total_kg for design in designs]
    assert masses == sorted(masses)
    for design in designs:
        assert design_passes(problem, design)
        assert design.stringer_counts[0] >= design.stringer_counts[1]


def test_sweep_stringers_are_minimal(designs: tuple[SizedDesign, ...]) -> None:
    """One stringer less outboard fails."""
    best = designs[0]
    inner, outer = best.stringer_counts

    assert outer > 0
    fewer = replace(best, stringer_counts=(inner, outer - 1))
    assert not design_passes(_problem(), fewer)


def test_sweep_ribs_increase_and_include_zone_borders(
    designs: tuple[SizedDesign, ...],
) -> None:
    for design in designs:
        assert np.all(np.diff(design.rib_y_m) > 0.0)
        assert {0.0, 3.0, 10.0} <= set(design.rib_y_m)


def test_design_passes_wider_root_bay_fails(
    designs: tuple[SizedDesign, ...],
) -> None:
    """Without all ribs between the zone borders, the root columns buckle."""
    best = designs[0]

    assert len(best.rib_y_m) > 3
    assert not design_passes(_problem(), replace(best, rib_y_m=(0.0, 3.0, 10.0)))


def test_sweep_design_passes_with_normal_stress_module(
    designs: tuple[SizedDesign, ...],
) -> None:
    """The spanwise stress runner gives stresses within F_cy and F_ty."""
    problem, best = _problem(), designs[0]
    option = design_option(
        problem,
        STRINGERED,
        best.t_skin_m,
        best.webs,
        best.stringer_leg_m,
        best.stringer_counts,
    )

    for loads in (
        _bending_table("up", 6.0e5, 1.2e5),
        _bending_table("down", -3.0e5, -6.0e4),
    ):
        stress = compute_spanwise_normal_stress(
            PLANFORM, PROFILE, option, loads, safety_factor=1.5
        )
        assert stress.max_tension_pa.max() <= 407.0e6
        assert stress.max_compression_pa.max() <= 400.0e6


def test_design_passes_no_rib_at_zone_border_raises(
    designs: tuple[SizedDesign, ...],
) -> None:
    with pytest.raises(ValueError, match="zone border"):
        design_passes(_problem(), replace(designs[0], rib_y_m=(0.0, 5.0, 10.0)))


def test_select_options_lightest_within_each_limit(
    designs: tuple[SizedDesign, ...],
) -> None:
    fewest = min(max(design.stringer_counts) for design in designs)

    limited, free = select_options(designs, (fewest, 30))

    assert free is designs[0]
    assert max(limited.stringer_counts) == fewest
    lighter = designs[: designs.index(limited)]
    assert all(max(design.stringer_counts) > fewest for design in lighter)
    with pytest.raises(ValueError, match="at most"):
        select_options(designs, (fewest - 1,))


def test_sweep_infeasible_returns_empty() -> None:
    """Thin skins without stringers cannot pass skin buckling."""
    bare = replace(STRINGERED, stringer_leg_m=None)

    assert sweep_concept(_problem(), bare) == ()
