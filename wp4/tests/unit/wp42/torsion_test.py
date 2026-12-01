"""Independent structural verification suite for ``src/wp42/torsional_displacement.py``.

Derived strictly from first-principles Bredt-Batho thin-walled multi-cell torsion
theory and spanwise elastic-axis kinematics without referencing implementation code.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pytest

from wp42.torsional_displacement import (
    compute_J_distribution,
    compute_twist,
    dtheta_dy,
    load_torque_csv,
    multicell_geometry,
)


# ---------------------------------------------------------------------------
# Independent First-Principles Reference Helpers
# ---------------------------------------------------------------------------


def _independent_bredt_batho_solver(
    x_spars: list[float],
    z_ft: float,
    z_fb: float,
    z_rt: float,
    z_rb: float,
    t_spars: list[float],
    t_top: list[float],
    t_bot: list[float],
    sweep_ea_rad: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve Bredt-Batho multi-cell torsion independently at c = 1.0 m, T = 1.0 N*m.

    Enforces:
      1. Rate-of-twist compatibility across all cells:
         (1 / (2 * A_i)) * oint_i (q_net / t) ds = dtheta / ds_ea   (for G = 1 Pa)
      2. Global torque equilibrium:
         sum_i (2 * A_i * q_i) = 1.0 N*m
    """
    n_spars = len(x_spars)
    n_cells = n_spars - 1
    cos_sw = math.cos(sweep_ea_rad)

    x_front = x_spars[0]
    x_rear = x_spars[-1]
    chord_box = x_rear - x_front

    # Linearly interpolate top/bottom z-coordinates and vertical spar heights
    z_top = np.array(
        [z_ft + ((x - x_front) / chord_box) * (z_rt - z_ft) for x in x_spars],
        dtype=float,
    )
    z_bot = np.array(
        [z_fb + ((x - x_front) / chord_box) * (z_rb - z_fb) for x in x_spars],
        dtype=float,
    )
    h = z_bot - z_top

    # Projected horizontal cell widths perpendicular to the swept elastic axis
    w_perp = np.array(
        [(x_spars[i + 1] - x_spars[i]) * cos_sw for i in range(n_cells)],
        dtype=float,
    )

    # Trapezoidal cell areas in the section perpendicular to the elastic axis
    areas = 0.5 * (h[:-1] + h[1:]) * w_perp

    # Inclined skin segment lengths in the section perpendicular to the elastic axis
    s_top = np.hypot(w_perp, np.diff(z_top))
    s_bot = np.hypot(w_perp, np.diff(z_bot))

    # Assemble (n_cells + 1) x (n_cells + 1) linear system for [q_0..q_{N-1}, phi]
    # where phi = G * (dtheta / ds_ea) = 1 / J_perp
    mat = np.zeros((n_cells + 1, n_cells + 1), dtype=float)
    rhs = np.zeros(n_cells + 1, dtype=float)

    for i in range(n_cells):
        # Total contour flexibility oint_i (ds / t) around cell i
        mat[i, i] = (
            s_top[i] / t_top[i]
            + s_bot[i] / t_bot[i]
            + h[i] / t_spars[i]
            + h[i + 1] / t_spars[i + 1]
        )
        # Coupling across shared interior webs (net shear flow = q_i - q_adj)
        if i > 0:
            mat[i, i - 1] = -h[i] / t_spars[i]
        if i < n_cells - 1:
            mat[i, i + 1] = -h[i + 1] / t_spars[i + 1]

        # Twist compatibility: sum_j delta_ij * q_j - 2 * A_i * phi = 0
        mat[i, n_cells] = -2.0 * areas[i]

    # Global torque equilibrium: sum_i (2 * A_i * q_i) = 1.0
    mat[n_cells, :n_cells] = 2.0 * areas
    rhs[n_cells] = 1.0

    sol = np.linalg.solve(mat, rhs)
    q_unit = sol[:n_cells]
    phi = float(sol[n_cells])
    J_norm = 1.0 / phi
    return J_norm, q_unit, areas


def _cell_twist_rates_unit_G(
    x_spars: list[float],
    z_ft: float,
    z_fb: float,
    z_rt: float,
    z_rb: float,
    t_spars: list[float],
    t_top: list[float],
    t_bot: list[float],
    q_cells: np.ndarray,
    sweep_ea_rad: float = 0.0,
) -> np.ndarray:
    """Compute (G * dtheta/ds_ea)_i independently for each individual cell i."""
    n_cells = len(x_spars) - 1
    cos_sw = math.cos(sweep_ea_rad)
    x_front, x_rear = x_spars[0], x_spars[-1]
    span_box = x_rear - x_front

    z_top = np.array(
        [z_ft + ((x - x_front) / span_box) * (z_rt - z_ft) for x in x_spars],
        dtype=float,
    )
    z_bot = np.array(
        [z_fb + ((x - x_front) / span_box) * (z_rb - z_fb) for x in x_spars],
        dtype=float,
    )
    h = z_bot - z_top
    w_perp = np.array(
        [(x_spars[i + 1] - x_spars[i]) * cos_sw for i in range(n_cells)],
        dtype=float,
    )
    areas = 0.5 * (h[:-1] + h[1:]) * w_perp
    s_top = np.hypot(w_perp, np.diff(z_top))
    s_bot = np.hypot(w_perp, np.diff(z_bot))

    rates = np.zeros(n_cells, dtype=float)
    for i in range(n_cells):
        q_left_web = q_cells[i] - (q_cells[i - 1] if i > 0 else 0.0)
        q_right_web = q_cells[i] - (q_cells[i + 1] if i < n_cells - 1 else 0.0)
        line_integral = (
            q_cells[i] * (s_top[i] / t_top[i])
            + q_cells[i] * (s_bot[i] / t_bot[i])
            + q_left_web * (h[i] / t_spars[i])
            + q_right_web * (h[i + 1] / t_spars[i + 1])
        )
        rates[i] = line_integral / (2.0 * areas[i])
    return rates


# ---------------------------------------------------------------------------
# 1. Single-Cell Analytical Benchmark
# ---------------------------------------------------------------------------


def test_single_cell_rectangular_analytical_benchmark() -> None:
    """Verify 1-cell rectangular box against J = 4*A^2 / oint(ds/t) and q = 1/(2A)."""
    x_spars = [0.2, 0.7]
    z_top = -0.05
    z_bot = 0.05
    t = 0.005

    J_norm, q_unit_norm, cell_areas_norm = multicell_geometry(
        x_spars_norm=x_spars,
        z_front_top_norm=z_top,
        z_front_bot_norm=z_bot,
        z_rear_top_norm=z_top,
        z_rear_bot_norm=z_bot,
        t_spars=[t, t],
        t_top=t,
        t_bot=t,
        sweep_ea_rad=0.0,
    )

    width = 0.7 - 0.2  # 0.5 m
    height = 0.05 - (-0.05)  # 0.1 m
    expected_area = width * height  # 0.05 m^2
    perimeter = 2.0 * (width + height)  # 1.2 m
    oint_ds_over_t = perimeter / t  # 240.0
    expected_J = (4.0 * expected_area**2) / oint_ds_over_t  # 1 / 24000 m^4
    expected_q = 1.0 / (2.0 * expected_area)  # 10.0 N/m

    assert cell_areas_norm.shape == (1,), (
        f"Expected cell_areas_norm shape (1,), got {cell_areas_norm.shape}."
    )
    assert q_unit_norm.shape == (1,), (
        f"Expected q_unit_norm shape (1,), got {q_unit_norm.shape}."
    )
    assert cell_areas_norm[0] == pytest.approx(expected_area, rel=1e-12), (
        f"Enclosed cell area violation: expected {expected_area} m^2, "
        f"got {cell_areas_norm[0]} m^2."
    )
    assert J_norm == pytest.approx(expected_J, rel=1e-12), (
        f"Bredt-Batho single-cell J = 4*A^2 / oint(ds/t) violated: "
        f"expected {expected_J:.12e} m^4, got {J_norm:.12e} m^4."
    )
    assert q_unit_norm[0] == pytest.approx(expected_q, rel=1e-12), (
        f"Bredt-Batho single-cell shear flow q = T/(2A) violated: "
        f"expected {expected_q} N/m, got {q_unit_norm[0]} N/m."
    )


# ---------------------------------------------------------------------------
# 2. Asymmetric Trapezoidal 1-Cell Box
# ---------------------------------------------------------------------------


def test_asymmetric_trapezoidal_single_cell_box() -> None:
    """Verify inclined skins, unequal spar heights, and distinct wall thicknesses."""
    x_spars = [0.15, 0.65]
    z_ft, z_fb = -0.08, 0.06  # h_front = 0.14 m
    z_rt, z_rb = -0.03, 0.04  # h_rear  = 0.07 m
    t_front, t_rear = 0.006, 0.004
    t_top, t_bot = 0.003, 0.0025

    J_norm, q_unit_norm, cell_areas_norm = multicell_geometry(
        x_spars_norm=x_spars,
        z_front_top_norm=z_ft,
        z_front_bot_norm=z_fb,
        z_rear_top_norm=z_rt,
        z_rear_bot_norm=z_rb,
        t_spars=[t_front, t_rear],
        t_top=t_top,
        t_bot=t_bot,
        sweep_ea_rad=0.0,
    )

    dx = 0.65 - 0.15
    h_front = z_fb - z_ft
    h_rear = z_rb - z_rt
    expected_area = 0.5 * (h_front + h_rear) * dx

    s_top = math.hypot(dx, z_rt - z_ft)
    s_bot = math.hypot(dx, z_rb - z_fb)
    oint_ds_over_t = (
        (s_top / t_top) + (s_bot / t_bot) + (h_front / t_front) + (h_rear / t_rear)
    )
    expected_J = (4.0 * expected_area**2) / oint_ds_over_t
    expected_q = 1.0 / (2.0 * expected_area)

    assert cell_areas_norm[0] == pytest.approx(expected_area, rel=1e-12), (
        f"Trapezoidal area mismatch: expected {expected_area}, got {cell_areas_norm[0]}."
    )
    assert J_norm == pytest.approx(expected_J, rel=1e-12), (
        f"Asymmetric trapezoidal J violates closed-form perimeter integral: "
        f"expected {expected_J:.12e}, got {J_norm:.12e}."
    )
    assert q_unit_norm[0] == pytest.approx(expected_q, rel=1e-12), (
        f"Trapezoidal shear flow violates q = 1/(2A): "
        f"expected {expected_q}, got {q_unit_norm[0]}."
    )


# ---------------------------------------------------------------------------
# 3. Symmetric 2-Cell Zero-Web-Flow Invariance
# ---------------------------------------------------------------------------


def test_symmetric_two_cell_zero_web_flow_invariance() -> None:
    """Splitting a symmetric rectangular box at mid-width yields zero central web flow."""
    t_skin = 0.005
    t_outer_spar = 0.005
    t_center_web = 0.0025  # Intentionally distinct thickness; must carry zero load

    J_1cell, q_1cell, _ = multicell_geometry(
        x_spars_norm=[0.2, 0.7],
        z_front_top_norm=-0.05,
        z_front_bot_norm=0.05,
        z_rear_top_norm=-0.05,
        z_rear_bot_norm=0.05,
        t_spars=[t_outer_spar, t_outer_spar],
        t_top=t_skin,
        t_bot=t_skin,
    )

    J_2cell, q_2cell, areas_2cell = multicell_geometry(
        x_spars_norm=[0.2, 0.45, 0.7],
        z_front_top_norm=-0.05,
        z_front_bot_norm=0.05,
        z_rear_top_norm=-0.05,
        z_rear_bot_norm=0.05,
        t_spars=[t_outer_spar, t_center_web, t_outer_spar],
        t_top=[t_skin, t_skin],
        t_bot=[t_skin, t_skin],
    )

    assert q_2cell.shape == (2,)
    assert areas_2cell.shape == (2,)
    assert areas_2cell == pytest.approx(np.array([0.025, 0.025]), rel=1e-12)

    net_web_shear_flow = float(q_2cell[0] - q_2cell[1])
    assert net_web_shear_flow == pytest.approx(0.0, abs=1e-13), (
        f"Symmetry violation: net shear flow q_1 - q_2 in centerline web must vanish, "
        f"got {net_web_shear_flow:.3e} N/m."
    )
    assert q_2cell[0] == pytest.approx(q_1cell[0], rel=1e-12), (
        f"Cell 1 shear flow {q_2cell[0]} differs from single-cell flow {q_1cell[0]}."
    )
    assert q_2cell[1] == pytest.approx(q_1cell[0], rel=1e-12), (
        f"Cell 2 shear flow {q_2cell[1]} differs from single-cell flow {q_1cell[0]}."
    )
    assert J_2cell == pytest.approx(J_1cell, rel=1e-12), (
        f"Torsional stiffness invariance violated: adding a zero-shear-flow symmetric "
        f"centerline web changed J from {J_1cell:.12e} to {J_2cell:.12e}."
    )


# ---------------------------------------------------------------------------
# 4. Asymmetric Multi-Cell (2-Cell and 3-Cell) Physics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x_spars,z_ft,z_fb,z_rt,z_rb,t_spars,t_top,t_bot",
    [
        # Asymmetric 2-cell tapered wing box
        (
            [0.15, 0.42, 0.68],
            -0.075,
            0.055,
            -0.035,
            0.030,
            [0.006, 0.0035, 0.0045],
            [0.0032, 0.0024],
            [0.0028, 0.0020],
        ),
        # Asymmetric 3-cell tapered wing box
        (
            [0.12, 0.28, 0.50, 0.72],
            -0.080,
            0.060,
            -0.030,
            0.028,
            [0.0065, 0.0040, 0.0030, 0.0045],
            [0.0035, 0.0028, 0.0022],
            [0.0030, 0.0025, 0.0019],
        ),
    ],
)
def test_asymmetric_multicell_equilibrium_compatibility_and_reference(
    x_spars: list[float],
    z_ft: float,
    z_fb: float,
    z_rt: float,
    z_rb: float,
    t_spars: list[float],
    t_top: list[float],
    t_bot: list[float],
) -> None:
    """Verify global torque sum(2*A_i*q_i)=1, equal twist rates across cells, and exact solver."""
    J_norm, q_unit, areas = multicell_geometry(
        x_spars_norm=x_spars,
        z_front_top_norm=z_ft,
        z_front_bot_norm=z_fb,
        z_rear_top_norm=z_rt,
        z_rear_bot_norm=z_rb,
        t_spars=t_spars,
        t_top=t_top,
        t_bot=t_bot,
        sweep_ea_rad=0.0,
    )

    ref_J, ref_q, ref_areas = _independent_bredt_batho_solver(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, sweep_ea_rad=0.0
    )

    # 1. Global torque equilibrium: sum(2 * A_i * q_i) == 1.0 N*m
    total_torque = float(np.sum(2.0 * areas * q_unit))
    assert total_torque == pytest.approx(1.0, rel=1e-11), (
        f"Global torque equilibrium violated: sum(2*A_i*q_i) = {total_torque}, expected 1.0."
    )

    # 2. Compatibility of rate of twist across every individual cell
    cell_rates = _cell_twist_rates_unit_G(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, q_unit, sweep_ea_rad=0.0
    )
    expected_rate = 1.0 / J_norm
    for idx, rate in enumerate(cell_rates):
        assert rate == pytest.approx(expected_rate, rel=1e-10), (
            f"Twist-rate compatibility violated in cell {idx}: "
            f"(G*dtheta/ds)_cell = {rate:.10e}, expected 1/J = {expected_rate:.10e}."
        )

    # 3. Direct comparison against independent linear-algebra solution
    assert areas == pytest.approx(ref_areas, rel=1e-11)
    assert q_unit == pytest.approx(ref_q, rel=1e-10)
    assert J_norm == pytest.approx(ref_J, rel=1e-10)


# ---------------------------------------------------------------------------
# 5. Swept-Wing Projection (sweep_ea_rad = pi/6)
# ---------------------------------------------------------------------------


def test_swept_wing_projection_and_elastic_axis_path_length() -> None:
    """Verify sweep = pi/6 scales section widths by cos(30 deg) and twist by 1/cos(30 deg)."""
    sweep = math.pi / 6.0  # 30 degrees
    cos_30 = math.cos(sweep)

    x_spars = [0.2, 0.45, 0.7]
    z_ft, z_fb = -0.06, 0.05
    z_rt, z_rb = -0.04, 0.03
    t_spars = [0.005, 0.003, 0.004]
    t_top = [0.003, 0.0025]
    t_bot = [0.0028, 0.0022]

    J_unswept, _, areas_unswept = multicell_geometry(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, sweep_ea_rad=0.0
    )
    J_swept, q_swept, areas_swept = multicell_geometry(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, sweep_ea_rad=sweep
    )

    # Horizontal cell widths scale by cos(30 deg) while vertical heights stay unchanged
    assert areas_swept == pytest.approx(areas_unswept * cos_30, rel=1e-12), (
        "Swept perpendicular cross-section areas must scale by cos(sweep_ea_rad)."
    )

    ref_J_swept, ref_q_swept, _ = _independent_bredt_batho_solver(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, sweep_ea_rad=sweep
    )
    assert J_swept == pytest.approx(ref_J_swept, rel=1e-11)
    assert q_swept == pytest.approx(ref_q_swept, rel=1e-11)

    # Check additional 1/cos(30 deg) elastic-axis path-length factor in dtheta_dy & compute_twist
    G = 26.0e9
    c0 = 2.0
    T0 = 15_000.0
    L = 8.0
    J_perp_phys = J_swept * (c0**3)

    rate_swept = dtheta_dy(
        y=3.0,
        T_func=lambda _y: T0,
        G=G,
        J_func=lambda _y: J_perp_phys,
        sweep_ea_rad=sweep,
    )
    rate_same_J_no_path_factor = dtheta_dy(
        y=3.0,
        T_func=lambda _y: T0,
        G=G,
        J_func=lambda _y: J_perp_phys,
        sweep_ea_rad=0.0,
    )
    assert rate_swept == pytest.approx(rate_same_J_no_path_factor / cos_30, rel=1e-12), (
        "dtheta/dy must include the 1/cos(sweep_ea_rad) elastic-axis arc-length factor."
    )

    y_grid = np.linspace(0.0, L, 101)
    T_grid = np.full_like(y_grid, T0)

    theta_rad_swept, theta_deg_swept = compute_twist(
        y_grid, T_grid, G=G, J_func=lambda _y: J_perp_phys, sweep_ea_rad=sweep
    )
    theta_rad_unswept, _ = compute_twist(
        y_grid,
        T_grid,
        G=G,
        J_func=lambda _y: J_unswept * (c0**3),
        sweep_ea_rad=0.0,
    )

    expected_tip_swept = (T0 * L) / (G * J_perp_phys * cos_30)
    assert theta_rad_swept[-1] == pytest.approx(expected_tip_swept, rel=1e-10), (
        f"Swept tip twist violated: expected {expected_tip_swept:.10e} rad, "
        f"got {theta_rad_swept[-1]:.10e} rad."
    )
    assert theta_deg_swept[-1] == pytest.approx(math.degrees(expected_tip_swept), rel=1e-10)

    # Combined ratio of swept twist to unswept twist
    expected_ratio = J_unswept / (J_swept * cos_30)
    assert (theta_rad_swept[-1] / theta_rad_unswept[-1]) == pytest.approx(
        expected_ratio, rel=1e-10
    )


# ---------------------------------------------------------------------------
# 6. Spanwise Scaling Laws on a Linearly Tapered Wing
# ---------------------------------------------------------------------------


def test_spanwise_taper_scaling_laws() -> None:
    """Verify J(y)/c(y)^3 == const and q_unit(y)*c(y)^2 == const for tapered wing."""
    L = 12.0
    c_root = 4.2
    c_tip = 1.5
    G = 27.0e9
    sweep = math.radians(18.0)

    def chord_func(y: float) -> float:
        return c_root - (c_root - c_tip) * (y / L)

    x_spars = [0.18, 0.45, 0.70]
    z_ft, z_fb = -0.07, 0.05
    z_rt, z_rb = -0.035, 0.03
    t_spars = [0.0055, 0.0035, 0.0040]
    t_top = [0.0030, 0.0024]
    t_bot = [0.0026, 0.0020]

    J_norm, q_unit_norm, _ = multicell_geometry(
        x_spars, z_ft, z_fb, z_rt, z_rb, t_spars, t_top, t_bot, sweep_ea_rad=sweep
    )

    y_stations = np.linspace(0.0, L, 25)
    dist = compute_J_distribution(
        y_stations=y_stations,
        chord_func=chord_func,
        x_spars_norm=x_spars,
        t_spars=t_spars,
        t_top=t_top,
        t_bot=t_bot,
        z_front_top_norm=z_ft,
        z_front_bot_norm=z_fb,
        z_rear_top_norm=z_rt,
        z_rear_bot_norm=z_rb,
        G=G,
        sweep_ea_rad=sweep,
    )

    for key in ("y", "J", "GJ", "J_func", "GJ_func", "q_unit"):
        assert key in dist, f"Missing required key '{key}' in compute_J_distribution output."

    c_vals = np.array([chord_func(float(y)) for y in y_stations])

    # J(y) / c(y)^3 must equal J_norm at every spanwise station
    normalized_J = dist["J"] / (c_vals**3)
    assert normalized_J == pytest.approx(np.full_like(c_vals, J_norm), rel=1e-11), (
        "Spanwise similarity violated: J(y) / c(y)^3 is not constant across tapered span."
    )

    # GJ(y) == G * J(y)
    assert dist["GJ"] == pytest.approx(G * dist["J"], rel=1e-12)

    # q_unit(y) * c(y)^2 must equal q_unit_norm across all stations and cells
    assert dist["q_unit"].shape == (len(y_stations), len(x_spars) - 1)
    scaled_q = dist["q_unit"] * (c_vals[:, None] ** 2)
    expected_q_matrix = np.broadcast_to(q_unit_norm, scaled_q.shape)
    assert scaled_q == pytest.approx(expected_q_matrix, rel=1e-11), (
        "Spanwise shear-flow scaling violated: q_unit(y) * c(y)^2 is not constant."
    )

    # Verify callables J_func and GJ_func at off-grid points
    for y_probe in (0.0, 3.73, 9.41, L):
        c_probe = chord_func(y_probe)
        expected_J_probe = J_norm * (c_probe**3)
        assert dist["J_func"](y_probe) == pytest.approx(expected_J_probe, rel=1e-11)
        assert dist["GJ_func"](y_probe) == pytest.approx(G * expected_J_probe, rel=1e-11)


# ---------------------------------------------------------------------------
# 7. Exact Calculus Twist Benchmarks
# ---------------------------------------------------------------------------


def test_exact_calculus_twist_constant_and_linear_torque() -> None:
    """Verify exact closed-form integrals for constant and linearly varying torque."""
    L = 10.0
    c0 = 2.5
    G = 28.0e9
    sweep = math.radians(20.0)
    cos_sw = math.cos(sweep)

    J_norm, _, _ = multicell_geometry(
        x_spars_norm=[0.2, 0.65],
        z_front_top_norm=-0.06,
        z_front_bot_norm=0.05,
        z_rear_top_norm=-0.04,
        z_rear_bot_norm=0.03,
        t_spars=[0.005, 0.004],
        t_top=0.003,
        t_bot=0.0025,
        sweep_ea_rad=sweep,
    )
    J0 = J_norm * (c0**3)
    GJ0 = G * J0
    J_func = lambda _y: J0

    y_stations = np.linspace(0.0, L, 201)

    # Case A: Constant torque T(y) = T0 -> linear twist theta(y) = T0*y / (GJ*cos(Lambda))
    T0_const = 45_000.0
    T_const = np.full_like(y_stations, T0_const)
    theta_rad_a, theta_deg_a = compute_twist(
        y_stations, T_const, G=G, J_func=J_func, sweep_ea_rad=sweep
    )
    expected_rad_a = (T0_const * y_stations) / (GJ0 * cos_sw)

    assert theta_rad_a[0] == 0.0, "Root boundary condition theta(0) = 0 violated."
    assert theta_rad_a == pytest.approx(expected_rad_a, rel=1e-9, abs=1e-14), (
        "Constant-torque twist deviates from exact linear solution T0*y / (GJ*cos(Lambda))."
    )
    assert theta_deg_a == pytest.approx(np.degrees(expected_rad_a), rel=1e-9, abs=1e-12)

    # Case B: Linearly varying torque T(y) = T0*(1 - y/L) -> quadratic twist
    T0_lin = 60_000.0
    T_linear = T0_lin * (1.0 - y_stations / L)
    theta_rad_b, theta_deg_b = compute_twist(
        y_stations, T_linear, G=G, J_func=J_func, sweep_ea_rad=sweep
    )
    expected_rad_b = (T0_lin / (GJ0 * cos_sw)) * (
        y_stations - (y_stations**2) / (2.0 * L)
    )

    assert theta_rad_b[0] == 0.0, "Root boundary condition theta(0) = 0 violated."
    assert theta_rad_b == pytest.approx(expected_rad_b, rel=1e-7, abs=1e-14), (
        "Linear-torque twist deviates from exact quadratic integral "
        "(T0 / (GJ*cos(Lambda))) * (y - y^2 / (2L))."
    )
    assert theta_deg_b == pytest.approx(np.degrees(expected_rad_b), rel=1e-7, abs=1e-12)


# ---------------------------------------------------------------------------
# 8. Step-Discontinuity & Near-Duplicate Tip Handling
# ---------------------------------------------------------------------------


def test_step_discontinuity_and_near_duplicate_tip_coordinates() -> None:
    """Verify twist continuity across duplicate y-jump at 4.4 m and 1e-7 m tip spacing."""
    G = 27.0e9
    c0 = 2.0
    sweep = math.radians(15.0)
    cos_sw = math.cos(sweep)

    J_norm, _, _ = multicell_geometry(
        x_spars_norm=[0.2, 0.7],
        z_front_top_norm=-0.05,
        z_front_bot_norm=0.05,
        z_rear_top_norm=-0.05,
        z_rear_bot_norm=0.05,
        t_spars=[0.005, 0.005],
        t_top=0.005,
        t_bot=0.005,
        sweep_ea_rad=sweep,
    )
    GJ0 = G * J_norm * (c0**3)

    y_jump = 4.4
    L = 10.0
    T_inner = -100_000.0
    T_outer = -400.0

    # Duplicate station at y = 4.4 m (indices 4 and 5) and near-duplicate tip (1e-7 m apart)
    y_stations = np.array(
        [0.0, 1.1, 2.2, 3.3, y_jump, y_jump, 5.8, 7.2, 8.6, L - 1e-7, L],
        dtype=float,
    )
    T_stations = np.array(
        [
            T_inner,
            T_inner,
            T_inner,
            T_inner,
            T_inner,
            T_outer,
            T_outer,
            T_outer,
            T_outer,
            T_outer,
            T_outer,
        ],
        dtype=float,
    )

    theta_rad, theta_deg = compute_twist(
        y_stations, T_stations, G=G, J_func=lambda _y: J_norm * (c0**3), sweep_ea_rad=sweep
    )

    assert theta_rad.shape == y_stations.shape
    assert np.all(np.isfinite(theta_rad)), "Non-finite twist values produced near step/tip."

    # Enforce kinematic continuity across step jump: theta(4.4+) == theta(4.4-)
    assert theta_rad[4] == pytest.approx(theta_rad[5], rel=1e-12, abs=1e-15), (
        f"Kinematic continuity violated across step jump at y = {y_jump} m: "
        f"theta(y-) = {theta_rad[4]}, theta(y+) = {theta_rad[5]}."
    )

    # No spline overshoot: negative torque everywhere implies strictly decreasing twist
    diffs = np.diff(theta_rad)
    # Exclude the zero-length duplicate jump interval at index 4
    active_diffs = np.delete(diffs, 4)
    assert np.all(active_diffs < 0.0), (
        "Spline overshoot / non-monotonic oscillation detected across step discontinuity."
    )

    # Piecewise analytical integral
    theta_at_jump = (T_inner * y_jump) / (GJ0 * cos_sw)
    expected_rad = np.where(
        y_stations <= y_jump,
        (T_inner * y_stations) / (GJ0 * cos_sw),
        theta_at_jump + (T_outer * (y_stations - y_jump)) / (GJ0 * cos_sw),
    )

    assert theta_rad == pytest.approx(expected_rad, rel=1e-7, abs=1e-14), (
        "Piecewise twist integral with step jump and 1e-7 m tip spacing does not match "
        "exact analytical piecewise integration."
    )
    assert theta_deg == pytest.approx(np.degrees(expected_rad), rel=1e-7, abs=1e-12)


# ---------------------------------------------------------------------------
# 9. CSV Loader Test (tmp_path)
# ---------------------------------------------------------------------------


def test_load_torque_csv_metadata_and_duplicate_jump_rows(tmp_path: Path) -> None:
    """Verify wp41.torque.v1 CSV parser preserves metadata and duplicate y_m jump rows."""
    csv_file = tmp_path / "wp41_torque_lc1.csv"
    csv_content = "\n".join(
        [
            "# format: wp41.torque.v1",
            "# case: LC-1",
            "# n: 2.5",
            "y_m,t_prime_nmpm,torque_nm",
            "0.0,-12000.0,-120000.0",
            "2.2,-10000.0,-95800.0",
            "4.4,-8000.0,-76000.0",
            "4.4,-200.0,-1120.0",
            "7.2,-150.0,-630.0",
            "10.0,-50.0,-350.0",
            "",
        ]
    )
    csv_file.write_text(csv_content, encoding="utf-8")

    y_m, t_prime, torque, metadata = load_torque_csv(csv_file)

    assert isinstance(metadata, dict)
    assert metadata.get("case") == "LC-1"
    assert metadata.get("format") == "wp41.torque.v1"
    assert float(metadata["n"]) == pytest.approx(2.5)

    expected_y = np.array([0.0, 2.2, 4.4, 4.4, 7.2, 10.0])
    expected_t_prime = np.array([-12000.0, -10000.0, -8000.0, -200.0, -150.0, -50.0])
    expected_torque = np.array([-120000.0, -95800.0, -76000.0, -1120.0, -630.0, -350.0])

    assert len(y_m) == 6, "Duplicate y_m jump row at 4.4 m must not be deduplicated."
    assert y_m == pytest.approx(expected_y, rel=1e-12)
    assert t_prime == pytest.approx(expected_t_prime, rel=1e-12)
    assert torque == pytest.approx(expected_torque, rel=1e-12)


# ---------------------------------------------------------------------------
# 10. Defensive Validation & Input Immutability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        (
            {
                "x_spars_norm": [0.2, 0.7, 0.5],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "unsorted x_spars_norm",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.5, 0.5],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "duplicate (zero-width) x_spars_norm",
        ),
        (
            {
                "x_spars_norm": [0.3],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "fewer than 2 spars",
        ),
        (
            {
                "x_spars_norm": [],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "empty x_spars_norm",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": -0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "zero front spar height (z_bot == z_top)",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": 0.04,
                "z_rear_bot_norm": -0.02,
                "t_spars": [0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "negative rear spar height (z_bot < z_top)",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
                "sweep_ea_rad": math.pi / 2.0,
            },
            "singular sweep angle sweep_ea_rad == pi/2",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
                "sweep_ea_rad": 1.8,
            },
            "non-physical sweep angle sweep_ea_rad > pi/2",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.45, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005],  # Length 2 for 3 spars
                "t_top": [0.005, 0.005],
                "t_bot": [0.005, 0.005],
            },
            "mismatched t_spars length",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.45, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005, 0.005],
                "t_top": [0.005, 0.005, 0.005],  # Length 3 for 2 cells
                "t_bot": [0.005, 0.005],
            },
            "mismatched t_top length",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.45, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.005, 0.005, 0.005],
                "t_top": [0.005, 0.005],
                "t_bot": [0.005],  # Length 1 for 2 cells
            },
            "mismatched t_bot length",
        ),
        (
            {
                "x_spars_norm": [0.2, 0.7],
                "z_front_top_norm": -0.05,
                "z_front_bot_norm": 0.05,
                "z_rear_top_norm": -0.05,
                "z_rear_bot_norm": 0.05,
                "t_spars": [0.0, 0.005],
                "t_top": 0.005,
                "t_bot": 0.005,
            },
            "non-positive wall thickness",
        ),
    ],
)
def test_multicell_geometry_defensive_validation(kwargs: dict, reason: str) -> None:
    """Verify invalid geometric or thickness inputs raise ValueError."""
    with pytest.raises(ValueError):
        multicell_geometry(**kwargs)


def test_twist_functions_reject_invalid_sweep() -> None:
    """Verify dtheta_dy and compute_twist raise ValueError when sweep_ea_rad >= pi/2."""
    with pytest.raises(ValueError):
        dtheta_dy(1.0, lambda _y: 1000.0, G=27e9, J_func=lambda _y: 1e-3, sweep_ea_rad=math.pi / 2.0)

    with pytest.raises(ValueError):
        compute_twist(
            np.array([0.0, 1.0, 2.0]),
            np.array([1000.0, 1000.0, 1000.0]),
            G=27e9,
            J_func=lambda _y: 1e-3,
            sweep_ea_rad=math.pi / 2.0,
        )


def test_inputs_are_not_mutated_in_place() -> None:
    """Verify none of the target functions mutate caller-owned lists or arrays."""
    x_spars_in = [0.18, 0.45, 0.72]
    t_spars_in = [0.006, 0.004, 0.005]
    t_top_in = [0.003, 0.0025]
    t_bot_in = [0.0028, 0.0022]
    y_in = [0.0, 2.5, 5.0, 5.0, 7.5, 10.0]
    T_in = [50_000.0, 40_000.0, 30_000.0, 5_000.0, 2_500.0, 500.0]

    x_spars_orig = copy.deepcopy(x_spars_in)
    t_spars_orig = copy.deepcopy(t_spars_in)
    t_top_orig = copy.deepcopy(t_top_in)
    t_bot_orig = copy.deepcopy(t_bot_in)
    y_orig = copy.deepcopy(y_in)
    T_orig = copy.deepcopy(T_in)

    multicell_geometry(
        x_spars_in, -0.07, 0.05, -0.04, 0.03, t_spars_in, t_top_in, t_bot_in, sweep_ea_rad=0.2
    )
    dist = compute_J_distribution(
        y_in,
        lambda y: 3.0 - 0.15 * y,
        x_spars_in,
        t_spars_in,
        t_top_in,
        t_bot_in,
        -0.07,
        0.05,
        -0.04,
        0.03,
        G=27e9,
        sweep_ea_rad=0.2,
    )
    compute_twist(y_in, T_in, G=27e9, J_func=dist["J_func"], sweep_ea_rad=0.2)

    assert x_spars_in == x_spars_orig, "x_spars_norm was mutated in place."
    assert t_spars_in == t_spars_orig, "t_spars was mutated in place."
    assert t_top_in == t_top_orig, "t_top was mutated in place."
    assert t_bot_in == t_bot_orig, "t_bot was mutated in place."
    assert y_in == y_orig, "y_stations was mutated in place."
    assert T_in == T_orig, "T_stations was mutated in place."