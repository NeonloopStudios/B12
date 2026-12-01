"""WP4.1 script 4: shear force and bending moment (wing bending loads).

First version (ZYY70720406): one case, the lift shape of the database column
M = 0.30, alpha = 10 deg scaled to n MTOW, fuel relief, the engine point load,
a tip-to-root integral and out/wp41/internal_moment_distribution.txt for WP4.2.
This version keeps those steps and that output, and:

* runs every corner in settings.BENDING_POINTS of each WP4.3 manoeuvre diagram
  (3 masses x 2 altitudes, out/wp43/vn_points.csv), at its own n, speed,
  altitude and mass case;
* takes the lift at the Mach and C_L of the point (wp41.lift_distribution,
  interpolation in Mach, alpha and span: wp41.aero_interp) instead of one
  scaled column;
* integrates with wp41.internal_loads (shared tip integral, engine point load
  with the shear step on the inboard side, root equilibrium check);
* writes every point, plots and a ranked summary instead of plt.show().

Reads the VSPAERO database (wp41_aero_loads.py) and out/wp43/vn_points.csv
(wp43_vn.py). Weights: wp41.weight (wing structure and fuel) and the
installed engine mass. Design: wp4/README_41.md, section 8.

Writes to out/wp41/bending/:

* <MASS>_<alt>m_<P>.txt  one file per point: y, M, S, N', n w', net load
* envelope_<MASS>_<alt>m.pdf  shear and moment of the points of one diagram
* worst_cases.pdf  all points, the worst cases highlighted, root moments
* summary.txt  all points ranked by the tip-deflection measure delta*
* worst_positive.txt, worst_negative.txt  the two critical cases

and the worst positive case to out/wp41/internal_moment_distribution.txt,
the input of wp42_bending.py (columns y, M first, as before).

Signs in the files and plots: M = -M_x and S = -S_z (README_41 body axes),
so the bending moment and the shear are positive when they bend the tip up.
Limit loads (no safety factor).

    python wp4/scripts/wp41_bending_moments.py
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

from configs.aircraft import ENGINE, MASSES, WING  # noqa: E402
from configs.wp41 import settings  # noqa: E402
from configs.wp41.load_cases import LoadCase  # noqa: E402
from wp41 import lift_distribution as ld  # noqa: E402
from wp41.atmosphere import G0  # noqa: E402
from wp41.contracts import VnPoint, read_vn_points  # noqa: E402
from wp41.internal_loads import (  # noqa: E402
    FloatArray,
    ShearMoment,
    check_root_equilibrium,
    shear_moment,
    tip_deflection_measure,
)
from wp41.weight import fuel_per_span, structure_per_span  # noqa: E402

logger = logging.getLogger("wp41_bending_moments")

POINT_COLOURS = {"A": "C0", "C": "C4", "D": "C1", "F": "C2", "H": "C3"}


@dataclass(frozen=True)
class PointResult:
    """Loads of one V-n point.

    Attributes:
        point: The V-n point.
        lift: Lift on the global stations.
        loads: Shear and moment diagrams, body axes.
        w_str_n: Wing structural weight, both halves [N].
        w_fuel_n: Fuel weight, both halves [N].
        w_engine_n: Engine weight on one half-wing [N].
        w_fuselage_n: W - W_str - W_fuel - all engines [N].
        delta_star: Tip-deflection measure, tip up positive [N m^3].
    """

    point: VnPoint
    lift: ld.LiftDistribution
    loads: ShearMoment
    w_str_n: float
    w_fuel_n: float
    w_engine_n: float
    w_fuselage_n: float
    delta_star: float

    @property
    def root_moment_nm(self) -> float:
        """Bending moment at the centreline, tip up positive [N m]."""
        return float(-self.loads.moment_x_nm[0])

    @property
    def root_shear_n(self) -> float:
        """Shear force at the centreline, tip up positive [N]."""
        return float(-self.loads.shear_z_n[0])

    def moment_at(self, y_m: float) -> float:
        """Bending moment at a station, tip up positive [N m]."""
        knots = self.loads.strictly_increasing()
        return float(np.interp(y_m, knots.y_m, -knots.moment_x_nm))


def _check_vn_consistency(point: VnPoint, lift: ld.LiftDistribution) -> None:
    """Raise ValueError if the lift step does not reproduce the WP4.3 point."""
    differences = (
        ("mass [kg]", lift.weight / G0, point.mass_kg, settings.VN_MASS_TOLERANCE_KG),
        ("Mach", lift.state.mach, point.mach, settings.VN_MACH_TOLERANCE),
        ("CL", lift.cl_wing, point.cl, settings.VN_CL_TOLERANCE),
    )
    for label, ours, theirs, tolerance in differences:
        if not abs(ours - theirs) <= tolerance:
            raise ValueError(
                f"{point.name}: {label} = {ours:.5f} here, {theirs:.5f} in "
                f"vn_points.csv (tolerance {tolerance})"
            )


def tip_integral(f: FloatArray, y: FloatArray) -> FloatArray:
    """Trapezoid integral of f from each station to the last station (the tip).

    Kept from the first version of this script. It is a second, independent
    integration that cross-checks wp41.internal_loads (_cross_check).
    """
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(y)
    out = np.zeros_like(f)
    out[:-1] = np.cumsum(seg[::-1])[::-1]
    return out


def _cross_check(
    name: str, y: FloatArray, net_up: FloatArray, engine_force: float, loads: ShearMoment
) -> None:
    """Recompute S and M on the stations with tip_integral; compare with loads.

    Method of the first version: shear and moment of the net load by two
    tip-to-root integrals, then the engine (weight n W_engine, down) outboard
    of each inboard station. The engine lowers the tip-up shear inboard of it.

    Raises:
        ValueError: If S or M differs from loads by more than
            settings.CROSS_CHECK_TOLERANCE times its root value.
    """
    shear = tip_integral(net_up, y)
    moment = tip_integral(shear, y)
    inboard = y < ENGINE.y_m
    shear[inboard] -= engine_force
    moment[inboard] -= engine_force * (ENGINE.y_m - y[inboard])

    knots = loads.strictly_increasing()
    ours_s = np.interp(y, knots.y_m, -knots.shear_z_n)
    ours_m = np.interp(y, knots.y_m, -knots.moment_x_nm)
    d_s = float(np.max(np.abs(shear - ours_s)) / abs(ours_s[0]))
    d_m = float(np.max(np.abs(moment - ours_m)) / abs(ours_m[0]))
    logger.debug("%s: cross-check max |dS| / S(0) = %.2e, max |dM| / M(0) = %.2e",
                 name, d_s, d_m)
    if not (d_s <= settings.CROSS_CHECK_TOLERANCE and d_m <= settings.CROSS_CHECK_TOLERANCE):
        raise ValueError(
            f"{name}: tip_integral cross-check differs from internal_loads: "
            f"max |dS| / S(0) = {d_s:.2e}, max |dM| / M(0) = {d_m:.2e} "
            f"(tolerance {settings.CROSS_CHECK_TOLERANCE})"
        )


def compute_point(database: ld.AeroDatabase, point: VnPoint) -> PointResult:
    """Lift, weights and diagrams of one V-n point (thrust 0, assumption A-13)."""
    case = LoadCase(
        name=point.name, n=point.n, v_eas=point.v_eas_ms, altitude_m=point.altitude_m,
        mass_case=point.mass_case,  # type: ignore[arg-type]  # checked by VnPoint
        thrust_n=0.0,
    )
    lift = ld.lift_for_case(database, case, MASSES)
    _check_vn_consistency(point, lift)
    _, _, w_fuel = ld.case_weights(case.mass_case, MASSES)
    w_str_total = G0 * MASSES.wing_kg
    w_engine = G0 * MASSES.engine_installed_kg * MASSES.engine_count / 2.0
    structure = structure_per_span(lift.y, lift.chord, w_str_total)
    fuel = fuel_per_span(lift.y, w_fuel, settings.WEIGHT_CHECK_TOLERANCE)
    distributed_weight = structure + fuel
    loads = shear_moment(
        lift.y, lift.lift_per_span, point.n * distributed_weight, database.half_span_m,
        np.array([ENGINE.y_m], dtype=np.float64),
        np.array([point.n * w_engine], dtype=np.float64),
    )
    w_fuselage = lift.weight - w_str_total - w_fuel - 2.0 * w_engine
    check_root_equilibrium(loads, point.n, w_fuselage, settings.EQUILIBRIUM_TOLERANCE)
    _cross_check(point.name, lift.y, lift.lift_per_span - point.n * distributed_weight,
                 point.n * w_engine, loads)
    return PointResult(
        point=point, lift=lift, loads=loads, w_str_n=w_str_total, w_fuel_n=w_fuel,
        w_engine_n=w_engine, w_fuselage_n=w_fuselage,
        delta_star=tip_deflection_measure(loads, database.half_span_m),
    )


def _label(result: PointResult) -> str:
    """Legend text: point, n, Mach, alpha."""
    p, lift = result.point, result.lift
    extra = ", extrap." if lift.extrapolated else ""
    return (
        f"{p.point}: n = {p.n:+.2f}, M = {lift.state.mach:.3f}, "
        f"$\\alpha$ = {lift.alpha_deg:.1f}°{extra}"
    )


def write_point(result: PointResult, path: Path) -> None:
    """Write one point: y, M, S, N', n w', net load (one row per knot)."""
    p, lift = result.point, result.lift
    knots = result.loads.strictly_increasing()
    n_prime = np.interp(knots.y_m, lift.y, lift.lift_per_span)
    header = "\n".join(
        [
            f"WP4.1 shear force and bending moment, limit loads, point {p.name}",
            "Signs: M = -M_x and S = -S_z (README_41 body axes): positive bends the tip up.",
            f"mass {p.mass} = {p.mass_kg:.0f} kg, altitude = {p.altitude_m:.0f} m, "
            f"point {p.point}, n = {p.n:+.3f}",
            f"V_EAS = {p.v_eas_ms:.2f} m/s, V_TAS = {lift.state.v_tas:.2f} m/s, "
            f"M = {lift.state.mach:.4f}, q = {lift.state.dynamic_pressure:.1f} Pa",
            f"CL_d = {lift.cl_wing:.5f}, alpha_d = {lift.alpha_deg:.3f} deg (freestream), "
            f"extrapolated = {str(lift.extrapolated).lower()}",
            f"W = {lift.weight:.1f} N, W_str = {result.w_str_n:.1f} N, "
            f"W_fuel = {result.w_fuel_n:.1f} N, "
            f"W_engine (one half-wing) = {result.w_engine_n:.1f} N at y = {ENGINE.y_m} m, "
            f"W_fus = {result.w_fuselage_n:.1f} N, thrust = 0",
            f"root: S = {result.root_shear_n:.1f} N, M = {result.root_moment_nm:.1f} N m; "
            f"delta* = {result.delta_star:.1f} N m^3",
            "At the engine station the shear is the inboard value (with the engine).",
            "columns: y_m M_Nm S_N n_prime_Npm n_w_Npm net_up_Npm",
        ]
    )
    data = np.column_stack(
        [knots.y_m, -knots.moment_x_nm, -knots.shear_z_n, n_prime,
         n_prime - (-knots.fz_npm), -knots.fz_npm]
    )
    np.savetxt(path, data, fmt="%15.6f", header=header)


def _decorate(ax_s: Axes, ax_m: Axes) -> None:
    """Axis labels, fuselage band, engine line and zero line of a diagram pair."""
    for ax in (ax_s, ax_m):
        ax.axvspan(0.0, WING.fuselage_diameter_m / 2.0, color="0.85", zorder=0)
        ax.axvline(ENGINE.y_m, color="0.4", linestyle=":", linewidth=1.0)
        ax.axhline(0.0, color="black", linewidth=0.7)
        ax.grid(True, alpha=0.3)
    ax_s.text(ENGINE.y_m, 1.0, " engine", transform=ax_s.get_xaxis_transform(),
              va="top", fontsize=8, color="0.3")
    ax_s.text(0.05, 1.0, "fuselage", transform=ax_s.get_xaxis_transform(),
              va="top", fontsize=8, color="0.3")
    ax_s.set_ylabel("Shear force S [kN]")
    ax_m.set_ylabel("Bending moment M [kN m]")
    ax_m.set_xlabel("Span station y [m]")


def plot_envelope(results: list[PointResult], path: Path) -> None:
    """Shear (top) and moment (bottom) of the points of one manoeuvre diagram."""
    p0 = results[0].point
    fig, (ax_s, ax_m) = plt.subplots(2, 1, sharex=True, figsize=(8.0, 7.0))
    for result in results:
        y = result.loads.y_m
        colour = POINT_COLOURS.get(result.point.point, "C7")
        style = "-" if result.point.n > 0.0 else "--"
        ax_s.plot(y, -result.loads.shear_z_n / 1e3, style, color=colour, label=_label(result))
        ax_m.plot(y, -result.loads.moment_x_nm / 1e3, style, color=colour)
    _decorate(ax_s, ax_m)
    ax_s.set_title(
        f"{p0.mass} ({p0.mass_kg:.0f} kg), h = {p0.altitude_m:.0f} m: limit loads, "
        "tip-up positive"
    )
    ax_s.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _worst(results: list[PointResult], positive: bool) -> list[PointResult]:
    """The N_WORST_PLOTTED points with the largest |delta*| of one sign, worst first."""
    same_sign = [r for r in results if (r.point.n > 0.0) == positive]
    return sorted(same_sign, key=lambda r: abs(r.delta_star), reverse=True)[
        : settings.N_WORST_PLOTTED
    ]


def plot_worst(results: list[PointResult], path: Path) -> None:
    """All moments in grey, the worst cases of each sign in colour, root moments."""
    fig = plt.figure(figsize=(9.0, 11.0))
    ax_m = fig.add_subplot(3, 1, 1)
    ax_s = fig.add_subplot(3, 1, 2, sharex=ax_m)
    ax_bar = fig.add_subplot(3, 1, 3)
    for result in results:
        ax_m.plot(result.loads.y_m, -result.loads.moment_x_nm / 1e3, color="0.8",
                  linewidth=0.8)
        ax_s.plot(result.loads.y_m, -result.loads.shear_z_n / 1e3, color="0.8",
                  linewidth=0.8)
    for positive, colours in ((True, ("C3", "C1", "C8")), (False, ("C0", "C9", "C2"))):
        for rank, (result, colour) in enumerate(zip(_worst(results, positive), colours), 1):
            label = f"{'+' if positive else '-'}{rank}: {result.point.name}, " + _label(result)
            ax_m.plot(result.loads.y_m, -result.loads.moment_x_nm / 1e3, color=colour,
                      linewidth=1.8, label=label)
            ax_s.plot(result.loads.y_m, -result.loads.shear_z_n / 1e3, color=colour,
                      linewidth=1.8)
    _decorate(ax_s, ax_m)
    ax_m.set_xlabel("")
    ax_s.set_xlabel("Span station y [m]")
    ax_m.set_title(
        f"Worst cases of {len(results)} V-n points (ranked by $\\delta^*$), limit loads, "
        "tip-up positive"
    )
    ax_m.legend(fontsize=7, loc="upper right")

    ordered = sorted(results, key=lambda r: r.root_moment_nm)
    values = [r.root_moment_nm / 1e3 for r in ordered]
    ax_bar.bar(range(len(ordered)), values,
               color=["C3" if v > 0.0 else "C0" for v in values])
    ax_bar.set_xticks(range(len(ordered)))
    ax_bar.set_xticklabels([r.point.name for r in ordered], rotation=75, fontsize=7)
    ax_bar.set_ylabel("Root bending moment M(0) [kN m]")
    ax_bar.axhline(0.0, color="black", linewidth=0.7)
    ax_bar.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_summary(results: list[PointResult], path: Path) -> None:
    """All points ranked by delta* (tip up first), with the root values."""
    fuselage_side = WING.fuselage_diameter_m / 2.0
    lines = [
        "# WP4.1 V-n points ranked by the tip-deflection measure delta* "
        "(constant EI, tip up positive), limit loads",
        f"# M_fus: bending moment at the fuselage side, y = {fuselage_side:.3f} m",
        f"# {'point':<16}{'n':>7}{'Mach':>7}{'CL_d':>8}{'alpha':>7}  extrap"
        f"{'S(0) kN':>10}{'M(0) kN m':>11}{'M_fus kN m':>12}{'delta* kN m3':>14}",
    ]
    for r in sorted(results, key=lambda r: r.delta_star, reverse=True):
        lines.append(
            f"  {r.point.name:<16}{r.point.n:7.2f}{r.lift.state.mach:7.3f}"
            f"{r.lift.cl_wing:8.4f}{r.lift.alpha_deg:7.2f}  "
            f"{'yes' if r.lift.extrapolated else 'no':<6}"
            f"{r.root_shear_n / 1e3:10.1f}{r.root_moment_nm / 1e3:11.1f}"
            f"{r.moment_at(fuselage_side) / 1e3:12.1f}{r.delta_star / 1e3:14.1f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Compute every selected V-n point, write the files and the plots."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    database = ld.read_aero_database(
        settings.OUT_DIR / settings.LIFT_FILE, settings.OUT_DIR / settings.MOMENT_FILE
    )
    points = [p for p in read_vn_points(settings.VN_POINTS_CSV)
              if p.point in settings.BENDING_POINTS]
    out = settings.BENDING_DIR
    out.mkdir(parents=True, exist_ok=True)

    results = [compute_point(database, p) for p in points]
    for result in results:
        write_point(result, out / f"{result.point.name}.txt")
    envelopes: dict[tuple[str, float], list[PointResult]] = {}
    for result in results:
        envelopes.setdefault((result.point.mass, result.point.altitude_m), []).append(result)
    for (mass, altitude), group in envelopes.items():
        plot_envelope(group, out / f"envelope_{mass}_{altitude:.0f}m.pdf")
    plot_worst(results, out / "worst_cases.pdf")
    write_summary(results, out / "summary.txt")

    for positive, name in ((True, "worst_positive.txt"), (False, "worst_negative.txt")):
        worst = _worst(results, positive)[0]
        write_point(worst, out / name)
        by_root = max((r for r in results if (r.point.n > 0.0) == positive),
                      key=lambda r: abs(r.root_moment_nm))
        logger.info(
            "worst %s: %s (delta* = %.1f kN m^3, M(0) = %.1f kN m)",
            "positive" if positive else "negative", worst.point.name,
            worst.delta_star / 1e3, worst.root_moment_nm / 1e3,
        )
        if by_root is not worst:
            logger.warning(
                "the largest root moment of this sign is %s (M(0) = %.1f kN m), "
                "not the delta* worst case", by_root.point.name, by_root.root_moment_nm / 1e3,
            )
        if positive:
            write_point(worst, settings.OUT_DIR / settings.WP42_MOMENT_FILE)
    logger.info("Wrote %d points, plots and summary to %s", len(results), out)


if __name__ == "__main__":
    main()
