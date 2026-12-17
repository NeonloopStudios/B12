# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Javier Cortina Galindo
# Created: 2026-12-15
"""WP5.1: minimum-mass sizing sweep of the wingbox internal structure.

The skin thickness and the stringer leg length are swept. For each pair, the
other variables follow from the failure cases:

* web thickness: web shear buckling and shear strength,
* stringers per zone: skin buckling, compression and tension strength,
* rib positions: stringer column buckling.

The column allowable is proportional to 1 / s^2. Thus a rib pitch
s = C / sqrt(sigma), with sigma the stress at the inboard rib of the bay, gives
the same column margin in all bays. The sweep uses the fewest bays in each zone.
It then multiplies all pitches of the zone by one factor f <= 1, so that the last
bay ends at the zone border. The column margin of the zone is 1 / f^2.

A design passes a failure case if the applied stress at ultimate load is not more
than the allowable stress. With D = pi^2 E / (12 (1 - nu^2)), the allowables are:

1. web shear buckling:    tau_cr = k_s D (t / h)^2
2. skin buckling:         sigma_cr = k_c D (t / b)^2
3. stringer column:       sigma_cr = K pi^2 E I / (A s^2)
4. compression strength:  F_cy
5. tension strength:      F_ty
6. web shear strength:    F_su

Assumptions:

* k_s = 5.35 and k_c = 4 are the minima over all rib pitches: conservative. Thus
  the rib pitch affects only the stringer columns.
* The stringers are equal-leg L-sections (leg a, thickness t = a / r). The column
  bends about the axis parallel to the skin, with I / A of the exact L-section.
  The area is the exact A = (2 a - t) t: the corner counts once.
* Local buckling (crippling) of the stringer legs is not checked.
* The largest shear force and the largest torque of all load cases act together,
  and their web shear flows add: conservative.
* Both skins have the same thickness and stringers. Both spars have the same
  web thickness. The stringer count is constant in each spanwise zone. There is
  a rib at each zone border, and the engine must be at a zone border. A rib at
  the fuselage side is not enforced.
* The rib pitch is not more than a fixed limit. The limit sets the pitch near the
  tip, where the stress goes to zero, and in designs without stringers.
* The loads do not change with the structural mass.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from wp51.config import InternalSpar, StringerZone, WingboxOption, WP51Config
from wp51.margin_of_safety import column_buckling_stress
from wp51.normal_stress import BendingMomentTable, section_normal_stress
from wp51.section import (
    CrossSectionGeometry,
    FloatArray,
    StepSide,
    build_cross_section,
    section_properties_at,
)
from wp51.spar_buckling import critical_buckling_stress

IntArray = NDArray[np.int64]

SUPPORTED_SCHEMA_VERSION: Final[int] = 1
TORQUE_SCHEMA: Final[str] = "# schema: wp41.torque.v1"
_Y_TOL_M: Final[float] = 1.0e-5
_REL_TOL: Final[float] = 1.0e-9
_RIB_TOL_M: Final[float] = 1.0e-9
_BISECTION_STEPS: Final[int] = 40


def _require_positive(name: str, value: float) -> None:
    """Raise ValueError unless value is finite and > 0."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value}")


@dataclass(frozen=True)
class GridRange:
    """Evenly spaced sweep values, both ends included.

    Attributes:
        start: First value (> 0).
        stop: Last value (>= start).
        step: Spacing (> 0). ``stop - start`` must be a multiple of it.
    """

    start: float
    stop: float
    step: float

    def __post_init__(self) -> None:
        _require_positive("start", self.start)
        _require_positive("step", self.step)
        if not (math.isfinite(self.stop) and self.stop >= self.start):
            raise ValueError(f"stop ({self.stop}) must be >= start ({self.start})")
        n_steps = (self.stop - self.start) / self.step
        if not abs(n_steps - round(n_steps)) < 1.0e-6:
            raise ValueError(
                f"stop - start ({self.stop - self.start}) must be a multiple of "
                f"step ({self.step})"
            )

    def values(self) -> FloatArray:
        """Return all values of the range, in increasing order."""
        count = round((self.stop - self.start) / self.step) + 1
        return self.start + self.step * np.arange(count, dtype=np.float64)


@dataclass(frozen=True)
class SizingConstants:
    """Fixed assumptions of the sizing.

    Attributes:
        k_shear: Web shear buckling coefficient k_s [-].
        k_skin: Skin compressive buckling coefficient k_c [-].
        column_fixity: Column end-fixity coefficient K [-] (1 = pinned).
        shear_peak_factor: Peak over average transverse shear stress [-].
        stringer_leg_ratio: Stringer leg length over thickness a / t [-].
        rib_thickness_m: Thickness of a solid rib [m].
        rib_pitch_limit_m: Largest permitted rib pitch [m].
    """

    k_shear: float
    k_skin: float
    column_fixity: float
    shear_peak_factor: float
    stringer_leg_ratio: float
    rib_thickness_m: float
    rib_pitch_limit_m: float

    def __post_init__(self) -> None:
        _require_positive("k_shear", self.k_shear)
        _require_positive("k_skin", self.k_skin)
        _require_positive("column_fixity", self.column_fixity)
        _require_positive("shear_peak_factor", self.shear_peak_factor)
        _require_positive("stringer_leg_ratio", self.stringer_leg_ratio)
        _require_positive("rib_thickness_m", self.rib_thickness_m)
        _require_positive("rib_pitch_limit_m", self.rib_pitch_limit_m)


@dataclass(frozen=True)
class SizingConcept:
    """One structural concept of the sweep.

    Attributes:
        name: Identifier.
        description: Short description of the layout.
        skin_thickness_m: Swept skin thicknesses [m].
        stringer_leg_m: Swept stringer leg lengths [m], or None for no stringers.
        internal_web_xc: Chordwise positions x/c of the internal webs.
        internal_web_thickness_m: Fixed internal web thickness [m], or None to
            size it together with the spars.
        option_stringer_limits: Stringer limits per skin of the design options to
            report. Each limit gives the lightest design that respects it.
    """

    name: str
    description: str
    skin_thickness_m: GridRange
    stringer_leg_m: GridRange | None
    internal_web_xc: tuple[float, ...]
    internal_web_thickness_m: float | None
    option_stringer_limits: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("concept name must be non-empty")
        if self.internal_web_thickness_m is not None:
            _require_positive("internal_web_thickness_m", self.internal_web_thickness_m)


@dataclass(frozen=True)
class SensitivityConfig:
    """Alternative constants, changed one at a time for one concept.

    Attributes:
        concept: Name of the concept.
        rib_thickness_m: Alternative rib thicknesses [m].
        stringer_leg_ratio: Alternative a / t ratios [-].
        column_fixity: Alternative end-fixity coefficients [-].
    """

    concept: str
    rib_thickness_m: tuple[float, ...]
    stringer_leg_ratio: tuple[float, ...]
    column_fixity: tuple[float, ...]


@dataclass(frozen=True)
class SizingConfig:
    """Validated contents of ``sizing_sweep.json``.

    Attributes:
        constants: Fixed assumptions.
        zone_starts_m: Inboard end of each spanwise zone [m], from 0.
        max_stringers_per_skin: Upper limit of the stringer search.
        stations_per_zone: Span stations in each zone.
        web_thickness_m: Available web thicknesses [m].
        concepts: Structural concepts.
        sensitivity: Sensitivity study settings.
    """

    constants: SizingConstants
    zone_starts_m: tuple[float, ...]
    max_stringers_per_skin: int
    stations_per_zone: int
    web_thickness_m: GridRange
    concepts: tuple[SizingConcept, ...]
    sensitivity: SensitivityConfig

    def __post_init__(self) -> None:
        starts = self.zone_starts_m
        if not (len(starts) > 0 and starts[0] == 0.0):
            raise ValueError(f"zone_starts_m must start at 0: {starts}")
        if not all(b > a for a, b in zip(starts, starts[1:], strict=False)):
            raise ValueError(f"zone_starts_m must increase strictly: {starts}")
        if not self.max_stringers_per_skin >= 1:
            raise ValueError(
                f"max_stringers_per_skin must be >= 1: {self.max_stringers_per_skin}"
            )
        if not self.stations_per_zone >= 2:
            raise ValueError(
                f"stations_per_zone must be >= 2: {self.stations_per_zone}"
            )
        names = [concept.name for concept in self.concepts]
        if not (names and len(set(names)) == len(names)):
            raise ValueError(f"concept names must be present and unique: {names}")
        if self.sensitivity.concept not in names:
            raise ValueError(f"unknown sensitivity concept: {self.sensitivity.concept}")


def _parse_range(raw: dict[str, float]) -> GridRange:
    """Make a GridRange from its JSON object."""
    return GridRange(float(raw["start"]), float(raw["stop"]), float(raw["step"]))


def load_sizing_config(path: Path) -> SizingConfig:
    """Load and validate ``sizing_sweep.json``.

    Args:
        path: Path of the JSON file.

    Returns:
        Validated configuration.

    Raises:
        FileNotFoundError: If the file cannot be read.
        ValueError: If the JSON or a field is not valid.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"Could not read sizing config {path}") from exc
    try:
        raw = json.loads(text)
        if raw["schema_version"] != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {raw['schema_version']}")
        constants = SizingConstants(
            **{key: float(value) for key, value in raw["constants"].items()}
        )
        concepts = tuple(
            SizingConcept(
                name=str(item["name"]),
                description=str(item["description"]),
                skin_thickness_m=_parse_range(item["skin_thickness_m"]),
                stringer_leg_m=(
                    None
                    if item["stringer_leg_m"] is None
                    else _parse_range(item["stringer_leg_m"])
                ),
                internal_web_xc=tuple(float(x) for x in item["internal_web_xc"]),
                internal_web_thickness_m=(
                    None
                    if item["internal_web_thickness_m"] is None
                    else float(item["internal_web_thickness_m"])
                ),
                option_stringer_limits=tuple(
                    int(x) for x in item["option_stringer_limits"]
                ),
            )
            for item in raw["concepts"]
        )
        sens = raw["sensitivity"]
        return SizingConfig(
            constants=constants,
            zone_starts_m=tuple(float(x) for x in raw["zone_starts_m"]),
            max_stringers_per_skin=int(raw["max_stringers_per_skin"]),
            stations_per_zone=int(raw["stations_per_zone"]),
            web_thickness_m=_parse_range(raw["web_thickness_m"]),
            concepts=concepts,
            sensitivity=SensitivityConfig(
                concept=str(sens["concept"]),
                rib_thickness_m=tuple(float(x) for x in sens["rib_thickness_m"]),
                stringer_leg_ratio=tuple(float(x) for x in sens["stringer_leg_ratio"]),
                column_fixity=tuple(float(x) for x in sens["column_fixity"]),
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid sizing config {path}: {exc!r}") from exc


@dataclass(frozen=True)
class TorqueTable:
    """Limit torque along the half-span. Equal stations mark a point-load jump.

    Attributes:
        case_name: Load case identifier.
        y_m: Non-decreasing span stations [m], shape (N,).
        torque_limit_nm: Limit torque [N m], shape (N,).
    """

    case_name: str
    y_m: FloatArray
    torque_limit_nm: FloatArray

    def __post_init__(self) -> None:
        if not (self.y_m.ndim == 1 and self.y_m.size >= 2):
            raise ValueError("y_m must be 1D with at least 2 stations")
        if self.torque_limit_nm.shape != self.y_m.shape:
            raise ValueError(
                f"torque shape {self.torque_limit_nm.shape} must be {self.y_m.shape}"
            )
        if not (
            np.all(np.isfinite(self.y_m)) and np.all(np.isfinite(self.torque_limit_nm))
        ):
            raise ValueError("torque table must contain only finite values")
        if not np.all(np.diff(self.y_m) >= 0.0):
            raise ValueError("y_m must not decrease")

    def abs_torque_at(self, y_m: FloatArray) -> FloatArray:
        """Return |T| [N m] at each station; at a jump, the larger side.

        Args:
            y_m: Span stations [m], inside the table range.

        Returns:
            Torque magnitude, same shape as ``y_m``.

        Raises:
            ValueError: If a station is outside the table.
        """
        _check_range(y_m, self.y_m, self.case_name)
        torque = np.abs(np.interp(y_m, self.y_m, self.torque_limit_nm))
        jumps = self.y_m[1:][np.diff(self.y_m) <= 0.0]
        for jump in jumps:
            here = np.abs(self.y_m - jump) <= _Y_TOL_M
            peak = float(np.max(np.abs(self.torque_limit_nm[here])))
            torque[np.abs(y_m - jump) <= _Y_TOL_M] = peak
        return np.asarray(torque, dtype=np.float64)


def load_wp4_torque_table(path: Path, case_name: str) -> TorqueTable:
    """Load a WP4.1 ``torque.csv`` (schema wp41.torque.v1).

    Args:
        path: Path of the CSV file.
        case_name: Load case identifier.

    Returns:
        Validated limit torque table.

    Raises:
        FileNotFoundError: If the file cannot be read.
        ValueError: If the schema, the columns or a number is not valid.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"Could not read torque file {path}") from exc
    if not (lines and lines[0].strip() == TORQUE_SCHEMA):
        raise ValueError(f"{path}: first line must be {TORQUE_SCHEMA!r}")
    body = [line for line in lines if line.strip() and not line.startswith("#")]
    if not (body and body[0].strip() == "y_m,t_prime_nmpm,torque_nm"):
        raise ValueError(f"{path}: unexpected columns {body[:1]}")
    data = np.array([row.split(",") for row in body[1:]], dtype=np.float64)
    if not (data.ndim == 2 and data.shape[1] == 3):
        raise ValueError(f"{path}: expected 3 columns, got shape {data.shape}")
    return TorqueTable(case_name, data[:, 0].copy(), data[:, 2].copy())


def _check_range(y_m: FloatArray, table_y_m: FloatArray, name: str) -> None:
    """Raise ValueError if a station is outside the load table."""
    low, high = float(table_y_m[0]) - _Y_TOL_M, float(table_y_m[-1]) + _Y_TOL_M
    if not (np.all(y_m >= low) and np.all(y_m <= high)):
        raise ValueError(
            f"stations [{y_m.min()}, {y_m.max()}] outside table {name} [{low}, {high}]"
        )


@dataclass(frozen=True)
class SpanMesh:
    """Span stations, grouped in the spanwise zones.

    Each zone includes both its ends. Thus a zone border has two rows: the
    "left" (inboard) and the "right" (outboard) limit of a step.

    Attributes:
        y_m: Station of each row [m], shape (K,).
        sides: Step limit of each row, length K.
        zone: Zone index of each row, shape (K,).
        zone_edges_m: Zone borders, root and tip included [m], shape (S + 1,).
    """

    y_m: FloatArray
    sides: tuple[StepSide, ...]
    zone: IntArray
    zone_edges_m: FloatArray


@dataclass(frozen=True)
class SizingProblem:
    """All inputs that are the same for every design of the sweep.

    Attributes:
        wingbox: WP5.1 planform, material, profile and safety factor.
        sizing: Sweep settings.
        mesh: Span stations.
        moments_limit_nm: Limit bending moment per case and row, shape (C, K).
        case_names: Bending case names, length C.
        shear_ult_n: Largest ultimate |V| of all cases per row, shape (K,).
        torque_ult_nm: Largest ultimate |T| of all cases per row, shape (K,).
    """

    wingbox: WP51Config
    sizing: SizingConfig
    mesh: SpanMesh
    moments_limit_nm: FloatArray
    case_names: tuple[str, ...]
    shear_ult_n: FloatArray
    torque_ult_nm: FloatArray


@dataclass(frozen=True)
class WebThickness:
    """Thickness of the webs.

    Attributes:
        spar_m: Front and rear spar web thickness [m].
        internal_m: Internal web thickness [m], 0 if there are no internal webs.
    """

    spar_m: float
    internal_m: float


@dataclass(frozen=True)
class MassBreakdown:
    """Wingbox mass of both wings [kg].

    Attributes:
        skins_kg: Top and bottom skins.
        webs_kg: Spars and internal webs.
        stringers_kg: Stringers on both skins.
        ribs_kg: Solid ribs.
    """

    skins_kg: float
    webs_kg: float
    stringers_kg: float
    ribs_kg: float

    @property
    def total_kg(self) -> float:
        """Sum of all parts [kg]."""
        return self.skins_kg + self.webs_kg + self.stringers_kg + self.ribs_kg


@dataclass(frozen=True)
class SizedDesign:
    """One sized design.

    Attributes:
        concept: Concept that the design belongs to.
        t_skin_m: Skin thickness [m].
        webs: Web thicknesses.
        stringer_leg_m: Stringer leg length a [m], 0 without stringers.
        stringer_counts: Stringers per skin in each zone, root to tip.
        rib_y_m: Rib positions [m], root and tip included.
        mass: Mass breakdown.
    """

    concept: SizingConcept
    t_skin_m: float
    webs: WebThickness
    stringer_leg_m: float
    stringer_counts: tuple[int, ...]
    rib_y_m: tuple[float, ...]
    mass: MassBreakdown


@dataclass(frozen=True)
class _Bending:
    """Largest bending stresses [Pa] and panel widths [m], one value per row."""

    top_comp: FloatArray
    bot_comp: FloatArray
    tension: FloatArray
    stringer_comp: FloatArray
    top_width: FloatArray
    bot_width: FloatArray


def stringer_area(leg_m: float, leg_ratio: float) -> float:
    """Area of an equal-leg L-stringer, A = (2 a - t) t with t = a / r.

    Args:
        leg_m: Leg length a [m].
        leg_ratio: Leg length over thickness r, > 1 [-].

    Returns:
        Cross-sectional area [m^2].

    Raises:
        ValueError: If leg_m is not positive or leg_ratio is not more than 1.
    """
    _require_positive("leg_m", leg_m)
    if not leg_ratio > 1.0:
        raise ValueError(f"leg_ratio must be > 1, got {leg_ratio}")
    thickness = leg_m / leg_ratio
    return (2.0 * leg_m - thickness) * thickness


def max_rib_pitch(
    stress_pa: float,
    leg_m: float,
    leg_ratio: float,
    fixity: float,
    youngs_modulus_pa: float,
) -> float:
    """Largest rib pitch without column buckling, s = pi sqrt(K E I / (A sigma)).

    Euler column. I is about the axis of the L-section parallel to the skin.

    Args:
        stress_pa: Compressive stress in the stringer, >= 0 [Pa].
        leg_m: Leg length a [m].
        leg_ratio: Leg length over thickness r, > 1 [-].
        fixity: End-fixity coefficient K [-].
        youngs_modulus_pa: Young's modulus E [Pa].

    Returns:
        Rib pitch [m]; infinite for zero stress.

    Raises:
        ValueError: If stress_pa is negative or another input is not positive.
    """
    _require_positive("leg_m", leg_m)
    _require_positive("leg_ratio", leg_ratio)
    _require_positive("fixity", fixity)
    _require_positive("youngs_modulus_pa", youngs_modulus_pa)
    if not stress_pa >= 0.0:
        raise ValueError(f"stress_pa must be >= 0, got {stress_pa}")
    if stress_pa == 0.0:
        return math.inf
    # sigma_cr is proportional to 1 / s^2: scale from a column of 1 m.
    unit_stress = column_buckling_stress(
        fixity, youngs_modulus_pa, leg_m, leg_m / leg_ratio, 1.0
    )
    return math.sqrt(unit_stress / stress_pa)


def torsion_web_flows(geometry: CrossSectionGeometry) -> FloatArray:
    """Web shear flows for a torque of 1 N m (Bredt-Batho, N >= 1 cells).

    The unknowns are the cell flows q_k and G dtheta/dy, from:
    T = sum(2 A_k q_k), and the same twist rate in all cells,
    G dtheta/dy = (1 / (2 A_k)) * closed integral of q ds / t.

    Args:
        geometry: Cross-section.

    Returns:
        Net shear flow magnitude of each web [1/m], front to rear, shape (N + 1,).
    """
    n_cells = geometry.n_cells
    webs = geometry.spar_heights_m / geometry.spar_thicknesses_m
    skins = (
        geometry.cell_top_lengths_m / geometry.t_skin_top_m
        + geometry.cell_bot_lengths_m / geometry.t_skin_bot_m
    )
    double_area = 2.0 * geometry.cell_areas_m2
    matrix = np.zeros((n_cells + 1, n_cells + 1), dtype=np.float64)
    cells = np.arange(n_cells)
    matrix[cells, cells] = webs[:-1] + webs[1:] + skins
    matrix[cells[1:], cells[:-1]] = -webs[1:-1]
    matrix[cells[:-1], cells[1:]] = -webs[1:-1]
    matrix[:-1, -1] = -double_area
    matrix[-1, :-1] = double_area
    rhs = np.zeros(n_cells + 1, dtype=np.float64)
    rhs[-1] = 1.0
    cell_flows = np.linalg.solve(matrix, rhs)[:-1]
    return np.abs(np.diff(cell_flows, prepend=0.0, append=0.0))


def build_problem(
    wingbox: WP51Config,
    sizing: SizingConfig,
    bending: tuple[BendingMomentTable, ...],
    torque: tuple[TorqueTable, ...],
) -> SizingProblem:
    """Make the span mesh and put all loads on it.

    Ribs are mandatory at the zone borders: the root, each zone start and the tip.

    Args:
        wingbox: WP5.1 wingbox configuration.
        sizing: Sweep settings.
        bending: Limit bending-moment and shear tables.
        torque: Limit torque tables.

    Returns:
        Inputs of the sweep.

    Raises:
        ValueError: If there is no bending or torque table, if a table does not
            cover the half-span, if a zone starts outside the half-span, or if the
            engine is not at a zone border.
    """
    if not (bending and torque):
        raise ValueError("need at least one bending table and one torque table")
    plan = wingbox.planform
    starts = sizing.zone_starts_m
    if not starts[-1] < plan.half_span_m:
        raise ValueError(f"zone starts {starts} must be < b/2 = {plan.half_span_m}")
    if not any(abs(start - plan.engine_y_m) <= _Y_TOL_M for start in starts):
        raise ValueError(
            f"engine at {plan.engine_y_m} m must be at a zone start, got {starts}"
        )
    edges = np.array([*starts, plan.half_span_m], dtype=np.float64)
    n_rows, n_zones = sizing.stations_per_zone, edges.size - 1
    sides: list[StepSide] = ["right"] * (n_rows - 1)
    sides.append("left")
    mesh = SpanMesh(
        y_m=np.linspace(edges[:-1], edges[1:], n_rows, axis=1).ravel(),
        sides=tuple(sides * n_zones),
        zone=np.repeat(np.arange(n_zones, dtype=np.int64), n_rows),
        zone_edges_m=edges,
    )
    for table in bending:
        _check_range(mesh.y_m, table.y_m, table.case_name)
    shear = [np.abs(np.interp(mesh.y_m, t.y_m, t.shear_limit_n)) for t in bending]
    factor = wingbox.safety_factor
    return SizingProblem(
        wingbox=wingbox,
        sizing=sizing,
        mesh=mesh,
        moments_limit_nm=np.stack(
            [np.interp(mesh.y_m, t.y_m, t.moment_limit_nm) for t in bending]
        ),
        case_names=tuple(t.case_name for t in bending),
        shear_ult_n=factor * np.max(np.stack(shear), axis=0),
        torque_ult_nm=factor
        * np.max(np.stack([t.abs_torque_at(mesh.y_m) for t in torque]), axis=0),
    )


def design_option(
    problem: SizingProblem,
    concept: SizingConcept,
    t_skin_m: float,
    webs: WebThickness,
    leg_m: float,
    counts: tuple[int, ...],
) -> WingboxOption:
    """Express a design as a WingboxOption for the section and stress modules.

    Args:
        problem: Inputs of the sweep.
        concept: Structural concept.
        t_skin_m: Skin thickness [m].
        webs: Web thicknesses.
        leg_m: Stringer leg length [m], 0 without stringers.
        counts: Stringers per skin: one value per zone, or one for the full span.

    Returns:
        Wingbox option. Internal webs do not carry bending (WP4 assumption 2.8).
    """
    ratio = problem.sizing.constants.stringer_leg_ratio
    half_span = problem.wingbox.planform.half_span_m
    starts = problem.sizing.zone_starts_m[: len(counts)]
    return WingboxOption(
        name=concept.name,
        description=concept.description,
        t_skin_top_m=t_skin_m,
        t_skin_bot_m=t_skin_m,
        t_front_spar_m=webs.spar_m,
        t_rear_spar_m=webs.spar_m,
        stringer_zones=tuple(
            StringerZone(start / half_span, count)
            for start, count in zip(starts, counts, strict=True)
        ),
        stringer_area_m2=stringer_area(leg_m, ratio) if leg_m > 0.0 else 0.0,
        internal_spars=tuple(
            InternalSpar(xc, webs.internal_m) for xc in concept.internal_web_xc
        ),
        include_internal_spars_in_bending=False,
    )


def _is_within(applied: FloatArray, allowable: FloatArray | float) -> bool:
    """True if no applied stress is more than its allowable stress."""
    return bool(np.all(applied <= np.asarray(allowable) * (1.0 + _REL_TOL)))


def _webs_pass(problem: SizingProblem, option: WingboxOption) -> bool:
    """Check web shear buckling and shear strength of all webs at all rows.

    All webs have the same transverse shear stress, k_v V / sum(h t). The box is
    self-similar: heights scale with c and torsion flows with 1 / c^2.
    """
    cfg, constants = problem.wingbox, problem.sizing.constants
    root = build_cross_section(cfg.planform, cfg.profile, option, 0.0)
    half_span = cfg.planform.half_span_m
    scale = 1.0 - (1.0 - cfg.planform.taper) * problem.mesh.y_m / half_span
    thickness = root.spar_thicknesses_m
    root_area = float(np.sum(root.spar_heights_m * thickness))
    tau_shear = constants.shear_peak_factor * problem.shear_ult_n / (root_area * scale)
    tau_torsion = np.outer(
        torsion_web_flows(root) / thickness, problem.torque_ult_nm / scale**2
    )
    tau = tau_shear + tau_torsion
    material = cfg.material
    tau_cr = np.stack(
        [
            critical_buckling_stress(
                constants.k_shear,
                material.youngs_modulus_pa,
                material.poissons_ratio,
                float(t),
                float(h) * scale,
            )
            for t, h in zip(thickness, root.spar_heights_m, strict=True)
        ]
    )
    return _is_within(tau, tau_cr) and _is_within(tau, material.shear_ultimate_pa)


def size_webs(
    problem: SizingProblem, concept: SizingConcept, t_skin_m: float
) -> WebThickness | None:
    """Find the lightest web thicknesses that pass web buckling and strength.

    Args:
        problem: Inputs of the sweep.
        concept: Structural concept.
        t_skin_m: Skin thickness [m]. It changes the torsion flows of a
            multi-cell box.

    Returns:
        Web thicknesses, or None if no available thickness passes.
    """
    gauges = problem.sizing.web_thickness_m.values()
    has_internal = len(concept.internal_web_xc) > 0
    if not has_internal:
        internal = np.zeros(1, dtype=np.float64)
    elif concept.internal_web_thickness_m is not None:
        internal = np.array([concept.internal_web_thickness_m], dtype=np.float64)
    else:
        internal = gauges

    best: WebThickness | None = None
    best_area = math.inf
    cfg = problem.wingbox
    for t_internal in internal:
        for t_spar in gauges:
            webs = WebThickness(float(t_spar), float(t_internal))
            option = design_option(problem, concept, t_skin_m, webs, 0.0, (0,))
            root = build_cross_section(cfg.planform, cfg.profile, option, 0.0)
            area = float(np.sum(root.spar_heights_m * root.spar_thicknesses_m))
            if area >= best_area:
                break
            if _webs_pass(problem, option):
                best, best_area = webs, area
                break
    return best


def _bending_response(
    problem: SizingProblem, option: WingboxOption, rows: IntArray
) -> _Bending:
    """Largest bending stresses of all load cases at the given mesh rows."""
    cfg, mesh = problem.wingbox, problem.mesh
    data = np.empty((rows.size, 6), dtype=np.float64)
    for i, row in enumerate(rows):
        side = mesh.sides[row]
        properties = section_properties_at(
            cfg.planform, cfg.profile, option, float(mesh.y_m[row]), side=side
        )
        cases = [
            section_normal_stress(
                properties,
                float(moment),
                safety_factor=cfg.safety_factor,
                case_name=name,
                side=side,
            )
            for name, moment in zip(
                problem.case_names, problem.moments_limit_nm[:, row], strict=True
            )
        ]
        data[i] = (
            max(case.top_skin_max_comp_pa for case in cases),
            max(case.bot_skin_max_comp_pa for case in cases),
            max(case.max_tension_pa for case in cases),
            max(case.max_stringer_comp_pa for case in cases),
            properties.geometry.top_panel_widths_m.max(),
            properties.geometry.bot_panel_widths_m.max(),
        )
    return _Bending(*(data[:, k].copy() for k in range(6)))


def _bending_passes(
    problem: SizingProblem, t_skin_m: float, bending: _Bending
) -> bool:
    """Check skin buckling, compression strength and tension strength."""
    material = problem.wingbox.material
    skins_pass = all(
        _is_within(
            stress,
            critical_buckling_stress(
                problem.sizing.constants.k_skin,
                material.youngs_modulus_pa,
                material.poissons_ratio,
                t_skin_m,
                width,
            ),
        )
        for width, stress in (
            (bending.top_width, bending.top_comp),
            (bending.bot_width, bending.bot_comp),
        )
    )
    compression = np.maximum(bending.top_comp, bending.bot_comp)
    return (
        skins_pass
        and _is_within(compression, material.compressive_yield_pa)
        and _is_within(bending.tension, material.tensile_yield_pa)
    )


def _size_stringers(
    problem: SizingProblem,
    concept: SizingConcept,
    t_skin_m: float,
    webs: WebThickness,
    leg_m: float,
) -> tuple[tuple[int, ...], FloatArray] | None:
    """Fewest stringers per zone, and the stringer stress [Pa] at each mesh row.

    The zones are sized from the tip to the root, so the count never increases
    to the tip. All counts are tried in order, because internal webs can make
    the widest panel wider when a stringer is added.
    """
    mesh = problem.mesh
    n_zones = len(problem.sizing.zone_starts_m)
    limit = problem.sizing.max_stringers_per_skin if leg_m > 0.0 else 0
    stress = np.zeros(mesh.y_m.size, dtype=np.float64)
    counts = [0] * n_zones
    minimum = 0
    for zone in reversed(range(n_zones)):
        rows = np.flatnonzero(mesh.zone == zone)
        for count in range(minimum, limit + 1):
            option = design_option(problem, concept, t_skin_m, webs, leg_m, (count,))
            # The first row is usually critical: test it first to save time.
            for subset in (rows[:1], rows):
                bending = _bending_response(problem, option, subset)
                passed = _bending_passes(problem, t_skin_m, bending)
                if not passed:
                    break
            if passed:
                stress[rows] = bending.stringer_comp
                counts[zone] = minimum = count
                break
        else:
            return None
    return tuple(counts), stress


def _march_ribs(y_m: FloatArray, stress_pa: FloatArray, constant: float) -> list[float]:
    """Ribs from y_m[0] to y_m[-1] with the pitch constant / sqrt(stress)."""
    end = float(y_m[-1])
    ribs = [float(y_m[0])]
    while ribs[-1] < end:
        stress = float(np.interp(ribs[-1], y_m, stress_pa))
        rib = ribs[-1] + constant / math.sqrt(stress)
        ribs.append(rib if rib < end - _RIB_TOL_M else end)
    return ribs


def rib_stations(
    y_m: FloatArray, stress_pa: FloatArray, constant: float, pitch_limit_m: float
) -> FloatArray:
    """Rib positions in one zone, with the same column margin in all bays.

    The pitch is s = f min(C / sqrt(stress), limit), with the stress at the
    inboard rib of the bay. The bays are the fewest possible (f = 1). Then f is
    the smallest factor with the same number of bays, found by bisection.

    Args:
        y_m: Stations of the zone, increasing, shape (K,) [m].
        stress_pa: Compressive stringer stress at y_m, >= 0, shape (K,) [Pa].
        constant: C, the largest pitch at a stress of 1 Pa [m Pa^0.5].
        pitch_limit_m: Largest permitted pitch [m].

    Returns:
        Rib positions [m], both zone ends included.

    Raises:
        ValueError: If constant or pitch_limit_m is not positive, or a stress
            is negative.
    """
    _require_positive("constant", constant)
    _require_positive("pitch_limit_m", pitch_limit_m)
    if not np.all(stress_pa >= 0.0):
        raise ValueError(f"stress_pa must be >= 0, got {stress_pa}")
    # Use the largest stress from each station to the zone end. Thus the stress
    # at the inboard rib is the largest stress of the bay.
    highest = np.maximum.accumulate(stress_pa[::-1])[::-1]
    # At this stress the pitch is equal to the limit.
    highest = np.maximum(highest, (constant / pitch_limit_m) ** 2)

    n_ribs = len(_march_ribs(y_m, highest, constant))
    low, high = 0.0, 1.0
    for _ in range(_BISECTION_STEPS):
        factor = 0.5 * (low + high)
        if len(_march_ribs(y_m, highest, factor * constant)) <= n_ribs:
            high = factor
        else:
            low = factor
    return np.array(_march_ribs(y_m, highest, high * constant), dtype=np.float64)


def _size_ribs(
    problem: SizingProblem, leg_m: float, stringer_stress_pa: FloatArray
) -> tuple[float, ...]:
    """Positions of the fewest ribs without stringer column buckling."""
    mesh, constants = problem.mesh, problem.sizing.constants
    constant = 1.0  # No stringers: the stress is zero and the limit sets the pitch.
    if leg_m > 0.0:
        constant = max_rib_pitch(
            1.0,
            leg_m,
            constants.stringer_leg_ratio,
            constants.column_fixity,
            problem.wingbox.material.youngs_modulus_pa,
        )
    ribs = [0.0]
    for zone in range(mesh.zone_edges_m.size - 1):
        rows = mesh.zone == zone
        stations = rib_stations(
            mesh.y_m[rows],
            stringer_stress_pa[rows],
            constant,
            constants.rib_pitch_limit_m,
        )
        ribs += stations[1:].tolist()
    return tuple(ribs)


def bays_per_zone(mesh: SpanMesh, rib_y_m: tuple[float, ...]) -> tuple[int, ...]:
    """Count the rib bays in each zone.

    Args:
        mesh: Span mesh.
        rib_y_m: Rib positions [m], with a rib at each zone border.

    Returns:
        Number of bays in each zone, root to tip.
    """
    borders = np.searchsorted(np.array(rib_y_m), mesh.zone_edges_m)
    return tuple(np.diff(borders).tolist())


def _bay_stress_and_pitch(
    mesh: SpanMesh, rib_y_m: tuple[float, ...], stress_pa: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Largest stress [Pa] and length [m] of each rib bay."""
    largest: list[float] = []
    for inboard, outboard in zip(rib_y_m[:-1], rib_y_m[1:], strict=True):
        zone = int(np.searchsorted(mesh.zone_edges_m, inboard, side="right")) - 1
        rows = mesh.zone == zone
        y, stress = mesh.y_m[rows], stress_pa[rows]
        at_ribs = np.interp([inboard, outboard], y, stress)
        inside = stress[(y > inboard) & (y < outboard)]
        largest.append(float(np.concatenate([at_ribs, inside]).max()))
    return np.array(largest, dtype=np.float64), np.diff(np.array(rib_y_m))


def design_mass(
    problem: SizingProblem, option: WingboxOption, rib_y_m: tuple[float, ...]
) -> MassBreakdown:
    """Wingbox mass of both wings.

    Skin and web areas are linear in y, so one trapezoid per zone is exact. The
    root rib is shared by the two wings: half of it belongs to each wing.

    Args:
        problem: Inputs of the sweep.
        option: Wingbox design.
        rib_y_m: Rib positions [m], root and tip included.

    Returns:
        Mass breakdown [kg].
    """
    cfg, constants = problem.wingbox, problem.sizing.constants
    plan = cfg.planform
    root = build_cross_section(plan, cfg.profile, option, 0.0)
    mean_scale = 0.5 * (1.0 + plan.taper)
    skin_area = (
        root.top_skin_length_m * root.t_skin_top_m
        + root.bot_skin_length_m * root.t_skin_bot_m
    )
    web_area = float(np.sum(root.spar_heights_m * root.spar_thicknesses_m))
    borders = [zone.eta_start * plan.half_span_m for zone in option.stringer_zones]
    lengths = np.diff([*borders, plan.half_span_m])
    counts = [zone.count_per_skin for zone in option.stringer_zones]
    stringer_volume = 2.0 * option.stringer_area_m2 * float(np.dot(counts, lengths))

    ribs = np.array(rib_y_m, dtype=np.float64)
    scale = 1.0 - (1.0 - plan.taper) * ribs / plan.half_span_m
    share = np.ones(ribs.size, dtype=np.float64)
    share[0] = 0.5
    rib_volume = (
        constants.rib_thickness_m
        * root.total_enclosed_area_m2
        * float(np.sum(share * scale**2))
    )
    both = 2.0 * cfg.material.density_kgm3
    return MassBreakdown(
        skins_kg=both * skin_area * mean_scale * plan.half_span_m,
        webs_kg=both * web_area * mean_scale * plan.half_span_m,
        stringers_kg=both * stringer_volume,
        ribs_kg=both * rib_volume,
    )


def sweep_concept(
    problem: SizingProblem, concept: SizingConcept
) -> tuple[SizedDesign, ...]:
    """Size every skin thickness and stringer leg length of one concept.

    Args:
        problem: Inputs of the sweep.
        concept: Structural concept.

    Returns:
        All designs that pass every failure case, lightest first. Empty if no
        design passes.
    """
    legs = (
        np.zeros(1, dtype=np.float64)
        if concept.stringer_leg_m is None
        else concept.stringer_leg_m.values()
    )
    designs: list[SizedDesign] = []
    for t_skin in concept.skin_thickness_m.values().tolist():
        webs = size_webs(problem, concept, t_skin)
        if webs is None:
            continue
        for leg in legs.tolist():
            sized = _size_stringers(problem, concept, t_skin, webs, leg)
            if sized is None:
                continue
            counts, stress = sized
            ribs = _size_ribs(problem, leg, stress)
            option = design_option(problem, concept, t_skin, webs, leg, counts)
            mass = design_mass(problem, option, ribs)
            designs.append(
                SizedDesign(concept, t_skin, webs, leg, counts, ribs, mass)
            )
    return tuple(sorted(designs, key=lambda design: design.mass.total_kg))


def select_options(
    designs: tuple[SizedDesign, ...], limits: tuple[int, ...]
) -> tuple[SizedDesign, ...]:
    """Select the lightest design for each limit on the stringer count.

    Args:
        designs: Designs of one concept, lightest first.
        limits: Largest permitted stringers per skin, one value per option.

    Returns:
        One design per limit, in the order of ``limits``.

    Raises:
        ValueError: If no design respects a limit.
    """
    options: list[SizedDesign] = []
    for limit in limits:
        option = next((d for d in designs if max(d.stringer_counts) <= limit), None)
        if option is None:
            raise ValueError(f"no design has at most {limit} stringers per skin")
        options.append(option)
    return tuple(options)


def design_passes(problem: SizingProblem, design: SizedDesign) -> bool:
    """Check all failure cases of a complete design along the span.

    The mesh can be finer than the mesh of the sweep.

    Args:
        problem: Inputs, with the same zones as the sweep.
        design: Sized design.

    Returns:
        True if no applied stress is more than its allowable stress.

    Raises:
        ValueError: If a zone border has no rib.
    """
    mesh = problem.mesh
    if not set(mesh.zone_edges_m.tolist()) <= set(design.rib_y_m):
        raise ValueError(
            f"need a rib at each zone border {mesh.zone_edges_m}, got {design.rib_y_m}"
        )
    option = design_option(
        problem,
        design.concept,
        design.t_skin_m,
        design.webs,
        design.stringer_leg_m,
        design.stringer_counts,
    )
    rows = np.arange(mesh.y_m.size, dtype=np.int64)
    bending = _bending_response(problem, option, rows)
    columns_pass = True
    if design.stringer_leg_m > 0.0:
        constants = problem.sizing.constants
        unit_stress = column_buckling_stress(
            constants.column_fixity,
            problem.wingbox.material.youngs_modulus_pa,
            design.stringer_leg_m,
            design.stringer_leg_m / constants.stringer_leg_ratio,
            1.0,
        )
        stress, pitch = _bay_stress_and_pitch(
            mesh, design.rib_y_m, bending.stringer_comp
        )
        columns_pass = _is_within(stress, unit_stress / pitch**2)
    return (
        _webs_pass(problem, option)
        and _bending_passes(problem, design.t_skin_m, bending)
        and columns_pass
    )
