# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""WP5.1 Part B: spanwise and cross-sectional normal (direct) bending stresses.

Computes normal bending stresses along the equivalent unswept wingbox assuming
``I_xz = 0`` (horizontal centroidal axis is principal, Megson 6th Ed. Eq. 16.20):

    sigma_y(z; y) = M_ult(y) * (z - z_c(y)) / I_xx(y)

with ``M_ult(y) = safety_factor * M_limit(y)``. Under our WP4/WP5 body axes
(+z downward, M > 0 tip-up), ``sigma_y < 0`` denotes compression and
``sigma_y > 0`` denotes tension.
"""

from __future__ import annotations

import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from wp51.config import BoxProfile, WingboxOption, WingPlanform
from wp51.section import (
    BendingSectionProperties,
    FloatArray,
    StepSide,
    drop_off_stations_m,
    section_properties_at,
)

IntArray = NDArray[np.int64]

_LOAD_FACTOR_RE: Final[re.Pattern[str]] = re.compile(
    r"\bn\s*=\s*([+-]?\d+(?:\.\d+)?)"
)
_DUPLICATE_Y_TOL: Final[float] = 1.0e-7


@dataclass(frozen=True)
class BendingMomentTable:
    """Spanwise internal bending-moment and shear-force table (limit loads).

    Attributes:
        case_name: Load case identifier (e.g. "BC-1").
        n_load_factor: Manoeuvre load factor n [-].
        y_m: Strictly increasing spanwise stations [m], shape (N,).
        moment_limit_nm: Limit bending moment M(y), tip-up positive [N m], shape (N,).
        shear_limit_n: Limit shear force S(y), tip-up positive [N], shape (N,).
    """

    case_name: str
    n_load_factor: float
    y_m: FloatArray
    moment_limit_nm: FloatArray
    shear_limit_n: FloatArray

    def __post_init__(self) -> None:
        if not self.case_name.strip():
            raise ValueError("case_name must be non-empty")
        if not (math.isfinite(self.n_load_factor) and self.n_load_factor != 0.0):
            raise ValueError(
                f"n_load_factor must be finite and non-zero, got {self.n_load_factor}"
            )
        if self.y_m.ndim != 1 or self.y_m.size < 2:
            raise ValueError("y_m must be a 1D array with at least 2 stations")
        if (
            self.moment_limit_nm.shape != self.y_m.shape
            or self.shear_limit_n.shape != self.y_m.shape
        ):
            raise ValueError(
                "moment_limit_nm and shear_limit_n must match y_m shape "
                f"{self.y_m.shape}"
            )
        if not (
            np.all(np.isfinite(self.y_m))
            and np.all(np.isfinite(self.moment_limit_nm))
            and np.all(np.isfinite(self.shear_limit_n))
        ):
            raise ValueError("load table arrays must contain only finite values")
        if not bool(np.all(np.diff(self.y_m) > 0.0)):
            raise ValueError("y_m must be strictly increasing")

    def moment_at(self, y_m: float) -> float:
        """Linearly interpolate limit bending moment M(y) [N m] at ``y_m``.

        Args:
            y_m: Spanwise coordinate [m], within ``[y_m[0], y_m[-1]]``.

        Returns:
            Interpolated limit bending moment [N m].

        Raises:
            ValueError: If ``y_m`` is outside the table range or non-finite.
        """
        y_lo = float(self.y_m[0])
        y_hi = float(self.y_m[-1])
        if not (math.isfinite(y_m) and y_lo - 1.0e-6 <= y_m <= y_hi + 1.0e-6):
            raise ValueError(
                f"y_m ({y_m}) is outside load table range [{y_lo:.6f}, {y_hi:.6f}]"
            )
        clamped = min(max(y_m, y_lo), y_hi)
        return float(np.interp(clamped, self.y_m, self.moment_limit_nm))


def load_wp4_bending_table(
    path: Path,
    case_name: str,
    *,
    n_load_factor: float | None = None,
) -> BendingMomentTable:
    """Load a WP4.1 bending text file (``y_m M_Nm S_N ...``) into a table.

    Args:
        path: Path to a WP4.1 bending output file (e.g. ``worst_positive.txt``).
        case_name: Identifier assigned to the loaded case (e.g. "BC-1").
        n_load_factor: Optional override for load factor n; parsed from header
            if omitted.

    Returns:
        Validated BendingMomentTable with limit loads in SI units.

    Raises:
        FileNotFoundError: If ``path`` cannot be read.
        ValueError: If header metadata or numerical columns are malformed.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"Could not read WP4.1 bending file {path}") from exc

    parsed_n: float | None = n_load_factor
    rows: list[tuple[float, float, float]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if parsed_n is None:
                match = _LOAD_FACTOR_RE.search(stripped)
                if match is not None:
                    parsed_n = float(match.group(1))
            continue
        parts = stripped.split()
        if len(parts) < 3:
            raise ValueError(
                f"Expected at least 3 columns (y, M, S) in {path}, got {len(parts)}"
            )
        rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    if parsed_n is None:
        raise ValueError(f"Could not parse load factor n from header of {path}")
    if len(rows) < 2:
        raise ValueError(f"Insufficient rows ({len(rows)}) in {path}")

    arr = np.asarray(rows, dtype=np.float64)
    return BendingMomentTable(
        case_name=case_name,
        n_load_factor=parsed_n,
        y_m=np.ascontiguousarray(arr[:, 0], dtype=np.float64),
        moment_limit_nm=np.ascontiguousarray(arr[:, 1], dtype=np.float64),
        shear_limit_n=np.ascontiguousarray(arr[:, 2], dtype=np.float64),
    )


@dataclass(frozen=True)
class SectionNormalStress:
    """Normal bending stress distribution across one wingbox cross-section.

    Sign convention: negative = compression, positive = tension [Pa].
    All ``max_*`` summary magnitudes are non-negative [Pa].

    Attributes:
        case_name: Load case identifier.
        option_name: Wingbox option identifier.
        y_m: Spanwise station [m].
        eta: Half-span fraction 2y/b [-].
        side: Step limit side ("right" outboard or "left" inboard).
        moment_limit_nm: Limit bending moment M(y) [N m].
        moment_ult_nm: Ultimate bending moment SF * M(y) [N m].
        properties: Underlying structural bending section properties.
        spar_top_stress_pa: Upper-skin normal stress at each spar [Pa],
            shape (N_spars,).
        spar_bot_stress_pa: Lower-skin normal stress at each spar [Pa],
            shape (N_spars,).
        top_stringer_stress_pa: Normal stress at each upper-skin stringer [Pa],
            shape (N_st,).
        bot_stringer_stress_pa: Normal stress at each lower-skin stringer [Pa],
            shape (N_st,).
        top_skin_max_comp_pa: Peak compressive stress magnitude on upper skin [Pa].
        bot_skin_max_comp_pa: Peak compressive stress magnitude on lower skin [Pa].
        max_stringer_comp_pa: Peak compressive stress magnitude among stringers [Pa].
        max_stringer_tens_pa: Peak tensile stress magnitude among stringers [Pa].
        max_compression_pa: Peak compressive stress magnitude in section [Pa].
        max_tension_pa: Peak tensile stress magnitude in section [Pa].
    """

    case_name: str
    option_name: str
    y_m: float
    eta: float
    side: StepSide
    moment_limit_nm: float
    moment_ult_nm: float
    properties: BendingSectionProperties
    spar_top_stress_pa: FloatArray
    spar_bot_stress_pa: FloatArray
    top_stringer_stress_pa: FloatArray
    bot_stringer_stress_pa: FloatArray
    top_skin_max_comp_pa: float
    bot_skin_max_comp_pa: float
    max_stringer_comp_pa: float
    max_stringer_tens_pa: float
    max_compression_pa: float
    max_tension_pa: float


@dataclass(frozen=True)
class SpanwiseNormalStress:
    """Spanwise normal-stress distribution for one wingbox option and load case.

    Includes both ``left`` and ``right`` limit rows at every interior stringer
    drop-off station so step jumps in stress are represented exactly.

    Attributes:
        case_name: Load case identifier.
        option_name: Wingbox option identifier.
        safety_factor: Applied safety factor [-].
        y_m: Spanwise coordinates [m], shape (K,).
        eta: Half-span fractions [-], shape (K,).
        chord_m: Local chords [m], shape (K,).
        sides: Step side label per row, length K.
        stringer_count: Active stringers per skin at each row, shape (K,).
        z_c_m: Structural vertical centroid z_c(y) [m], shape (K,).
        i_xx_m4: Second moment of area I_xx(y) [m^4], shape (K,).
        moment_ult_nm: Ultimate bending moment [N m], shape (K,).
        front_top_pa: Normal stress at front-spar upper corner [Pa], shape (K,).
        rear_top_pa: Normal stress at rear-spar upper corner [Pa], shape (K,).
        front_bot_pa: Normal stress at front-spar lower corner [Pa], shape (K,).
        rear_bot_pa: Normal stress at rear-spar lower corner [Pa], shape (K,).
        top_skin_max_comp_pa: Peak upper-skin compression magnitude [Pa], shape (K,).
        bot_skin_max_comp_pa: Peak lower-skin compression magnitude [Pa], shape (K,).
        max_stringer_comp_pa: Peak stringer compression magnitude [Pa], shape (K,).
        max_stringer_tens_pa: Peak stringer tension magnitude [Pa], shape (K,).
        max_compression_pa: Peak cross-section compression magnitude [Pa], shape (K,).
        max_tension_pa: Peak cross-section tension magnitude [Pa], shape (K,).
        sections: Detailed SectionNormalStress at every evaluated station.
    """

    case_name: str
    option_name: str
    safety_factor: float
    y_m: FloatArray
    eta: FloatArray
    chord_m: FloatArray
    sides: tuple[StepSide, ...]
    stringer_count: IntArray
    z_c_m: FloatArray
    i_xx_m4: FloatArray
    moment_ult_nm: FloatArray
    front_top_pa: FloatArray
    rear_top_pa: FloatArray
    front_bot_pa: FloatArray
    rear_bot_pa: FloatArray
    top_skin_max_comp_pa: FloatArray
    bot_skin_max_comp_pa: FloatArray
    max_stringer_comp_pa: FloatArray
    max_stringer_tens_pa: FloatArray
    max_compression_pa: FloatArray
    max_tension_pa: FloatArray
    sections: tuple[SectionNormalStress, ...]

    def to_csv(self, path: Path) -> None:
        """Write the spanwise normal-stress table to CSV in SI units (Pa, m).

        Args:
            path: Destination CSV path (parent directories created if absent).

        Raises:
            OSError: If writing the file fails.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = (
            "y_m",
            "eta",
            "side",
            "chord_m",
            "stringers_per_skin",
            "z_c_m",
            "i_xx_m4",
            "moment_ult_nm",
            "front_top_pa",
            "rear_top_pa",
            "front_bot_pa",
            "rear_bot_pa",
            "top_skin_max_comp_pa",
            "bot_skin_max_comp_pa",
            "max_stringer_comp_pa",
            "max_stringer_tens_pa",
            "max_compression_pa",
            "max_tension_pa",
        )
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("# schema: wp51.normal_stress.v1\n")
            handle.write(f"# option: {self.option_name}\n")
            handle.write(f"# case: {self.case_name}\n")
            handle.write(f"# safety_factor: {self.safety_factor}\n")
            writer = csv.writer(handle)
            writer.writerow(fieldnames)
            for idx in range(int(self.y_m.size)):
                writer.writerow(
                    [
                        f"{float(self.y_m[idx]):.6f}",
                        f"{float(self.eta[idx]):.6f}",
                        self.sides[idx],
                        f"{float(self.chord_m[idx]):.6f}",
                        int(self.stringer_count[idx]),
                        f"{float(self.z_c_m[idx]):.8f}",
                        f"{float(self.i_xx_m4[idx]):.8e}",
                        f"{float(self.moment_ult_nm[idx]):.3f}",
                        f"{float(self.front_top_pa[idx]):.3f}",
                        f"{float(self.rear_top_pa[idx]):.3f}",
                        f"{float(self.front_bot_pa[idx]):.3f}",
                        f"{float(self.rear_bot_pa[idx]):.3f}",
                        f"{float(self.top_skin_max_comp_pa[idx]):.3f}",
                        f"{float(self.bot_skin_max_comp_pa[idx]):.3f}",
                        f"{float(self.max_stringer_comp_pa[idx]):.3f}",
                        f"{float(self.max_stringer_tens_pa[idx]):.3f}",
                        f"{float(self.max_compression_pa[idx]):.3f}",
                        f"{float(self.max_tension_pa[idx]):.3f}",
                    ]
                )


def section_normal_stress(
    properties: BendingSectionProperties,
    moment_limit_nm: float,
    *,
    safety_factor: float,
    case_name: str,
    side: StepSide = "right",
) -> SectionNormalStress:
    """Compute normal bending stress at every corner and stringer of one section.

    Uses ``sigma_y(z) = M_ult * (z - z_c) / I_xx`` (symmetric bending with
    ``I_xz = 0``, Megson 6th Ed. Eq. 16.20).

    Args:
        properties: Precomputed BendingSectionProperties at station y.
        moment_limit_nm: Limit bending moment M(y), tip-up positive [N m].
        safety_factor: Ultimate-to-limit load factor (> 0).
        case_name: Load case identifier.
        side: Step limit side ("right" or "left").

    Returns:
        Immutable SectionNormalStress instance.

    Raises:
        ValueError: If moment_limit_nm is non-finite or safety_factor <= 0.
    """
    if not math.isfinite(moment_limit_nm):
        raise ValueError(f"moment_limit_nm must be finite, got {moment_limit_nm}")
    if not (math.isfinite(safety_factor) and safety_factor > 0.0):
        raise ValueError(
            f"safety_factor must be finite and > 0, got {safety_factor}"
        )

    geom = properties.geometry
    m_ult = safety_factor * moment_limit_nm
    factor = m_ult / properties.i_xx_m4
    z_c = properties.z_c_m

    spar_top = np.asarray(factor * (geom.spar_z_top_m - z_c), dtype=np.float64)
    spar_bot = np.asarray(factor * (geom.spar_z_bot_m - z_c), dtype=np.float64)
    top_st = np.asarray(factor * (geom.top_stringer_z_m - z_c), dtype=np.float64)
    bot_st = np.asarray(factor * (geom.bot_stringer_z_m - z_c), dtype=np.float64)

    # Skins are linear segments between front and rear spars, so extrema lie at ends.
    top_skin_max_comp = float(max(0.0, -float(np.min(spar_top))))
    bot_skin_max_comp = float(max(0.0, -float(np.min(spar_bot))))

    all_corners = np.concatenate((spar_top, spar_bot))
    max_comp = float(max(0.0, -float(np.min(all_corners))))
    max_tens = float(max(0.0, float(np.max(all_corners))))

    if top_st.size > 0 or bot_st.size > 0:
        all_st = np.concatenate((top_st, bot_st))
        max_st_comp = float(max(0.0, -float(np.min(all_st))))
        max_st_tens = float(max(0.0, float(np.max(all_st))))
    else:
        max_st_comp = 0.0
        max_st_tens = 0.0

    return SectionNormalStress(
        case_name=case_name,
        option_name=geom.option_name,
        y_m=geom.y_m,
        eta=geom.eta,
        side=side,
        moment_limit_nm=float(moment_limit_nm),
        moment_ult_nm=m_ult,
        properties=properties,
        spar_top_stress_pa=spar_top,
        spar_bot_stress_pa=spar_bot,
        top_stringer_stress_pa=top_st,
        bot_stringer_stress_pa=bot_st,
        top_skin_max_comp_pa=top_skin_max_comp,
        bot_skin_max_comp_pa=bot_skin_max_comp,
        max_stringer_comp_pa=max_st_comp,
        max_stringer_tens_pa=max_st_tens,
        max_compression_pa=max_comp,
        max_tension_pa=max_tens,
    )


def _build_evaluation_stations(
    base_y_m: FloatArray,
    planform: WingPlanform,
    option: WingboxOption,
) -> list[tuple[float, StepSide]]:
    """Merge base span stations, fuselage side, and left/right drop-off limits."""
    drop_offs = drop_off_stations_m(planform, option)
    special_y = [planform.fuselage_half_width_m, *drop_offs]
    merged = np.concatenate(
        (base_y_m, np.asarray(special_y, dtype=np.float64))
    )
    merged.sort()

    unique_y: list[float] = [float(merged[0])]
    for val in merged[1:]:
        if float(val) - unique_y[-1] > _DUPLICATE_Y_TOL:
            unique_y.append(float(val))

    pairs: list[tuple[float, StepSide]] = []
    for y_val in unique_y:
        is_drop = any(abs(y_val - yd) <= _DUPLICATE_Y_TOL for yd in drop_offs)
        if is_drop:
            pairs.append((y_val, "left"))
            pairs.append((y_val, "right"))
        else:
            pairs.append((y_val, "right"))
    return pairs


def compute_spanwise_normal_stress(
    planform: WingPlanform,
    profile: BoxProfile,
    option: WingboxOption,
    loads: BendingMomentTable,
    *,
    safety_factor: float,
) -> SpanwiseNormalStress:
    """Evaluate normal bending stresses along the entire half-span.

    Evaluates every station in ``loads.y_m``, the fuselage side ``y_fus``, and
    both the inboard (``"left"``) and outboard (``"right"``) limits at every
    stringer drop-off station so step jumps in stress are captured exactly.

    Args:
        planform: Equivalent unswept wing planform.
        profile: Normalized trapezoidal wingbox profile.
        option: Candidate wingbox layout.
        loads: Limit bending-moment table along the half-span.
        safety_factor: Ultimate-to-limit load factor (> 0).

    Returns:
        Immutable SpanwiseNormalStress bundle.

    Raises:
        ValueError: If safety_factor is invalid.
    """
    if not (math.isfinite(safety_factor) and safety_factor > 0.0):
        raise ValueError(
            f"safety_factor must be finite and > 0, got {safety_factor}"
        )

    station_pairs = _build_evaluation_stations(loads.y_m, planform, option)
    sections_list: list[SectionNormalStress] = []
    for y_val, side in station_pairs:
        props = section_properties_at(planform, profile, option, y_val, side=side)
        m_lim = loads.moment_at(y_val)
        sec = section_normal_stress(
            props,
            m_lim,
            safety_factor=safety_factor,
            case_name=loads.case_name,
            side=side,
        )
        sections_list.append(sec)

    sections = tuple(sections_list)
    k = len(sections)

    y_arr = np.empty(k, dtype=np.float64)
    eta_arr = np.empty(k, dtype=np.float64)
    chord_arr = np.empty(k, dtype=np.float64)
    st_count_arr = np.empty(k, dtype=np.int64)
    z_c_arr = np.empty(k, dtype=np.float64)
    i_xx_arr = np.empty(k, dtype=np.float64)
    m_ult_arr = np.empty(k, dtype=np.float64)
    f_top_arr = np.empty(k, dtype=np.float64)
    r_top_arr = np.empty(k, dtype=np.float64)
    f_bot_arr = np.empty(k, dtype=np.float64)
    r_bot_arr = np.empty(k, dtype=np.float64)
    top_comp_arr = np.empty(k, dtype=np.float64)
    bot_comp_arr = np.empty(k, dtype=np.float64)
    st_comp_arr = np.empty(k, dtype=np.float64)
    st_tens_arr = np.empty(k, dtype=np.float64)
    max_comp_arr = np.empty(k, dtype=np.float64)
    max_tens_arr = np.empty(k, dtype=np.float64)

    for idx, sec in enumerate(sections):
        geom = sec.properties.geometry
        y_arr[idx] = sec.y_m
        eta_arr[idx] = sec.eta
        chord_arr[idx] = geom.chord_m
        st_count_arr[idx] = geom.stringer_count_per_skin
        z_c_arr[idx] = sec.properties.z_c_m
        i_xx_arr[idx] = sec.properties.i_xx_m4
        m_ult_arr[idx] = sec.moment_ult_nm
        f_top_arr[idx] = float(sec.spar_top_stress_pa[0])
        r_top_arr[idx] = float(sec.spar_top_stress_pa[-1])
        f_bot_arr[idx] = float(sec.spar_bot_stress_pa[0])
        r_bot_arr[idx] = float(sec.spar_bot_stress_pa[-1])
        top_comp_arr[idx] = sec.top_skin_max_comp_pa
        bot_comp_arr[idx] = sec.bot_skin_max_comp_pa
        st_comp_arr[idx] = sec.max_stringer_comp_pa
        st_tens_arr[idx] = sec.max_stringer_tens_pa
        max_comp_arr[idx] = sec.max_compression_pa
        max_tens_arr[idx] = sec.max_tension_pa

    return SpanwiseNormalStress(
        case_name=loads.case_name,
        option_name=option.name,
        safety_factor=safety_factor,
        y_m=y_arr,
        eta=eta_arr,
        chord_m=chord_arr,
        sides=tuple(sec.side for sec in sections),
        stringer_count=st_count_arr,
        z_c_m=z_c_arr,
        i_xx_m4=i_xx_arr,
        moment_ult_nm=m_ult_arr,
        front_top_pa=f_top_arr,
        rear_top_pa=r_top_arr,
        front_bot_pa=f_bot_arr,
        rear_bot_pa=r_bot_arr,
        top_skin_max_comp_pa=top_comp_arr,
        bot_skin_max_comp_pa=bot_comp_arr,
        max_stringer_comp_pa=st_comp_arr,
        max_stringer_tens_pa=st_tens_arr,
        max_compression_pa=max_comp_arr,
        max_tension_pa=max_tens_arr,
        sections=sections,
    )
