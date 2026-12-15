# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""WP5.1 Part A: wingbox cross-section geometry and bending section properties.

This module provides two layers:

1. Cross-section geometry (``build_cross_section``): spar heights, inclined skin
   segment lengths, cell enclosed areas, uniformly spaced stringer coordinates,
   and skin panel widths between consecutive supports. Reused by normal-stress
   calculations, reader Appendix F.1 web shear and Bredt-Batho torsion, and
   buckling checks.
2. Bending section properties (``compute_bending_properties``): area-weighted
   structural centroid ``(x_c, z_c)`` and second moment of area ``I_xx`` about
   the horizontal centroidal axis (with ``I_xz = 0`` per project assumption,
   Megson 6th Ed. Section 16.4 & Section 20.3).

Coordinate convention: x aft from leading edge [m], y spanwise along right
half-wing [m], z vertically downward [m].
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from wp51.config import BoxProfile, StringerZone, WingboxOption, WingPlanform

FloatArray: TypeAlias = NDArray[np.float64]
StepSide: TypeAlias = Literal["right", "left"]

_STEP_TOL: float = 1.0e-12


@dataclass(frozen=True)
class CrossSectionGeometry:
    """Dimensional wingbox cross-section geometry at one spanwise station y [m].

    All lengths are in meters [m] and areas in square meters [m^2]. Spars are
    ordered front-to-rear (index 0 is front spar, index -1 is rear spar).

    Attributes:
        option_name: Name of the WingboxOption evaluated.
        y_m: Spanwise station from centreline [m].
        eta: Half-span fraction 2y/b [-].
        chord_m: Local chord c(y) [m].
        spar_x_m: Chordwise x-coordinate of each spar [m], shape (N_cells + 1,).
        spar_z_top_m: Upper-skin z at each spar [m], shape (N_cells + 1,).
        spar_z_bot_m: Lower-skin z at each spar [m], shape (N_cells + 1,).
        spar_heights_m: Vertical height h_k = z_bot - z_top [m], shape (N_cells + 1,).
        spar_thicknesses_m: Web thickness of each spar [m], shape (N_cells + 1,).
        cell_widths_m: Horizontal width w_i of each cell [m], shape (N_cells,).
        cell_top_lengths_m: Inclined upper-skin length per cell [m], shape (N_cells,).
        cell_bot_lengths_m: Inclined lower-skin length per cell [m], shape (N_cells,).
        cell_areas_m2: Enclosed trapezoidal area A_i of each cell [m^2],
            shape (N_cells,).
        top_skin_length_m: Total inclined upper-skin length front-to-rear [m].
        bot_skin_length_m: Total inclined lower-skin length front-to-rear [m].
        t_skin_top_m: Upper-skin thickness [m].
        t_skin_bot_m: Lower-skin thickness [m].
        stringer_count_per_skin: Active stringer count on each skin [-].
        stringer_area_m2: Cross-sectional area of one stringer [m^2].
        top_stringer_x_m: x-coordinates of upper-skin stringers [m], shape (N_st,).
        top_stringer_z_m: z-coordinates of upper-skin stringers [m], shape (N_st,).
        bot_stringer_x_m: x-coordinates of lower-skin stringers [m], shape (N_st,).
        bot_stringer_z_m: z-coordinates of lower-skin stringers [m], shape (N_st,).
        top_panel_widths_m: Inclined distances between adjacent upper-skin
            supports (spars and stringers) [m].
        bot_panel_widths_m: Inclined distances between adjacent lower-skin
            supports (spars and stringers) [m].
    """

    option_name: str
    y_m: float
    eta: float
    chord_m: float
    spar_x_m: FloatArray
    spar_z_top_m: FloatArray
    spar_z_bot_m: FloatArray
    spar_heights_m: FloatArray
    spar_thicknesses_m: FloatArray
    cell_widths_m: FloatArray
    cell_top_lengths_m: FloatArray
    cell_bot_lengths_m: FloatArray
    cell_areas_m2: FloatArray
    top_skin_length_m: float
    bot_skin_length_m: float
    t_skin_top_m: float
    t_skin_bot_m: float
    stringer_count_per_skin: int
    stringer_area_m2: float
    top_stringer_x_m: FloatArray
    top_stringer_z_m: FloatArray
    bot_stringer_x_m: FloatArray
    bot_stringer_z_m: FloatArray
    top_panel_widths_m: FloatArray
    bot_panel_widths_m: FloatArray

    @property
    def n_cells(self) -> int:
        """Number of closed cells N in the cross-section."""
        return int(self.cell_areas_m2.size)

    @property
    def total_enclosed_area_m2(self) -> float:
        """Sum of enclosed cell areas [m^2]."""
        return float(np.sum(self.cell_areas_m2))


@dataclass(frozen=True)
class BendingSectionProperties:
    """Area-weighted bending section properties at one spanwise station y [m].

    Calculated for the direct-stress-carrying material (outer skins, front and
    rear spars, active stringers as point areas, and optionally internal spars)
    assuming ``I_xz = 0`` (horizontal centroidal axis is principal).

    Attributes:
        geometry: Underlying dimensional cross-section geometry.
        total_area_m2: Total direct-stress-carrying cross-sectional area [m^2].
        x_c_m: Area-weighted structural centroid x-coordinate [m].
        z_c_m: Area-weighted structural centroid z-coordinate (+z down) [m].
        i_xx_m4: Second moment of area I_xx about z = z_c [m^4].
        include_internal_spars: Whether internal spar webs were included.
    """

    geometry: CrossSectionGeometry
    total_area_m2: float
    x_c_m: float
    z_c_m: float
    i_xx_m4: float
    include_internal_spars: bool


def stringer_count_at_eta(
    zones: tuple[StringerZone, ...],
    eta: float,
    side: StepSide = "right",
) -> int:
    """Return the active stringer count per skin at half-span fraction ``eta``.

    At a zone boundary ``eta == eta_start`` (for ``eta_start > 0``):
    - ``side="right"`` returns the outboard zone's count (default).
    - ``side="left"`` returns the inboard zone's count so both sides of a
      stringer drop-off can be evaluated cleanly.

    Args:
        zones: Ordered tuple of StringerZone starting at eta_start = 0.0.
        eta: Half-span fraction 2y/b in [0, 1].
        side: Which limit to take at a step discontinuity ("right" or "left").

    Returns:
        Active integer number of stringers per skin.

    Raises:
        ValueError: If zones is empty, eta is outside [0, 1], or side is invalid.
    """
    if not zones:
        raise ValueError("stringer zones must be non-empty")
    if not (math.isfinite(eta) and -1.0e-9 <= eta <= 1.0 + 1.0e-9):
        raise ValueError(f"eta must be in [0, 1], got {eta}")
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")

    clamped_eta = min(max(eta, 0.0), 1.0)
    active = zones[0].count_per_skin
    for zone in zones[1:]:
        if side == "right":
            if clamped_eta >= zone.eta_start - _STEP_TOL:
                active = zone.count_per_skin
        else:
            if clamped_eta > zone.eta_start + _STEP_TOL:
                active = zone.count_per_skin
    return active


def drop_off_stations_m(
    planform: WingPlanform,
    option: WingboxOption,
) -> tuple[float, ...]:
    """Return the interior spanwise stations y [m] where stringer count changes.

    Args:
        planform: Wing planform defining the half-span.
        option: Candidate wingbox option.

    Returns:
        Sorted tuple of drop-off stations y_m in (0, b/2) [m].
    """
    half_span = planform.half_span_m
    stations: list[float] = []
    for prev_zone, next_zone in zip(
        option.stringer_zones, option.stringer_zones[1:], strict=False
    ):
        if next_zone.count_per_skin != prev_zone.count_per_skin:
            stations.append(next_zone.eta_start * half_span)
    return tuple(stations)


def _panel_widths_along_skin(
    spar_x_m: FloatArray,
    stringer_x_m: FloatArray,
    x_front_m: float,
    x_rear_m: float,
    skin_length_m: float,
) -> FloatArray:
    """Compute inclined panel widths between consecutive supports on one skin."""
    all_x = np.concatenate((spar_x_m, stringer_x_m))
    all_x.sort()
    # Merge near-coincident support positions (e.g. a stringer on an internal spar).
    unique_x = [float(all_x[0])]
    for val in all_x[1:]:
        if float(val) - unique_x[-1] > 1.0e-9:
            unique_x.append(float(val))
    support_x = np.asarray(unique_x, dtype=np.float64)
    scale = skin_length_m / (x_rear_m - x_front_m)
    return np.diff(support_x) * scale


def build_cross_section(
    planform: WingPlanform,
    profile: BoxProfile,
    option: WingboxOption,
    y_m: float,
    *,
    side: StepSide = "right",
) -> CrossSectionGeometry:
    """Construct the dimensional wingbox cross-section at span station ``y_m``.

    Stringers are spaced uniformly along both upper and lower skins between the
    front and rear spars:
    ``x_k = x_front + (k / (N_st + 1)) * (x_rear - x_front)`` for ``k = 1..N_st``.

    Args:
        planform: Equivalent unswept wing planform.
        profile: Normalized trapezoidal wingbox profile (+z downward).
        option: Candidate wingbox structural layout.
        y_m: Spanwise station from centreline [m], in [0, b/2].
        side: Limit side at a stringer drop-off ("right" outboard, "left" inboard).

    Returns:
        Immutable CrossSectionGeometry instance at ``y_m``.

    Raises:
        ValueError: If ``y_m`` is outside [0, b/2] or ``side`` is invalid.
    """
    chord_m = planform.chord_at(y_m)
    eta = min(max(y_m / planform.half_span_m, 0.0), 1.0)

    spar_xcs = np.array(
        [
            profile.front_spar_xc,
            *(s.xc for s in option.internal_spars),
            profile.rear_spar_xc,
        ],
        dtype=np.float64,
    )
    spar_thicknesses = np.array(
        [
            option.t_front_spar_m,
            *(s.thickness_m for s in option.internal_spars),
            option.t_rear_spar_m,
        ],
        dtype=np.float64,
    )
    spar_z_top_norm = np.array(
        [profile.z_top_norm_at(float(xc)) for xc in spar_xcs],
        dtype=np.float64,
    )
    spar_z_bot_norm = np.array(
        [profile.z_bot_norm_at(float(xc)) for xc in spar_xcs],
        dtype=np.float64,
    )

    spar_x_m = spar_xcs * chord_m
    spar_z_top_m = spar_z_top_norm * chord_m
    spar_z_bot_m = spar_z_bot_norm * chord_m
    spar_heights_m = spar_z_bot_m - spar_z_top_m

    cell_widths_m = np.diff(spar_x_m)
    cell_top_lengths_m = np.hypot(cell_widths_m, np.diff(spar_z_top_m))
    cell_bot_lengths_m = np.hypot(cell_widths_m, np.diff(spar_z_bot_m))
    cell_areas_m2 = 0.5 * (spar_heights_m[:-1] + spar_heights_m[1:]) * cell_widths_m

    top_skin_length_m = float(
        math.hypot(
            spar_x_m[-1] - spar_x_m[0],
            spar_z_top_m[-1] - spar_z_top_m[0],
        )
    )
    bot_skin_length_m = float(
        math.hypot(
            spar_x_m[-1] - spar_x_m[0],
            spar_z_bot_m[-1] - spar_z_bot_m[0],
        )
    )

    n_st = stringer_count_at_eta(option.stringer_zones, eta, side=side)
    if n_st > 0:
        fractions = np.arange(1, n_st + 1, dtype=np.float64) / float(n_st + 1)
        st_xcs = profile.front_spar_xc + fractions * (
            profile.rear_spar_xc - profile.front_spar_xc
        )
        top_st_x_m = st_xcs * chord_m
        bot_st_x_m = st_xcs * chord_m
        top_st_z_m = np.array(
            [profile.z_top_norm_at(float(xc)) * chord_m for xc in st_xcs],
            dtype=np.float64,
        )
        bot_st_z_m = np.array(
            [profile.z_bot_norm_at(float(xc)) * chord_m for xc in st_xcs],
            dtype=np.float64,
        )
    else:
        top_st_x_m = np.empty(0, dtype=np.float64)
        top_st_z_m = np.empty(0, dtype=np.float64)
        bot_st_x_m = np.empty(0, dtype=np.float64)
        bot_st_z_m = np.empty(0, dtype=np.float64)

    top_panels = _panel_widths_along_skin(
        spar_x_m,
        top_st_x_m,
        float(spar_x_m[0]),
        float(spar_x_m[-1]),
        top_skin_length_m,
    )
    bot_panels = _panel_widths_along_skin(
        spar_x_m,
        bot_st_x_m,
        float(spar_x_m[0]),
        float(spar_x_m[-1]),
        bot_skin_length_m,
    )

    return CrossSectionGeometry(
        option_name=option.name,
        y_m=float(y_m),
        eta=eta,
        chord_m=chord_m,
        spar_x_m=spar_x_m,
        spar_z_top_m=spar_z_top_m,
        spar_z_bot_m=spar_z_bot_m,
        spar_heights_m=spar_heights_m,
        spar_thicknesses_m=spar_thicknesses,
        cell_widths_m=cell_widths_m,
        cell_top_lengths_m=cell_top_lengths_m,
        cell_bot_lengths_m=cell_bot_lengths_m,
        cell_areas_m2=cell_areas_m2,
        top_skin_length_m=top_skin_length_m,
        bot_skin_length_m=bot_skin_length_m,
        t_skin_top_m=option.t_skin_top_m,
        t_skin_bot_m=option.t_skin_bot_m,
        stringer_count_per_skin=n_st,
        stringer_area_m2=option.stringer_area_m2,
        top_stringer_x_m=top_st_x_m,
        top_stringer_z_m=top_st_z_m,
        bot_stringer_x_m=bot_st_x_m,
        bot_stringer_z_m=bot_st_z_m,
        top_panel_widths_m=top_panels,
        bot_panel_widths_m=bot_panels,
    )


def _wall_elements(
    geometry: CrossSectionGeometry,
    *,
    include_internal_spars: bool,
) -> list[tuple[float, float, float, float]]:
    """Return (area, x_mid, z_mid, delta_z) for each thin-walled segment."""
    elements: list[tuple[float, float, float, float]] = []

    # Outer front (index 0) and rear (index -1) spars, plus internal spars if requested.
    n_spars = int(geometry.spar_x_m.size)
    spar_indices = range(n_spars) if include_internal_spars else (0, n_spars - 1)
    for k in spar_indices:
        h_k = float(geometry.spar_heights_m[k])
        t_k = float(geometry.spar_thicknesses_m[k])
        x_k = float(geometry.spar_x_m[k])
        z_mid = 0.5 * float(geometry.spar_z_top_m[k] + geometry.spar_z_bot_m[k])
        elements.append((t_k * h_k, x_k, z_mid, h_k))

    # Inclined upper skin (front spar top -> rear spar top).
    x_mid_skin = 0.5 * float(geometry.spar_x_m[0] + geometry.spar_x_m[-1])
    z_top_mid = 0.5 * float(geometry.spar_z_top_m[0] + geometry.spar_z_top_m[-1])
    dz_top = abs(float(geometry.spar_z_top_m[-1] - geometry.spar_z_top_m[0]))
    elements.append(
        (
            geometry.t_skin_top_m * geometry.top_skin_length_m,
            x_mid_skin,
            z_top_mid,
            dz_top,
        )
    )

    # Inclined lower skin (front spar bottom -> rear spar bottom).
    z_bot_mid = 0.5 * float(geometry.spar_z_bot_m[0] + geometry.spar_z_bot_m[-1])
    dz_bot = abs(float(geometry.spar_z_bot_m[-1] - geometry.spar_z_bot_m[0]))
    elements.append(
        (
            geometry.t_skin_bot_m * geometry.bot_skin_length_m,
            x_mid_skin,
            z_bot_mid,
            dz_bot,
        )
    )
    return elements


def compute_bending_properties(
    geometry: CrossSectionGeometry,
    *,
    include_internal_spars: bool = False,
) -> BendingSectionProperties:
    """Compute area-weighted structural centroid ``(x_c, z_c)`` and ``I_xx``.

    Thin walls contribute ``t * L * (dz^2 / 12 + (z_mid - z_c)^2)`` (Megson 6th Ed.
    Section 16.4.5, neglecting ``t^3`` terms for ``t << L``). Stringers are
    idealized as point areas ``A_st`` at their exact ``(x_r, z_r)`` on the sloped
    skins, contributing ``A_st * (z_r - z_c)^2`` (Steiner term only).

    Args:
        geometry: Dimensional cross-section geometry at station y.
        include_internal_spars: If True, include internal webs in centroid and
            I_xx; if False, follow WP4 Assumption 2.8 (conservative).

    Returns:
        Immutable BendingSectionProperties instance.

    Raises:
        ValueError: If total direct-stress-carrying area is not positive.
    """
    walls = _wall_elements(
        geometry,
        include_internal_spars=include_internal_spars,
    )

    wall_area = sum(area for area, _, _, _ in walls)
    wall_mx = sum(area * x_mid for area, x_mid, _, _ in walls)
    wall_mz = sum(area * z_mid for area, _, z_mid, _ in walls)

    n_st = geometry.stringer_count_per_skin
    a_st = geometry.stringer_area_m2
    if n_st > 0 and a_st > 0.0:
        st_x = np.concatenate((geometry.top_stringer_x_m, geometry.bot_stringer_x_m))
        st_z = np.concatenate((geometry.top_stringer_z_m, geometry.bot_stringer_z_m))
        st_area = float(st_x.size) * a_st
        st_mx = float(np.sum(st_x)) * a_st
        st_mz = float(np.sum(st_z)) * a_st
    else:
        st_z = np.empty(0, dtype=np.float64)
        st_area = 0.0
        st_mx = 0.0
        st_mz = 0.0

    total_area = wall_area + st_area
    if not (total_area > 0.0):
        raise ValueError(
            f"total direct-stress-carrying area must be > 0, got {total_area}"
        )

    x_c = (wall_mx + st_mx) / total_area
    z_c = (wall_mz + st_mz) / total_area

    i_xx = 0.0
    for area, _, z_mid, dz in walls:
        i_xx += area * (dz * dz / 12.0 + (z_mid - z_c) ** 2)
    if st_z.size > 0:
        i_xx += float(np.sum((st_z - z_c) ** 2)) * a_st

    return BendingSectionProperties(
        geometry=geometry,
        total_area_m2=total_area,
        x_c_m=x_c,
        z_c_m=z_c,
        i_xx_m4=i_xx,
        include_internal_spars=include_internal_spars,
    )


def section_properties_at(
    planform: WingPlanform,
    profile: BoxProfile,
    option: WingboxOption,
    y_m: float,
    *,
    side: StepSide = "right",
) -> BendingSectionProperties:
    """Convenience wrapper building geometry and bending properties at ``y_m``.

    Args:
        planform: Equivalent unswept wing planform.
        profile: Normalized trapezoidal wingbox profile.
        option: Candidate wingbox layout.
        y_m: Spanwise station from centreline [m].
        side: Limit side at a stringer drop-off ("right" or "left").

    Returns:
        Immutable BendingSectionProperties instance at ``y_m``.
    """
    geom = build_cross_section(planform, profile, option, y_m, side=side)
    return compute_bending_properties(
        geom,
        include_internal_spars=option.include_internal_spars_in_bending,
    )
