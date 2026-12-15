# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv, Yajvin Singhal, Joanna Wolinska
# Created: 2026-12-07
"""WP5.1: shear flow due to transverse shear in the vertical wingbox webs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy as sp

_PEAK_SHEAR_FACTOR: float = 1.5
_MM_TO_M: float = 1.0e-3


def _require_positive(name: str, value: float) -> None:
    """Raise ValueError unless value is finite and strictly positive."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value}")


@dataclass(frozen=True)
class VerticalComponent:
    """Vertical web element in .dat height units and thickness in millimetres.

    Attributes:
        h: Web height in airfoil .dat units.
        t: Web thickness [mm].
    """

    h: float
    t: float


def points_to_verticals(
    points: Sequence[tuple[float, float]],
    spar_thickness: float,
    vertical_stiffeners_chordwise_pos: Sequence[float],
    vertical_stiffeners_thickness: Sequence[float],
) -> list[VerticalComponent]:
    """Build front spar, internal stiffeners, and rear spar web elements.

    Corner points follow the WP4 CCW convention starting at front-top:
    ``[front_top, front_bot, rear_bot, rear_top]``, where each point is
    ``(x/c, z_dat)``. Internal stiffener heights are linearly interpolated
    between the front spar ``x/c`` and rear spar ``x/c``.

    Args:
        points: Four wingbox corner coordinates ``(x/c, z_dat)``.
        spar_thickness: Outer front and rear spar thickness [mm].
        vertical_stiffeners_chordwise_pos: Chordwise positions ``x/c`` of
            internal vertical webs [-].
        vertical_stiffeners_thickness: Thicknesses of internal webs [mm].

    Returns:
        List of ``VerticalComponent`` ordered front spar, internal webs, rear spar.

    Raises:
        ValueError: If corner geometry, thicknesses, or stiffener positions are
            invalid or lengths do not match.
    """
    if len(points) != 4:
        raise ValueError(f"points must contain 4 corners, got {len(points)}")
    _require_positive("spar_thickness", spar_thickness)
    if len(vertical_stiffeners_chordwise_pos) != len(vertical_stiffeners_thickness):
        raise ValueError(
            "vertical_stiffeners_chordwise_pos and vertical_stiffeners_thickness "
            "must have the same length, got "
            f"{len(vertical_stiffeners_chordwise_pos)} and "
            f"{len(vertical_stiffeners_thickness)}"
        )

    front_xc = float(points[0][0])
    rear_xc = float(points[3][0])
    if not (math.isfinite(front_xc) and math.isfinite(rear_xc) and front_xc < rear_xc):
        raise ValueError(
            f"front spar x/c ({front_xc}) must be < rear spar x/c ({rear_xc})"
        )

    h_front = abs(float(points[0][1]) - float(points[1][1]))
    h_rear = abs(float(points[2][1]) - float(points[3][1]))
    _require_positive("front spar height", h_front)
    _require_positive("rear spar height", h_rear)

    fspar = VerticalComponent(h=h_front, t=spar_thickness)
    rspar = VerticalComponent(h=h_rear, t=spar_thickness)

    top = sp.interpolate.interp1d(
        [front_xc, rear_xc], [float(points[0][1]), float(points[3][1])]
    )
    bot = sp.interpolate.interp1d(
        [front_xc, rear_xc], [float(points[1][1]), float(points[2][1])]
    )

    vert: list[VerticalComponent] = []
    for xc, t in zip(
        vertical_stiffeners_chordwise_pos,
        vertical_stiffeners_thickness,
        strict=True,
    ):
        _require_positive("stiffener thickness", t)
        if not (math.isfinite(xc) and front_xc <= xc <= rear_xc):
            raise ValueError(
                f"stiffener x/c ({xc}) must lie within [{front_xc}, {rear_xc}]"
            )
        h = abs(float(top(xc)) - float(bot(xc)))
        _require_positive("stiffener height", h)
        vert.append(VerticalComponent(h=h, t=t))

    return [fspar, *vert, rspar]


def transverse_shear_flow(
    y: float,
    chord_m: float,
    shear_distribution: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    SF: float,
    points: Sequence[tuple[float, float]],
    spar_thickness: float,
    vertical_stiffeners_chordwise_pos: Sequence[float],
    vertical_stiffeners_thickness: Sequence[float],
    tmax_dat: float,
    tmax_c: float,
) -> list[float]:
    """Compute transverse shear flow in each vertical web at span station ``y``.

    Uses the AE2111-I Reader Appendix F.1 web-only approximation:
    ``tau_max = 1.5 * SF * V(y) / sum(h_i * t_i)`` and ``q_i = -tau_max * t_i``,
    matching the WP4/WP5 web sign convention (+z downward).

    Args:
        y: Spanwise station [m].
        chord_m: Local wing chord ``c(y)`` [m].
        shear_distribution: Tuple ``(y_grid, shear_limit_n)`` of limit shear
            force along the half-span [m, N].
        SF: Ultimate-to-limit safety factor [-].
        points: Four wingbox corner coordinates ``(x/c, z_dat)``.
        spar_thickness: Outer front and rear spar thickness [mm].
        vertical_stiffeners_chordwise_pos: Chordwise positions ``x/c`` of
            internal webs [-].
        vertical_stiffeners_thickness: Thicknesses of internal webs [mm].
        tmax_dat: Airfoil maximum thickness in .dat units.
        tmax_c: Airfoil maximum thickness-to-chord ratio ``(t/c)_max`` [-].

    Returns:
        List of shear flows ``q_i`` [N/m] ordered front spar, internal webs,
        rear spar (+z downward).

    Raises:
        ValueError: If any scalar parameter or cross-section input is invalid.
    """
    if not math.isfinite(y):
        raise ValueError(f"y must be finite, got {y}")
    _require_positive("chord_m", chord_m)
    _require_positive("SF", SF)
    _require_positive("tmax_dat", tmax_dat)
    _require_positive("tmax_c", tmax_c)

    factor = _PEAK_SHEAR_FACTOR * SF
    verticals = points_to_verticals(
        points,
        spar_thickness,
        vertical_stiffeners_chordwise_pos,
        vertical_stiffeners_thickness,
    )

    dat_to_m = tmax_c * chord_m / tmax_dat
    area_sum = 0.0
    for web in verticals:
        area_sum += (web.h * dat_to_m) * (web.t * _MM_TO_M)
    _require_positive("area_sum", area_sum)

    shear_force = sp.interpolate.interp1d(
        shear_distribution[0],
        shear_distribution[1],
        kind="quadratic",
        fill_value="extrapolate",
    )
    shear_stress = factor * float(shear_force(y)) / area_sum

    return [-shear_stress * web.t * _MM_TO_M for web in verticals]
