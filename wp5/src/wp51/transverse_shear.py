# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv, Yajvin Singhal, Joanna Wolinska
# Created: 2026-12-07
"""WP5.1: calculation of the shear flow due to transverse shear in the vertical components of the wingbox."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import numpy.typing as npt
import scipy as sp
from wp42 import chord

@dataclass(frozen=True)
class VerticalComponent:
    h: float
    t: float

def points_to_verticals(
    points: list[tuple[float, float]],
    spar_thickness: float,
    vertical_stiffeners_chordwise_pos: list[float],
    vertical_stiffeners_thickness: list[float],
) -> list[VerticalComponent]:
    fspar = VerticalComponent(h = abs(points[0][1] - points[1][1]), t = spar_thickness)
    rspar = VerticalComponent(h = abs(points[2][1] - points[3][1]), t = spar_thickness)

    vert: list[VerticalComponent] = []
    for i in range(len(vertical_stiffeners_chordwise_pos)):
        t = vertical_stiffeners_thickness[i]

        top = sp.interpolate.interp1d([0, 1], [points[0][1], points[3][1]])
        bot = sp.interpolate.interp1d([0, 1], [points[1][1], points[2][1]])
        h = abs(top(vertical_stiffeners_chordwise_pos[i]) - bot(vertical_stiffeners_chordwise_pos[i]))

        vert.append(VerticalComponent(h = float(h), t = t))

    return [fspar, *vert, rspar]

def transverse_shear_flow(
    y: float,
    shear_distribution: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
    SF: float,
    points: list[tuple[float, float]],
    spar_thickness: float,
    vertical_stiffeners_chordwise_pos: list[float],
    vertical_stiffeners_thickness: list[float],
    tmax_dat: float,
    tmax_c: float,
) -> list[float]:
    factor = 1.5 #accounts for the peak stress that is underestimated by the uniform distribution
    factor *= SF
    area_sum = 0.0
    verticals: list[VerticalComponent] = points_to_verticals(points, spar_thickness, vertical_stiffeners_chordwise_pos, vertical_stiffeners_thickness)

    print(verticals)

    for i in range(len(verticals)):
        area_sum += (verticals[i].h * tmax_c * chord.chord(y) / tmax_dat) * (verticals[i].t * 1e-3)

    shear_force = sp.interpolate.interp1d(shear_distribution[0], shear_distribution[1], kind="quadratic", fill_value="extrapolate")
    shear_stress = factor * float(shear_force(y)) / area_sum #in N/m^2

    shear_flow: list[float] = [0.0] * (len(vertical_stiffeners_chordwise_pos) + 2)
    for i in range(len(verticals)):
        shear_flow[i] = -shear_stress * verticals[i].t * 1e-3

    return shear_flow #in N/m