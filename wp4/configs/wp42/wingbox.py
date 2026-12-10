# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-11-24
"""WP4.2: wingbox geometry definition."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

@dataclass(frozen=True)
class WingboxGeometry:
    """
    _c refers to the value being as a fraction of the chord
    (x,z) points describe geometry; x-coord is as a fraction of chord, z-coord is in dat units
    points must be given sequentially in CCW order starting from negative z-dir on the front spar
    """
    points: list[tuple[float, float]]
    airfoil_tmax_dat: float #max thickness of the airfoil in dat file units
    airfoil_tmax_c: float
    safety_factor: float
    spar_thickness: float
    skin_thickness: float
    stringers: tuple[list[int], list[int]] #first list is nr of stringer; second is percent of half-span from 0 to 100
    stringer_area: float
    vertical_stiffeners_chordwise_pos: list[float]
    vertical_stiffeners_thickness: list[float]

#Manufacturing cost-effective
WINGBOX_GEOM_1: Final[WingboxGeometry] = WingboxGeometry(
    points = [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8), (0.7, -4.51)],
    airfoil_tmax_dat = 11.97, #dat
    airfoil_tmax_c = 0.12,
    safety_factor = 1.5,
    spar_thickness = 10, #mm
    skin_thickness = 7, #mm
    stringers = (
        [0],
        [0]
    ),
    stringer_area = 0, #mm^2
    vertical_stiffeners_chordwise_pos = [],
    vertical_stiffeners_thickness = []
)

#Minimized mass (bending-optimized)
WINGBOX_GEOM_2: Final[WingboxGeometry] = WingboxGeometry(
    points = [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8), (0.7, -4.51)],
    airfoil_tmax_dat = 11.97, #dat
    airfoil_tmax_c = 0.12,
    safety_factor = 1.5,
    spar_thickness = 5, #mm
    skin_thickness = 6, #mm
    stringers = (
        [10, 6, 2],
        [0, 40, 60]
    ),
    stringer_area = 400, #mm^2
    vertical_stiffeners_chordwise_pos = [],
    vertical_stiffeners_thickness = []
)

#Lowered max stress in skin
WINGBOX_GEOM_3: Final[WingboxGeometry] = WingboxGeometry(
    points = [(0.2, -5.4), (0.2, 5.46), (0.7, 2.8), (0.7, -4.51)],
    airfoil_tmax_dat = 11.97, #dat
    airfoil_tmax_c = 0.12,
    safety_factor = 1.5,
    spar_thickness = 8, #mm
    skin_thickness = 8, #mm
    stringers = (
        [10, 6, 2],
        [0, 40, 60]
    ),
    stringer_area = 400, #mm^2
    vertical_stiffeners_chordwise_pos = [0.35, 0.55],
    vertical_stiffeners_thickness = [4, 4]
)

WINGBOX_GEOM: Final[WingboxGeometry] = WINGBOX_GEOM_3