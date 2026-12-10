# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv, Yajvin Singhal, Joanna Wolinska
# Created: 2026-12-07
"""WP5.1: calculation of the shear flow due to transverse shear in the vertical components of the wingbox."""

from dataclasses import dataclass

@dataclass(frozen=True)
class VerticalComponent:
    h: float
    t: float

def transverse_shear_stress(shear_force: float, verticals: VerticalComponent):
    factor = 1.5 #accounts for the peak stress that is underestimated by the uniform distribution
    area_sum = 0

    for i in range(verticals.length):
        area_sum += verticals[i].h * verticals[i].t

    return factor * shear_force / area_sum
