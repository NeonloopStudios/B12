# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-07
"""WP5.1: inputs for the spar web buckling tables. SI units (m, Pa).

The wing and wingbox values are copies of the WP4 values, because WP5 does not
import WP4:

* wing planform: wp4/configs/aircraft.py (WING)
* wingbox corners and thicknesses: wp4/configs/wp42/wingbox.py
* material: wp4/configs/mat_props.py (AL2024_T81)
"""

from __future__ import annotations

import math
from typing import Final

# Material: AL2024-T81
YOUNGS_MODULUS_PA: Final[float] = 72.4e9
POISSONS_RATIO: Final[float] = 0.33

# Shear buckling coefficient k_s: all edges simply supported, a/b -> infinity.
# Conservative: k_s = 5.35 + 4.0 (b/a)^2 is never less than 5.35.
K_SHEAR: Final[float] = 5.35

# Number of span stations from the root (y = 0) to the tip (y = b/2)
N_STATIONS: Final[int] = 101

# Wing planform
WING_AREA_M2: Final[float] = 62.52
ASPECT_RATIO: Final[float] = 9.5
TAPER: Final[float] = 0.4
ROOT_CHORD_M: Final[float] = 3.66
HALF_SPAN_M: Final[float] = math.sqrt(WING_AREA_M2 * ASPECT_RATIO) / 2.0

# Airfoil maximum thickness: in .dat units and as a fraction of the chord
AIRFOIL_TMAX_DAT: Final[float] = 11.97
AIRFOIL_TMAX_C: Final[float] = 0.12

# Wingbox corners: x as a fraction of the chord, z in .dat units
FRONT_SPAR_X_C: Final[float] = 0.2
FRONT_SPAR_Z_TOP_DAT: Final[float] = 5.46
FRONT_SPAR_Z_BOTTOM_DAT: Final[float] = -5.4
REAR_SPAR_X_C: Final[float] = 0.7
REAR_SPAR_Z_TOP_DAT: Final[float] = 2.8
REAR_SPAR_Z_BOTTOM_DAT: Final[float] = -4.51

# Design 1: manufacturing cost-effective
DESIGN_1_SPAR_THICKNESS_M: Final[float] = 3.0e-3

# Design 2: minimized mass (bending-optimized)
DESIGN_2_SPAR_THICKNESS_M: Final[float] = 2.0e-3

# Design 3: lowered max stress in skin, with two vertical stiffeners
DESIGN_3_SPAR_THICKNESS_M: Final[float] = 8.0e-3
DESIGN_3_STIFFENER_1_X_C: Final[float] = 0.35
DESIGN_3_STIFFENER_1_THICKNESS_M: Final[float] = 4.0e-3
DESIGN_3_STIFFENER_2_X_C: Final[float] = 0.55
DESIGN_3_STIFFENER_2_THICKNESS_M: Final[float] = 4.0e-3
