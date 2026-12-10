# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-07
"""WP5.1: inputs for the spar web and skin buckling tables. SI units (m, Pa).

Spar webs: the wing, the material and the wingbox cross-sections come directly
from WP4:

* wing planform: wp4/configs/aircraft.py (WING)
* material: wp4/configs/mat_props.py (MATERIAL)
* wingbox cross-sections: wp4/configs/wp42/wingbox.py

wp4 must be on sys.path before this module is imported. WP4 gives the wingbox
thicknesses in mm: multiply them by MM_TO_M.

Skins: the wing, the material and the design options come from the WP5.1 file
wingbox_options.json (WINGBOX_OPTIONS_JSON), read with wp51.config.load_config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from configs.aircraft import WING
from configs.mat_props import MATERIAL
from configs.wp42.wingbox import (
    WINGBOX_GEOM_1,
    WINGBOX_GEOM_2,
    WINGBOX_GEOM_3,
    WingboxGeometry,
)

# Material (WP4)
YOUNGS_MODULUS_PA: Final[float] = MATERIAL.youngs_modulus_pa
POISSONS_RATIO: Final[float] = MATERIAL.poissons_ratio

# Shear buckling coefficient k_s: all edges simply supported, a/b -> infinity.
# Conservative: k_s = 5.35 + 4.0 (b/a)^2 is never less than 5.35.
K_SHEAR: Final[float] = 5.35

# Compressive buckling coefficient k_c of the skin panels: all edges simply
# supported. k_c = 4 is the minimum over all a/b, so it is conservative.
K_COMPRESSION: Final[float] = 4.0

# WP5.1 design options with the stringer layout (skin buckling input)
WINGBOX_OPTIONS_JSON: Final[Path] = Path(__file__).resolve().parent / (
    "wingbox_options.json"
)

# Number of span stations from the root (y = 0) to the tip (y = b/2)
N_STATIONS: Final[int] = 101

# Wing planform (WP4)
TAPER: Final[float] = WING.taper
ROOT_CHORD_M: Final[float] = WING.root_chord
HALF_SPAN_M: Final[float] = WING.half_span_m

# WP4 thickness unit (mm) to m
MM_TO_M: Final[float] = 1.0e-3

# Wingbox cross-sections (WP4)
DESIGN_1: Final[WingboxGeometry] = WINGBOX_GEOM_1  # manufacturing cost-effective
DESIGN_2: Final[WingboxGeometry] = WINGBOX_GEOM_2  # minimized mass
DESIGN_3: Final[WingboxGeometry] = WINGBOX_GEOM_3  # lowered max stress in skin
