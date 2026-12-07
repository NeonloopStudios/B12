# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-12-07
"""
WP5.1: compute the critical stresses for buckling and compressive failure of the wingbox components.
Compute the actual stresses due to the design load cases and output the margin of safety.

Spar web shear buckling: one table per web (spars, and the design 3
stiffeners). Each table has shape (n_stations, 2): span position y [m] and
critical shear buckling stress tau_cr [Pa]. All web edges simply supported.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_WP5_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP5_DIR / "src"), str(_WP5_DIR / "configs" / "wp51")]

import numpy as np  # noqa: E402
import spar_buckling_config as cfg  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from wp51.spar_buckling import (  # noqa: E402
    height_over_chord,
    interpolated_height_over_chord,
    spar_buckling_table,
)

logger = logging.getLogger("wp51_stress_buckling")


def main() -> None:
    """Make the spar web buckling tables of the three designs."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    # Web heights as a fraction of the chord
    front_h_c = height_over_chord(
        cfg.FRONT_SPAR_Z_TOP_DAT,
        cfg.FRONT_SPAR_Z_BOTTOM_DAT,
        cfg.AIRFOIL_TMAX_DAT,
        cfg.AIRFOIL_TMAX_C,
    )
    rear_h_c = height_over_chord(
        cfg.REAR_SPAR_Z_TOP_DAT,
        cfg.REAR_SPAR_Z_BOTTOM_DAT,
        cfg.AIRFOIL_TMAX_DAT,
        cfg.AIRFOIL_TMAX_C,
    )
    stiffener_1_h_c = interpolated_height_over_chord(
        cfg.DESIGN_3_STIFFENER_1_X_C,
        cfg.FRONT_SPAR_X_C,
        front_h_c,
        cfg.REAR_SPAR_X_C,
        rear_h_c,
    )
    stiffener_2_h_c = interpolated_height_over_chord(
        cfg.DESIGN_3_STIFFENER_2_X_C,
        cfg.FRONT_SPAR_X_C,
        front_h_c,
        cfg.REAR_SPAR_X_C,
        rear_h_c,
    )

    # Design 1: manufacturing cost-effective
    d1_front = _web_table(cfg.DESIGN_1_SPAR_THICKNESS_M, front_h_c)
    d1_rear = _web_table(cfg.DESIGN_1_SPAR_THICKNESS_M, rear_h_c)

    # Design 2: minimized mass
    d2_front = _web_table(cfg.DESIGN_2_SPAR_THICKNESS_M, front_h_c)
    d2_rear = _web_table(cfg.DESIGN_2_SPAR_THICKNESS_M, rear_h_c)

    # Design 3: lowered max stress in skin
    d3_front = _web_table(cfg.DESIGN_3_SPAR_THICKNESS_M, front_h_c)
    d3_rear = _web_table(cfg.DESIGN_3_SPAR_THICKNESS_M, rear_h_c)
    d3_stiffener_1 = _web_table(cfg.DESIGN_3_STIFFENER_1_THICKNESS_M, stiffener_1_h_c)
    d3_stiffener_2 = _web_table(cfg.DESIGN_3_STIFFENER_2_THICKNESS_M, stiffener_2_h_c)

    named_tables = (
        ("design 1 front spar", d1_front),
        ("design 1 rear spar", d1_rear),
        ("design 2 front spar", d2_front),
        ("design 2 rear spar", d2_rear),
        ("design 3 front spar", d3_front),
        ("design 3 rear spar", d3_rear),
        ("design 3 stiffener 1", d3_stiffener_1),
        ("design 3 stiffener 2", d3_stiffener_2),
    )
    for name, tab in named_tables:
        logger.info(
            "%s: tau_cr root %.1f MPa, tip %.1f MPa",
            name,
            tab[0, 1] / 1e6,
            tab[-1, 1] / 1e6,
        )


def _web_table(t: float, height_c: float) -> NDArray[np.float64]:
    """Buckling table of one web with thickness t and height height_c * chord."""
    return spar_buckling_table(
        cfg.K_SHEAR,
        cfg.YOUNGS_MODULUS_PA,
        cfg.POISSONS_RATIO,
        t,
        height_c,
        cfg.ROOT_CHORD_M,
        cfg.TAPER,
        cfg.HALF_SPAN_M,
        cfg.N_STATIONS,
    )


if __name__ == "__main__":
    main()
