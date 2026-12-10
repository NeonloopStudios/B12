# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-12-07
"""
WP5.1: compute the critical stresses for buckling and compressive failure of the wingbox components.
Compute the actual stresses due to the design load cases and output the margin of safety.

Spar web shear buckling: one table per web (spars and vertical
stiffeners of the WP4 cross-sections). Each table has shape (n_stations, 2):
span position y [m] and critical shear buckling stress tau_cr [Pa]. All web
edges simply supported.

Skin compressive buckling: one table per skin (top and bottom) of each design
option in wingbox_options.json. Each table has shape (n_stations, 2): span
position y [m] and critical buckling stress sigma_cr [Pa] of the widest panel.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_WP5_DIR = Path(__file__).resolve().parents[1]
_WP4_DIR = _WP5_DIR.parent / "wp4"
sys.path[:0] = [
    str(_WP5_DIR / "src"),
    str(_WP5_DIR / "configs" / "wp51"),
    str(_WP4_DIR),
]

import numpy as np  # noqa: E402
import spar_buckling_config as cfg  # noqa: E402
from configs.wp42.wingbox import WingboxGeometry  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from wp51.config import WP51Config, load_config  # noqa: E402
from wp51.skin_buckling import skin_buckling_table  # noqa: E402
from wp51.spar_buckling import (  # noqa: E402
    interpolated_height_over_chord,
    spar_buckling_table,
    spar_heights_over_chord,
)

logger = logging.getLogger("wp51_stress_buckling")


def main() -> None:
    """Make the spar web and skin buckling tables of the three designs."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )

    # Design 1: manufacturing cost-effective
    d1_front, d1_rear, d1_stiffeners = _design_tables(cfg.DESIGN_1)

    # Design 2: minimized mass
    d2_front, d2_rear, d2_stiffeners = _design_tables(cfg.DESIGN_2)

    # Design 3: lowered max stress in skin
    d3_front, d3_rear, d3_stiffeners = _design_tables(cfg.DESIGN_3)

    _log_design("design 1", d1_front, d1_rear, d1_stiffeners)
    _log_design("design 2", d2_front, d2_rear, d2_stiffeners)
    _log_design("design 3", d3_front, d3_rear, d3_stiffeners)

    # Skin buckling: design options from wingbox_options.json
    wb = load_config(cfg.WINGBOX_OPTIONS_JSON)
    d1_top = _skin_table(wb, "option_1", top=True)
    d1_bottom = _skin_table(wb, "option_1", top=False)
    d2_top = _skin_table(wb, "option_2", top=True)
    d2_bottom = _skin_table(wb, "option_2", top=False)
    d3_top = _skin_table(wb, "option_3", top=True)
    d3_bottom = _skin_table(wb, "option_3", top=False)

    skin_tables = (
        ("design 1 top skin", d1_top),
        ("design 1 bottom skin", d1_bottom),
        ("design 2 top skin", d2_top),
        ("design 2 bottom skin", d2_bottom),
        ("design 3 top skin", d3_top),
        ("design 3 bottom skin", d3_bottom),
    )
    for name, tab in skin_tables:
        logger.info(
            "%s: sigma_cr root %.1f MPa, tip %.1f MPa",
            name,
            tab[0, 1] / 1e6,
            tab[-1, 1] / 1e6,
        )


def _skin_table(wb: WP51Config, option: str, top: bool) -> NDArray[np.float64]:
    """Skin buckling table of one skin of one design option."""
    return skin_buckling_table(
        cfg.K_COMPRESSION,
        wb.material.youngs_modulus_pa,
        wb.material.poissons_ratio,
        wb.planform,
        wb.profile,
        wb.option_by_name(option),
        cfg.N_STATIONS,
        top,
    )


def _design_tables(
    geom: WingboxGeometry,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[NDArray[np.float64]]]:
    """Front spar, rear spar and stiffener tables (in WP4 order) of one design."""
    front_x_c, front_h_c, rear_x_c, rear_h_c = spar_heights_over_chord(
        geom.points, geom.airfoil_tmax_dat, geom.airfoil_tmax_c
    )
    t_spar = geom.spar_thickness * cfg.MM_TO_M
    front = _web_table(t_spar, front_h_c)
    rear = _web_table(t_spar, rear_h_c)

    stiffeners = []
    for x_c, t_mm in zip(
        geom.vertical_stiffeners_chordwise_pos,
        geom.vertical_stiffeners_thickness,
        strict=True,
    ):
        h_c = interpolated_height_over_chord(
            x_c, front_x_c, front_h_c, rear_x_c, rear_h_c
        )
        stiffeners.append(_web_table(t_mm * cfg.MM_TO_M, h_c))
    return front, rear, stiffeners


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


def _log_design(
    design: str,
    front: NDArray[np.float64],
    rear: NDArray[np.float64],
    stiffeners: list[NDArray[np.float64]],
) -> None:
    """Log the root and tip tau_cr of every web of one design."""
    named_tables = [("front spar", front), ("rear spar", rear)]
    for i, tab in enumerate(stiffeners, start=1):
        named_tables.append((f"stiffener {i}", tab))
    for name, tab in named_tables:
        logger.info(
            "%s %s: tau_cr root %.1f MPa, tip %.1f MPa",
            design,
            name,
            tab[0, 1] / 1e6,
            tab[-1, 1] / 1e6,
        )


if __name__ == "__main__":
    main()
