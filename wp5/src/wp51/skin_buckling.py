# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-10
"""WP5.1: critical compressive buckling stress of the wing skin along the half-span.

The skin between two supports (spars, internal spars, stringers) buckles as a
flat plate, simply supported on all four sides (Megson, sec. 9.6):

    sigma_cr = k_c pi^2 E / (12 (1 - nu^2)) * (t_sk / b_sk)^2

b_sk is the widest panel of the skin at the station: the widest panel governs.
The panel widths come from wp51.section.build_cross_section (stringers spaced
uniformly between the front and rear spar).

Assumption: k_c does not depend on the rib spacing. k_c = 4 is the minimum over
all aspect ratios a/b, so it is conservative for any rib spacing.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from wp51.config import BoxProfile, WingboxOption, WingPlanform
from wp51.section import build_cross_section
from wp51.spar_buckling import critical_buckling_stress


def skin_buckling_table(
    k: float,
    e: float,
    nu: float,
    planform: WingPlanform,
    profile: BoxProfile,
    option: WingboxOption,
    n_stations: int,
    top: bool,
) -> NDArray[np.float64]:
    """Critical compressive buckling stress of the top or bottom skin.

    At a stringer drop-off station, the outboard (smaller) stringer count is
    used. This gives the wider panel and the lower stress.

    Args:
        k: Compressive buckling coefficient k_c [-].
        e: Young's modulus [Pa].
        nu: Poisson's ratio [-].
        planform: Wing planform.
        profile: Wingbox profile.
        option: Wingbox design option (skin thickness, stringers, internal spars).
        n_stations: Number of span stations, root and tip included.
        top: True for the top skin, False for the bottom skin.

    Returns:
        Array of shape (n_stations, 2). Column 0 is the span position y [m],
        from 0 to b/2. Column 1 is the critical buckling stress sigma_cr [Pa].

    Raises:
        ValueError: If n_stations is less than 2.
    """
    if not n_stations >= 2:
        raise ValueError(f"n_stations must be >= 2, got {n_stations}")
    y = np.linspace(0.0, planform.half_span_m, n_stations, dtype=np.float64)
    t = option.t_skin_top_m if top else option.t_skin_bot_m

    b = np.empty(n_stations, dtype=np.float64)
    for i in range(n_stations):
        geom = build_cross_section(planform, profile, option, float(y[i]))
        widths = geom.top_panel_widths_m if top else geom.bot_panel_widths_m
        b[i] = widths.max()

    sigma_cr = critical_buckling_stress(k, e, nu, t, b)
    return np.column_stack((y, sigma_cr))
