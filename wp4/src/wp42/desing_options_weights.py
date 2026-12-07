# SPDX-License-Identifier: GPL-3.0-or-later
"""WP4.2: wingbox structural mass of the three design options."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_WP4_DIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "configs")]

# Adjust to your package root: use `wp4.configs...` if you run from the
# repo root, or `configs...` if you run from inside wp4/.
from configs.mat_props import MATERIAL
from configs.wp42.wingbox import (
    WINGBOX_GEOM_1,
    WINGBOX_GEOM_2,
    WINGBOX_GEOM_3,
    WingboxGeometry,
)
from configs.aircraft import WING

# Planform
C_ROOT = WING.root_chord     # m
C_TIP = C_ROOT * WING.taper     # m
HALF_SPAN = math.sqrt(WING.aspect_ratio * WING.area_m2) / 2  # m

# How the stringer count in the config is interpreted:
#   2 -> "n stringers on the top skin AND n on the bottom skin"
#   1 -> "n stringers in total at that station"
# Set this to match what your bending code (I_xx) does.
SKINS_WITH_STRINGERS = 2


def chord_integral(y0: float, y1: float) -> float:
    """Exact integral of c(y) dy from y0 to y1 (c is linear in y) [m^2]."""
    slope = (C_ROOT - C_TIP) / HALF_SPAN
    return C_ROOT * (y1 - y0) - slope * (y1**2 - y0**2) / 2


def normalised_corners(g: WingboxGeometry) -> list[tuple[float, float]]:
    """Corner points as (x/c, z/c). z is scaled from dat units to chord fractions."""
    k = g.airfoil_tmax_c / g.airfoil_tmax_dat
    return [(x, z * k) for x, z in g.points]


def wall_area_per_chord(g: WingboxGeometry) -> float:
    """
    Cross-sectional area of spars + skins divided by the local chord [m].
    Points are ordered: front-top, front-bottom, rear-bottom, rear-top.
    """
    (xft, zft), (xfb, zfb), (xrb, zrb), (xrt, zrt) = normalised_corners(g)

    h_front = abs(zfb - zft)
    h_rear = abs(zrb - zrt)
    l_bottom = math.hypot(xrb - xfb, zrb - zfb)
    l_top = math.hypot(xrt - xft, zrt - zft)

    t_spar = g.spar_thickness * 1e-3
    t_skin = g.skin_thickness * 1e-3
    return t_spar * (h_front + h_rear) + t_skin * (l_top + l_bottom)


def stiffener_area_per_chord(g: WingboxGeometry) -> float:
    """
    Area of the vertical stiffeners divided by the local chord [m].
    Height at chordwise position x is found by linear interpolation of
    the top and bottom skin lines between the front and rear spar.
    """
    if not g.vertical_stiffeners_chordwise_pos:
        return 0.0

    (xft, zft), (xfb, zfb), (xrb, zrb), (xrt, zrt) = normalised_corners(g)
    total = 0.0
    for x, t_mm in zip(g.vertical_stiffeners_chordwise_pos, g.vertical_stiffeners_thickness):
        xi = (x - xft) / (xrt - xft)
        z_top = zft + xi * (zrt - zft)
        z_bot = zfb + xi * (zrb - zfb)
        total += (t_mm * 1e-3) * abs(z_bot - z_top)
    return total


def stringer_length_total(g: WingboxGeometry) -> float:
    """Sum over all stringers of their spanwise length (half wing) [m]."""
    counts, starts_pct = g.stringers
    ends_pct = list(starts_pct[1:]) + [100]
    total = 0.0
    for n, p0, p1 in zip(counts, starts_pct, ends_pct):
        total += n * SKINS_WITH_STRINGERS * (p1 - p0) / 100 * HALF_SPAN
    return total


def wingbox_mass(g: WingboxGeometry) -> dict[str, float]:
    """Mass breakdown in kg for one wing (half-span) and for both wings."""
    rho = MATERIAL.density_kgm3
    c_int = chord_integral(0.0, HALF_SPAN)  # [m^2]

    m_walls = rho * wall_area_per_chord(g) * c_int
    m_stiff = rho * stiffener_area_per_chord(g) * c_int
    m_stringers = rho * g.stringer_area * 1e-6 * stringer_length_total(g)

    half = m_walls + m_stiff + m_stringers
    return {
        "spars+skins [kg]": m_walls,
        "vertical stiffeners [kg]": m_stiff,
        "stringers [kg]": m_stringers,
        "one wing [kg]": half,
        "both wings [kg]": 2 * half,
    }


if __name__ == "__main__":
    designs = {
        "Option 1": WINGBOX_GEOM_1,
        "Option 2": WINGBOX_GEOM_2,
        "Option 3": WINGBOX_GEOM_3,
    }
    for name, geom in designs.items():
        print(name)
        for key, val in wingbox_mass(geom).items():
            print(f"  {key:<26}{val:9.1f}")