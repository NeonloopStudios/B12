# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-07
"""WP5.1: critical shear buckling stress of the spar webs along the half-span.

Plate buckling stress (eq. 9.6), with the shear buckling coefficient k_s:

    tau_cr = k_s pi^2 E / (12 (1 - nu^2)) * (t / b)^2

The plate width b is the short side of the web: the local web height. The web
height is a fixed fraction of the local chord, and the chord of a
straight-tapered wing is

    c(y) = c_r (1 - (1 - taper) y / (b/2)).

Assumption: k_s does not depend on the web height. It is the asymptotic value
for the edge clamping (a/b -> infinity).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray


def height_over_chord(
    z_top_dat: float, z_bottom_dat: float, tmax_dat: float, tmax_c: float
) -> float:
    """Web height as a fraction of the chord, from .dat-unit corner points.

    Args:
        z_top_dat: z of the top web corner [.dat units].
        z_bottom_dat: z of the bottom web corner [.dat units].
        tmax_dat: Airfoil maximum thickness [.dat units].
        tmax_c: Airfoil maximum thickness as a fraction of the chord [-].

    Returns:
        Web height divided by the chord [-].

    Raises:
        ValueError: If the top corner is not above the bottom corner, or if
            tmax_dat is not positive.
    """
    if not z_top_dat > z_bottom_dat:
        raise ValueError(
            f"z_top_dat ({z_top_dat}) must be > z_bottom_dat ({z_bottom_dat})"
        )
    if not tmax_dat > 0.0:
        raise ValueError(f"tmax_dat must be > 0, got {tmax_dat}")
    return (z_top_dat - z_bottom_dat) * tmax_c / tmax_dat


def spar_heights_over_chord(
    points: Sequence[tuple[float, float]], tmax_dat: float, tmax_c: float
) -> tuple[float, float, float, float]:
    """Positions and heights of the front and rear spar, from the wingbox corners.

    The front spar is at the smallest x, the rear spar at the largest x. At each
    spar the top corner is the larger z. The order of the points does not
    matter.

    Args:
        points: Four wingbox corners (x/c, z in .dat units).
        tmax_dat: Airfoil maximum thickness [.dat units].
        tmax_c: Airfoil maximum thickness as a fraction of the chord [-].

    Returns:
        Front spar x/c, front spar height / c, rear spar x/c, rear spar
        height / c.

    Raises:
        ValueError: If there are not four corners, or not two corners at each
            spar.
    """
    if not len(points) == 4:
        raise ValueError(f"need 4 wingbox corners, got {len(points)}: {points}")
    front_x_c = min(x for x, _ in points)
    rear_x_c = max(x for x, _ in points)
    front_z = [z for x, z in points if x == front_x_c]
    rear_z = [z for x, z in points if x == rear_x_c]
    if not (len(front_z) == 2 and len(rear_z) == 2):
        raise ValueError(f"need 2 corners at each spar, got {points}")
    front_height_c = height_over_chord(max(front_z), min(front_z), tmax_dat, tmax_c)
    rear_height_c = height_over_chord(max(rear_z), min(rear_z), tmax_dat, tmax_c)
    return front_x_c, front_height_c, rear_x_c, rear_height_c


def interpolated_height_over_chord(
    x_c: float,
    front_x_c: float,
    front_height_c: float,
    rear_x_c: float,
    rear_height_c: float,
) -> float:
    """Height of a web between the spars, as a fraction of the chord.

    The top and bottom corners of the web are on the straight wingbox lines
    that connect the spar tops and the spar bottoms. Thus the height changes
    linearly from the front spar to the rear spar.

    Args:
        x_c: Chordwise position of the web [-].
        front_x_c: Chordwise position of the front spar [-].
        front_height_c: Front spar height divided by the chord [-].
        rear_x_c: Chordwise position of the rear spar [-].
        rear_height_c: Rear spar height divided by the chord [-].

    Returns:
        Web height divided by the chord [-].

    Raises:
        ValueError: If x_c is not between the front and the rear spar.
    """
    if not front_x_c <= x_c <= rear_x_c:
        raise ValueError(
            f"x_c ({x_c}) must be in [{front_x_c}, {rear_x_c}] (front to rear spar)"
        )
    fraction = (x_c - front_x_c) / (rear_x_c - front_x_c)
    return front_height_c + (rear_height_c - front_height_c) * fraction


def critical_buckling_stress(
    k: float, e: float, nu: float, t: float, b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Critical buckling stress of a flat plate, eq. 9.6.

    With a shear coefficient k_s, the result is tau_cr.

    Args:
        k: Buckling coefficient [-].
        e: Young's modulus [Pa].
        nu: Poisson's ratio [-].
        t: Plate thickness [m].
        b: Loaded plate width, one value per station [m].

    Returns:
        Critical buckling stress, one value per station [Pa].

    Raises:
        ValueError: If t is not positive, or if a value of b is not positive.
    """
    if not t > 0.0:
        raise ValueError(f"t must be > 0, got {t}")
    if not np.all(b > 0.0):
        raise ValueError(f"b must be > 0 at all stations, got min {b.min()}")
    return k * math.pi**2 * e / (12.0 * (1.0 - nu**2)) * (t / b) ** 2


def spar_buckling_table(
    k: float,
    e: float,
    nu: float,
    t: float,
    height_c: float,
    root_chord: float,
    taper: float,
    half_span: float,
    n_stations: int,
) -> NDArray[np.float64]:
    """Critical shear buckling stress of one web along the half-span.

    Args:
        k: Shear buckling coefficient k_s [-].
        e: Young's modulus [Pa].
        nu: Poisson's ratio [-].
        t: Web thickness [m].
        height_c: Web height divided by the chord [-].
        root_chord: Root chord [m].
        taper: Tip chord divided by root chord [-].
        half_span: Half-span b/2 [m].
        n_stations: Number of span stations, root and tip included.

    Returns:
        Array of shape (n_stations, 2). Column 0 is the span position y [m],
        from 0 to b/2. Column 1 is the critical shear buckling stress
        tau_cr [Pa].

    Raises:
        ValueError: If n_stations is less than 2.
    """
    if not n_stations >= 2:
        raise ValueError(f"n_stations must be >= 2, got {n_stations}")
    y = np.linspace(0.0, half_span, n_stations, dtype=np.float64)
    chord = root_chord * (1.0 - (1.0 - taper) * y / half_span)
    tau_cr = critical_buckling_stress(k, e, nu, t, height_c * chord)
    return np.column_stack((y, tau_cr))
