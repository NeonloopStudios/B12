# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv, Mateusz Suszynski
# Created: 2026-11-24
"""WP5.1: compute the margin of safety given a critical and actual stress distribution.

The margin of safety is the failure stress divided by the applied stress at
ultimate load. It must be more than 1.

Assumptions:

* Webs: simply supported edges, k_s for a/b -> infinity. The web is in pure
  shear. The peak transverse shear stress is peak_factor times the average, and
  only the webs carry the shear force. The stresses from the shear force and the
  torque add in every web, because the two loads come from different flight
  conditions. Thus one load cannot relieve the other: conservative.
* Skins: simply supported edges, k_c for long panels. The widest panel between
  supports carries the largest compressive stress of the skin.
* Stringers: equal-leg L-section, pinned at the ribs (K = 1). It bends about the
  axis parallel to the skin, because the skin prevents the other directions.
  The legs do not buckle locally.
* Strength: the material fails at its yield stress.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from wp51.spar_buckling import critical_buckling_stress
from wp51.stringer import euler_critical_stress, l_stringer_properties


def margin_of_safety(
    critical: NDArray[np.float64] | float, applied: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Margin of safety, failure stress / applied stress.

    Args:
        critical: Failure stress [Pa].
        applied: Applied stress at ultimate load [Pa]. The sign is not used.

    Returns:
        Margin of safety [-]. It is infinite where the applied stress is zero.

    Raises:
        ValueError: If a failure stress is not positive, or if an applied stress
            is not finite.
    """
    if not np.all(np.asarray(critical) > 0.0):
        raise ValueError(f"critical stress must be > 0, got {critical}")
    if not np.all(np.isfinite(applied)):
        raise ValueError(f"applied stress must be finite, got {applied}")
    with np.errstate(divide="ignore"):
        return np.asarray(critical / np.abs(applied), dtype=np.float64)


def web_shear_stress(
    shear: NDArray[np.float64],
    torsion_flows: NDArray[np.float64],
    heights: NDArray[np.float64],
    thicknesses: NDArray[np.float64],
    peak_factor: float,
) -> NDArray[np.float64]:
    """Shear stress in each web, from the shear force and the torque.

    tau = |q_torsion| / t + peak_factor * |V| / sum(h t)

    Args:
        shear: Ultimate shear force [N], shape (n_y,).
        torsion_flows: Ultimate web flows from the torque [N/m], shape
            (n_y, n_webs).
        heights: Web heights [m], shape (n_y, n_webs).
        thicknesses: Web thicknesses [m], shape (n_webs,).
        peak_factor: Peak / average transverse shear stress [-].

    Returns:
        Shear stress magnitude [Pa], shape (n_y, n_webs).

    Raises:
        ValueError: If a height or a thickness is not positive.
    """
    if not (np.all(heights > 0.0) and np.all(thicknesses > 0.0)):
        raise ValueError(f"web sizes must be > 0, got h {heights}, t {thicknesses}")
    tau_shear = peak_factor * np.abs(shear) / np.sum(heights * thicknesses, axis=1)
    return np.asarray(np.abs(torsion_flows) / thicknesses + tau_shear[:, None])


def web_buckling_stress(
    k: float,
    e: float,
    nu: float,
    heights: NDArray[np.float64],
    thicknesses: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Critical shear buckling stress of each web.

    Args:
        k: Shear buckling coefficient k_s [-].
        e: Young's modulus [Pa].
        nu: Poisson's ratio [-].
        heights: Web heights [m], shape (n_y, n_webs).
        thicknesses: Web thicknesses [m], shape (n_webs,).

    Returns:
        Critical stress tau_cr [Pa], shape (n_y, n_webs).
    """
    return np.column_stack(
        [
            critical_buckling_stress(k, e, nu, float(t), heights[:, i])
            for i, t in enumerate(thicknesses)
        ]
    )


def column_buckling_stress(
    k: float, e: float, leg: float, thickness: float, length: float
) -> float:
    """Critical column buckling stress of an L-stringer between two ribs.

    Euler column, sigma_cr = K pi^2 E I / (L^2 A). I is about the centroidal
    axis parallel to the skin. Both legs have the same length.

    Args:
        k: End-fixity coefficient K [-]: 1 = pinned, 4 = clamped.
        e: Young's modulus [Pa].
        leg: Stringer leg length [m].
        thickness: Stringer leg thickness [m].
        length: Bay length, rib to rib [m].

    Returns:
        Critical stress [Pa].

    Raises:
        ValueError: If an input is not positive, or if the thickness is not less
            than the leg length.
    """
    if not (min(k, e, thickness, length) > 0.0 and leg > thickness):
        raise ValueError(
            "inputs must be > 0 and leg > thickness, got "
            f"k {k}, e {e}, leg {leg}, thickness {thickness}, length {length}"
        )
    area, _, inertia = l_stringer_properties(leg, leg, thickness)
    return float(euler_critical_stress(e, inertia, area, length, k))
