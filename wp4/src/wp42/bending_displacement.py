# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-11-24
"""WP4.2: calculation of spanwise displacement of the wing due to bending, given a wingbox stiffness per unit chord and a moment distribution."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy as sp


def M_x(
    y: float,
    b: npt.NDArray[np.float64],
    m: npt.NDArray[np.float64],
) -> float:
    s = sp.interpolate.interp1d(b, m, kind="quadratic", fill_value="extrapolate")
    return float(s(y))