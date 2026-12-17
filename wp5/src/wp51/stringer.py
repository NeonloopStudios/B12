from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import sys
from pathlib import Path

_FloatOrArray = float | NDArray[np.float64]

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

r = 10 #= a/t

def l_stringer_properties(
    a: _FloatOrArray, b: _FloatOrArray, t: _FloatOrArray
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Area, centroid height and second moment of area of an L-stringer.

    I is taken about the centroidal axis parallel to the skin
    (the axis the stringer bends about when it buckles as a column).

    Parameters (all in metres, scalars or numpy arrays of equal shape)
    ----------
    a : flange width (along the skin)
    b : total height of the L, measured from the skin
    t : thickness (flange and web)

    Returns
    -------
    A   : cross-sectional area [m^2]
    z_c : centroid height above the skin-side face [m]
    I   : second moment of area about the centroidal axis [m^4]
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    t_arr = np.asarray(t, dtype=np.float64)

    # Rectangle 1: flange
    A_f = a_arr * t_arr
    z_f = t_arr / 2
    I_f = a_arr * t_arr**3 / 12

    # Rectangle 2: web (above the flange)
    h_w = b_arr - t_arr
    A_w = t_arr * h_w
    z_w = t_arr + h_w / 2
    I_w = t_arr * h_w**3 / 12

    A = A_f + A_w
    z_c = (A_f * z_f + A_w * z_w) / A

    # Parallel axis theorem
    I = (I_f + A_f * (z_f - z_c) ** 2) + (I_w + A_w * (z_w - z_c) ** 2)
    return A, z_c, I

def euler_critical_stress(
    E: float,
    I: _FloatOrArray,
    A: _FloatOrArray,
    L: _FloatOrArray,
    K: float = 1.0,
) -> NDArray[np.float64]:
    return np.asarray(K * np.pi**2 * E * I / (L**2 * A), dtype=np.float64)



def t_required(
    E: float,
    L: _FloatOrArray,
    sigma_cr: _FloatOrArray,
    K: float = 1.0,
    r: float = 10.0,
) -> NDArray[np.float64]:

    return np.asarray(
        L
        / (np.pi * np.sqrt(K))
        * (2 * r - 1)
        * np.sqrt(12 * sigma_cr / (E * (5 * r**4 - 10 * r**3 + 11 * r**2 - 6 * r + 1))),
        dtype=np.float64,
    )