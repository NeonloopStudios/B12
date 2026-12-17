import numpy as np
import sys
from pathlib import Path

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

r = 10 #= a/t

def l_stringer_properties(a, b, t):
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
    a, b, t = np.asarray(a), np.asarray(b), np.asarray(t)

    # Rectangle 1: flange
    A_f = a * t
    z_f = t / 2
    I_f = a * t**3 / 12

    # Rectangle 2: web (above the flange)
    h_w = b - t
    A_w = t * h_w
    z_w = t + h_w / 2
    I_w = t * h_w**3 / 12

    A = A_f + A_w
    z_c = (A_f * z_f + A_w * z_w) / A

    # Parallel axis theorem
    I = (I_f + A_f * (z_f - z_c) ** 2) + (I_w + A_w * (z_w - z_c) ** 2)
    return A, z_c, I

def euler_critical_stress(E, I, A, L, K=1.0):
    return K * np.pi**2 * E * I / ( L**2 * A)



def t_required(E, L, sigma_cr, K=1.0, r=10):

    return  L / (np.pi * K) *(2 * r - 1) * np.sqrt(12 * sigma_cr / (E * (5 * r**4 - 10 * r**3 + 11 * r**2 - 6 * r + 1)))