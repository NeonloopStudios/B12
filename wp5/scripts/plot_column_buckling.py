import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


_WP5_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP5_DIR), str(_WP5_DIR / "src")]

from wp51.stringer import l_stringer_properties
from wp51.stringer import euler_critical_stress
from wp51.stringer import t_required

E = 72.4e9                               # [Pa], from materials.py later (AL2024-T81)
K = 1.0                                  # pinned-pinned

rib_y = np.array([1,2,3,4,5,6,8])   # rib positions [m] here, to be filled in from the wingbox geometry
t_val = 0.001
a = np.full(len(rib_y) - 1, 10 * t_val, dtype=np.float64)         # flange width per bay [m]
b = np.full(len(rib_y) - 1, 10 * t_val, dtype=np.float64)         # height per bay [m]
t = np.full(len(rib_y) - 1, t_val, dtype=np.float64)         # thickness per bay [m]
# ----------------------------------------------------------------------------

n_bays = len(rib_y) - 1
n_str_ = np.array([])   # stringers per bay, on top and bottom sides


L = np.diff(rib_y)                         # bay lengths [m]
A, Z_c, I = l_stringer_properties(a, b, t)   # vectorised: one value per bay
sigma_cr = euler_critical_stress(E, I, A, L, K)   # [Pa], one per bay

print(sigma_cr / 1e6, "MPa")  # print in MPa

sigma_target = 150e6
t_req = t_required(E, L, sigma_target, K, r=10)   # [m], one per bay
print(t_req * 1e3, "mm")  # print in mm

fractions = np.array([0.0, 0.5, 0.9])                          # 0 %, 50 %, 90 % of each bay
y_pts = rib_y[:-1, None] + fractions[None, :] * L[:, None]     # shape (n_bays, 3)
sigma_pts = np.repeat(sigma_cr[:, None], 3, axis=1) / 1e6      # [MPa], same value per bay

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(y_pts.ravel(), sigma_pts.ravel(), "o", label="Column buckling stress")
ax.set_xlabel("Spanwise position y [m]")
ax.set_ylabel("Critical stress [MPa]")
ax.set_title("Stringer column buckling stress per bay")
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
ax.legend()
fig.tight_layout()
for y in rib_y: ax.axvline(y, color="grey", linestyle=":", alpha=0.5)
plt.show()