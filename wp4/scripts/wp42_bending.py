# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Luca Paraschiv
# Created: 2026-11-19
"""WP4.2: bending stiffness and displacement calculations from a given wing geometry."""

from __future__ import annotations

import math as m
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy as sp

_WP4_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

from configs.aircraft import WING  # noqa: E402
from configs.mat_props import AL2024_T81  # noqa: E402
from configs.paths import OUT_DIR  # noqa: E402
from configs.wp42.wingbox import WINGBOX_GEOM  # noqa: E402
from wp42 import bending_displacement, bending_figures, bending_stiffness, centroid  # noqa: E402

span = m.sqrt(WING.aspect_ratio * WING.area_m2)
E = AL2024_T81.youngs_modulus_pa

ctr_out = centroid.centroid_quad(
    points=WINGBOX_GEOM.points,
    tmax_ul=WINGBOX_GEOM.airfoil_tmax_dat,
    tmax_c=WINGBOX_GEOM.airfoil_tmax_c,
)


def I_xx(y: float) -> float:
    return bending_stiffness.I_xx(
        points=WINGBOX_GEOM.points,
        y=y,
        t_sp=WINGBOX_GEOM.spar_thickness,
        t_sk=WINGBOX_GEOM.skin_thickness,
        centroid=ctr_out[0],
        dat_to_c=WINGBOX_GEOM.airfoil_tmax_c / WINGBOX_GEOM.airfoil_tmax_dat,
        stringers=WINGBOX_GEOM.stringers,
        stringer_area=WINGBOX_GEOM.stringer_area,
        halfspan=span / 2,
    )


def load_moment(path: Path) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    data = np.loadtxt(path, comments="#", dtype=np.float64)
    return (data[:, 0], data[:, 1])


def displacement(path: Path, name: str, *, show: bool = False) -> float:
    """
    Filename is for a file in out/wp41 and without the extension.
    """
    b_station, m_station = load_moment(path)  # m, half-span position and internal moment
    v: list[float] = [0.0] * b_station.size  # vertical wing displacement
    theta: list[float] = [0.0] * b_station.size  # slope of the wing

    for i in range(b_station.size - 1):
        y0, y1 = float(b_station[i]), float(b_station[i + 1])

        # slope change
        dtheta, _ = sp.integrate.quad(
            lambda y: (
                bending_displacement.M_x(
                    y, b_station, m_station * WINGBOX_GEOM.safety_factor
                )
                / (E * I_xx(y))
            ),
            y0,
            y1,
        )
        theta[i + 1] = theta[i] + dtheta

        # beam rise
        dv, _ = sp.integrate.quad(
            lambda y: theta[i] + (theta[i + 1] - theta[i]) * ((y - y0) / (y1 - y0)),
            y0,
            y1,
        )

        v[i + 1] = v[i] - dv

    v_tip = v[b_station.size - 1]
    print(f"Input internal moment: {name}")
    print(f"v_tip {round(v_tip, 2)} m, {round(100 * abs(v_tip) / span, 2)}% of wingspan")
    print(f"theta_tip {round(theta[b_station.size - 1], 2)} rad")

    fig = bending_figures.bending_plot(b_station, m_station, I_xx, v)
    out_path = OUT_DIR / "wp42" / ("bending_plot_" + name + ".pdf")
    fig.savefig(out_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return v_tip


def main() -> None:
    path_pos = _WP4_DIR / "out" / "wp41" / "bending" / "worst_positive.txt"
    path_neg = _WP4_DIR / "out" / "wp41" / "bending" / "worst_negative.txt"
    displacement(path_pos, "worst_positive")
    displacement(path_neg, "worst_negative")


if __name__ == "__main__":
    main()