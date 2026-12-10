# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Yajvin Singhal and Rodrigo Rodrigues
# Created: 2026-11-26
"""WP5.1: torsional shear flows in the skins and spar webs of the wing box."""

from __future__ import annotations

import sys
from pathlib import Path

_WP5_DIR = Path(__file__).resolve().parents[1]
_WP4_DIR = _WP5_DIR.parent / "wp4"
# Only wp4 goes on sys.path: both wp4 and wp5 have a `configs` package, so adding
# wp5 as well would make `import configs` ambiguous.
sys.path[:0] = [str(_WP4_DIR), str(_WP4_DIR / "src")]

WP5_OUT_DIR = _WP5_DIR / "out"

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
from configs.mat_props import MATERIAL  # noqa: E402
from configs.paths import OUT_DIR as WP4_OUT_DIR  # noqa: E402
from configs.wp42.wingbox import WINGBOX_GEOM  # noqa: E402
from wp42.chord import chord  # noqa: E402
from wp42.torsional_displacement import (  # noqa: E402
    JDistribution,
    WallShearFlows,
    compute_J_distribution,
    load_torque_csv,
    torsion_shear_flows,
)