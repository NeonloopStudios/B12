# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mateusz Suszynski
# Created: 2026-12-10
"""Unit tests for wp51.skin_buckling (skin panel buckling, Megson sec. 9.6).

Test wing: S = 50 m^2, AR = 8 (b/2 = 10 m), taper 0.5, root chord 3 m.
Test box: spars at x/c = 0.2 and 0.7, flat top skin (length 0.5 c), bottom
skin sloped by 0.02 c (length hypot(0.5, 0.02) c).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from wp51.config import (
    BoxProfile,
    InternalSpar,
    StringerZone,
    WingboxOption,
    WingPlanform,
)
from wp51.skin_buckling import skin_buckling_table

E_PA = 72.4e9
NU = 0.33
K_C = 4.0
COEF = K_C * math.pi**2 * E_PA / (12.0 * (1.0 - NU**2))

PLANFORM = WingPlanform(
    area_m2=50.0,
    aspect_ratio=8.0,
    taper=0.5,
    root_chord_m=3.0,
    fuselage_diameter_m=2.0,
    engine_y_m=4.0,
)
PROFILE = BoxProfile(
    front_spar_xc=0.2,
    rear_spar_xc=0.7,
    front_top_z_dat=-5.0,
    front_bot_z_dat=5.0,
    rear_top_z_dat=-5.0,
    rear_bot_z_dat=3.0,
    airfoil_tmax_dat=10.0,
    airfoil_tmax_c=0.1,
)


def _option(
    zones: tuple[StringerZone, ...],
    internal: tuple[InternalSpar, ...] = (),
) -> WingboxOption:
    """Test option with 5 mm skins, the given stringer zones and internal spars."""
    has_stringers = any(z.count_per_skin > 0 for z in zones)
    return WingboxOption(
        name="test",
        description="test option",
        t_skin_top_m=0.005,
        t_skin_bot_m=0.005,
        t_front_spar_m=0.005,
        t_rear_spar_m=0.005,
        stringer_zones=zones,
        stringer_area_m2=4.0e-4 if has_stringers else 0.0,
        internal_spars=internal,
        include_internal_spars_in_bending=False,
    )


NO_STRINGERS = (StringerZone(eta_start=0.0, count_per_skin=0),)


def test_skin_buckling_table_shape_and_span_ends() -> None:
    """One row per station, y from 0 to b/2."""
    tab = skin_buckling_table(
        K_C, E_PA, NU, PLANFORM, PROFILE, _option(NO_STRINGERS), 11, True
    )

    assert tab.shape == (11, 2)
    assert tab.dtype == np.float64
    assert tab[0, 0] == pytest.approx(0.0)
    assert tab[-1, 0] == pytest.approx(10.0)


def test_skin_buckling_table_no_stringers_full_skin_hand_value() -> None:
    """Root, top skin: b = 0.5 * 3 m = 1.5 m, t = 5 mm: sigma_cr = 2.96994 MPa."""
    tab = skin_buckling_table(
        K_C, E_PA, NU, PLANFORM, PROFILE, _option(NO_STRINGERS), 11, True
    )

    assert tab[0, 1] == pytest.approx(2.969943e6, rel=1e-6)


def test_skin_buckling_table_bottom_skin_uses_inclined_length() -> None:
    """Root, bottom skin: b = hypot(1.5, 0.06) m, t = 5 mm: sigma_cr = 2.96520 MPa."""
    tab = skin_buckling_table(
        K_C, E_PA, NU, PLANFORM, PROFILE, _option(NO_STRINGERS), 11, False
    )

    assert tab[0, 1] == pytest.approx(2.965199e6, rel=1e-6)


def test_skin_buckling_table_stringer_drop_off_uses_outboard_count() -> None:
    """3 stringers inboard of eta = 0.5, 1 outboard; flat top skin.

    y = 0: c = 3.0 m, 4 panels, b = 1.5 / 4 = 0.375 m.
    y = 5 m (eta = 0.5, outboard count): c = 2.25 m, 2 panels, b = 0.5625 m.
    """
    zones = (
        StringerZone(eta_start=0.0, count_per_skin=3),
        StringerZone(eta_start=0.5, count_per_skin=1),
    )

    tab = skin_buckling_table(K_C, E_PA, NU, PLANFORM, PROFILE, _option(zones), 3, True)

    assert tab[0, 1] == pytest.approx(COEF * (0.005 / 0.375) ** 2)
    assert tab[1, 1] == pytest.approx(COEF * (0.005 / 0.5625) ** 2)


def test_skin_buckling_table_internal_spar_splits_panel() -> None:
    """No stringers, internal spar at x/c = 0.3: widest panel 0.3..0.7 = 0.4 c."""
    option = _option(NO_STRINGERS, (InternalSpar(xc=0.3, thickness_m=0.004),))

    tab = skin_buckling_table(K_C, E_PA, NU, PLANFORM, PROFILE, option, 11, True)

    assert tab[0, 1] == pytest.approx(COEF * (0.005 / (0.4 * 3.0)) ** 2)


def test_skin_buckling_table_one_station_raises() -> None:
    """Fewer than two stations."""
    with pytest.raises(ValueError, match="n_stations"):
        skin_buckling_table(
            K_C, E_PA, NU, PLANFORM, PROFILE, _option(NO_STRINGERS), 1, True
        )
