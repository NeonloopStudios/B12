# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-03
"""Tests of configs.wp43.settings: LiftCoefficients and DesignSpeeds validation."""

from __future__ import annotations

import dataclasses

import pytest

from configs.wp43.settings import (
    ALTITUDES_M,
    CL,
    N_FLAPS,
    N_MIN,
    SPEEDS,
    DesignSpeeds,
    LiftCoefficients,
)


def test_design_constants_are_valid_and_ordered() -> None:
    assert 0.0 < CL.cl_max_clean < CL.cl_max_takeoff <= CL.cl_max_app <= CL.cl_max_landing
    assert SPEEDS.v_c_eas_ms > 0.0
    assert 0.0 < SPEEDS.m_c < 1.0 - SPEEDS.dm_d
    assert N_MIN == -1.0
    assert N_FLAPS == 2.0
    assert ALTITUDES_M == (0.0, 35_000 * 0.3048)


@pytest.mark.parametrize(
    "change",
    [
        {"cl_max_clean": 0.0},
        {"cl_max_clean": -0.5},
        {"cl_max_takeoff": 1.4},  # below clean
        {"cl_max_app": 2.1},  # below takeoff
        {"cl_max_landing": 2.5},  # below approach
    ],
)
def test_lift_coefficients_invalid_value_raises(change: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(CL, **change)


@pytest.mark.parametrize(
    "change",
    [
        {"v_c_eas_ms": 0.0},
        {"v_c_eas_ms": -10.0},
        {"m_c": 0.0},
        {"m_c": 0.96},  # M_C + dm_d >= 1
        {"k_vd": 1.0},
        {"dm_d": 0.04},  # below CS 25.335(b) 0.05 minimum
        {"k_vf_takeoff": 1.5},  # below CS 25.335(e) 1.6 minimum
        {"k_vf_approach": 1.7},  # below CS 25.335(e) 1.8 minimum
        {"k_vf_landing": 1.7},  # below CS 25.335(e) 1.8 minimum
    ],
)
def test_design_speeds_invalid_value_raises(change: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        dataclasses.replace(SPEEDS, **change)


def test_settings_dataclasses_are_frozen() -> None:
    assert isinstance(CL, LiftCoefficients)
    assert isinstance(SPEEDS, DesignSpeeds)
    with pytest.raises(dataclasses.FrozenInstanceError):
        CL.cl_max_clean = 1.8  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        SPEEDS.m_c = 0.80  # type: ignore[misc]
