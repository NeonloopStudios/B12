# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""WP5.1 configuration dataclasses and JSON loader.

All quantities use SI units (m, m^2, Pa, kg/m^3). Cross-section coordinates follow
the WP4/WP5 body convention: x aft from the leading edge, y spanwise along the
right half-wing (0 to b/2), and z vertically downward.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

SUPPORTED_SCHEMA_VERSION: Final[int] = 1


def _require_positive(name: str, value: float) -> None:
    """Raise ValueError unless value is finite and strictly positive."""
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _require_non_negative(name: str, value: float) -> None:
    """Raise ValueError unless value is finite and non-negative."""
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def _require_finite(name: str, value: float) -> None:
    """Raise ValueError unless value is finite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


@dataclass(frozen=True)
class WingPlanform:
    """Straight-tapered equivalent unswept wing planform in SI units.

    Attributes:
        area_m2: Reference planform area of both halves, S [m^2].
        aspect_ratio: Aspect ratio b^2 / S [-].
        taper: Taper ratio c_tip / c_root [-].
        root_chord_m: Root chord at y = 0 [m].
        fuselage_diameter_m: Fuselage width at the wing junction [m].
        engine_y_m: Spanwise station of the engine pylon [m].
    """

    area_m2: float
    aspect_ratio: float
    taper: float
    root_chord_m: float
    fuselage_diameter_m: float
    engine_y_m: float

    def __post_init__(self) -> None:
        _require_positive("area_m2", self.area_m2)
        _require_positive("aspect_ratio", self.aspect_ratio)
        if not (math.isfinite(self.taper) and 0.0 < self.taper <= 1.0):
            raise ValueError(f"taper must be in (0, 1], got {self.taper}")
        _require_positive("root_chord_m", self.root_chord_m)
        _require_non_negative("fuselage_diameter_m", self.fuselage_diameter_m)
        if not (
            math.isfinite(self.engine_y_m)
            and self.fuselage_half_width_m < self.engine_y_m < self.half_span_m
        ):
            raise ValueError(
                f"engine_y_m ({self.engine_y_m}) must lie in "
                f"({self.fuselage_half_width_m:.4f}, {self.half_span_m:.4f})"
            )

    @property
    def span_m(self) -> float:
        """Full wingspan b = sqrt(S * AR) [m]."""
        return math.sqrt(self.area_m2 * self.aspect_ratio)

    @property
    def half_span_m(self) -> float:
        """Half-span b / 2 [m]."""
        return 0.5 * self.span_m

    @property
    def tip_chord_m(self) -> float:
        """Tip chord c_tip = taper * c_root [m]."""
        return self.taper * self.root_chord_m

    @property
    def fuselage_half_width_m(self) -> float:
        """Spanwise coordinate of the fuselage side y_fus = d_fus / 2 [m]."""
        return 0.5 * self.fuselage_diameter_m

    def chord_at(self, y_m: float) -> float:
        """Return the local chord c(y) [m] at spanwise station y_m.

        Args:
            y_m: Spanwise coordinate from the centreline [m], in [0, b/2].

        Returns:
            Local chord length [m].

        Raises:
            ValueError: If y_m is outside [0, b/2] (beyond 1e-9 m tolerance).
        """
        half_span = self.half_span_m
        if not (math.isfinite(y_m) and -1.0e-9 <= y_m <= half_span + 1.0e-9):
            raise ValueError(
                f"y_m must be in [0, {half_span:.6f}], got {y_m}"
            )
        eta = min(max(y_m / half_span, 0.0), 1.0)
        return self.root_chord_m * (1.0 - (1.0 - self.taper) * eta)


@dataclass(frozen=True)
class IsotropicMaterial:
    """Isotropic linear-elastic material constants and B-basis allowables (SI).

    Attributes:
        name: Material designation (e.g. "AL2024-T81").
        density_kgm3: Mass density rho [kg/m^3].
        youngs_modulus_pa: Young's modulus E [Pa].
        shear_modulus_pa: Shear modulus G [Pa].
        poissons_ratio: Poisson's ratio nu [-].
        tensile_yield_pa: Tensile yield allowable F_ty [Pa].
        tensile_ultimate_pa: Tensile ultimate allowable F_tu [Pa].
        compressive_yield_pa: Compressive yield allowable F_cy [Pa].
        shear_ultimate_pa: Shear ultimate allowable F_su [Pa].
    """

    name: str
    density_kgm3: float
    youngs_modulus_pa: float
    shear_modulus_pa: float
    poissons_ratio: float
    tensile_yield_pa: float
    tensile_ultimate_pa: float
    compressive_yield_pa: float
    shear_ultimate_pa: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("material name must be non-empty")
        _require_positive("density_kgm3", self.density_kgm3)
        _require_positive("youngs_modulus_pa", self.youngs_modulus_pa)
        _require_positive("shear_modulus_pa", self.shear_modulus_pa)
        if not (
            math.isfinite(self.poissons_ratio)
            and 0.0 < self.poissons_ratio < 0.5
        ):
            raise ValueError(
                f"poissons_ratio must be in (0, 0.5), got {self.poissons_ratio}"
            )
        _require_positive("tensile_yield_pa", self.tensile_yield_pa)
        _require_positive("tensile_ultimate_pa", self.tensile_ultimate_pa)
        _require_positive("compressive_yield_pa", self.compressive_yield_pa)
        _require_positive("shear_ultimate_pa", self.shear_ultimate_pa)


@dataclass(frozen=True)
class BoxProfile:
    """Normalized trapezoidal wingbox outer profile (+z downward).

    Coordinates are scaled from airfoil .dat units via
    ``dat_to_c = airfoil_tmax_c / airfoil_tmax_dat``, matching WP4.2.

    Attributes:
        front_spar_xc: Chord fraction x/c of the front spar [-].
        rear_spar_xc: Chord fraction x/c of the rear spar [-].
        front_top_z_dat: Upper-skin z at the front spar in .dat units.
        front_bot_z_dat: Lower-skin z at the front spar in .dat units.
        rear_top_z_dat: Upper-skin z at the rear spar in .dat units.
        rear_bot_z_dat: Lower-skin z at the rear spar in .dat units.
        airfoil_tmax_dat: Maximum airfoil thickness in .dat units.
        airfoil_tmax_c: Target airfoil thickness-to-chord ratio (t/c)_max [-].
    """

    front_spar_xc: float
    rear_spar_xc: float
    front_top_z_dat: float
    front_bot_z_dat: float
    rear_top_z_dat: float
    rear_bot_z_dat: float
    airfoil_tmax_dat: float
    airfoil_tmax_c: float

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.front_spar_xc)
            and math.isfinite(self.rear_spar_xc)
            and 0.0 < self.front_spar_xc < self.rear_spar_xc < 1.0
        ):
            raise ValueError(
                "spar chord fractions must satisfy 0 < front < rear < 1, "
                f"got front={self.front_spar_xc}, rear={self.rear_spar_xc}"
            )
        for name in (
            "front_top_z_dat",
            "front_bot_z_dat",
            "rear_top_z_dat",
            "rear_bot_z_dat",
        ):
            _require_finite(name, getattr(self, name))
        _require_positive("airfoil_tmax_dat", self.airfoil_tmax_dat)
        _require_positive("airfoil_tmax_c", self.airfoil_tmax_c)
        if not (self.z_front_bot_norm > self.z_front_top_norm):
            raise ValueError(
                "front spar height must be > 0 (+z downward), got "
                f"top={self.z_front_top_norm}, bot={self.z_front_bot_norm}"
            )
        if not (self.z_rear_bot_norm > self.z_rear_top_norm):
            raise ValueError(
                "rear spar height must be > 0 (+z downward), got "
                f"top={self.z_rear_top_norm}, bot={self.z_rear_bot_norm}"
            )

    @property
    def dat_to_c(self) -> float:
        """Conversion factor from .dat z-units to chord fraction [-]."""
        return self.airfoil_tmax_c / self.airfoil_tmax_dat

    @property
    def z_front_top_norm(self) -> float:
        """Normalized upper-skin z/c at the front spar [-]."""
        return self.front_top_z_dat * self.dat_to_c

    @property
    def z_front_bot_norm(self) -> float:
        """Normalized lower-skin z/c at the front spar [-]."""
        return self.front_bot_z_dat * self.dat_to_c

    @property
    def z_rear_top_norm(self) -> float:
        """Normalized upper-skin z/c at the rear spar [-]."""
        return self.rear_top_z_dat * self.dat_to_c

    @property
    def z_rear_bot_norm(self) -> float:
        """Normalized lower-skin z/c at the rear spar [-]."""
        return self.rear_bot_z_dat * self.dat_to_c

    def z_top_norm_at(self, xc: float) -> float:
        """Linearly interpolate normalized upper-skin z/c at chord fraction xc.

        Args:
            xc: Chord fraction in [front_spar_xc, rear_spar_xc].

        Returns:
            Upper-skin z/c coordinate (+z downward) [-].

        Raises:
            ValueError: If xc lies outside [front_spar_xc, rear_spar_xc].
        """
        xi = self._box_fraction(xc)
        return self.z_front_top_norm + xi * (
            self.z_rear_top_norm - self.z_front_top_norm
        )

    def z_bot_norm_at(self, xc: float) -> float:
        """Linearly interpolate normalized lower-skin z/c at chord fraction xc.

        Args:
            xc: Chord fraction in [front_spar_xc, rear_spar_xc].

        Returns:
            Lower-skin z/c coordinate (+z downward) [-].

        Raises:
            ValueError: If xc lies outside [front_spar_xc, rear_spar_xc].
        """
        xi = self._box_fraction(xc)
        return self.z_front_bot_norm + xi * (
            self.z_rear_bot_norm - self.z_front_bot_norm
        )

    def _box_fraction(self, xc: float) -> float:
        """Map chord fraction xc to [0, 1] between front and rear spars."""
        if not (
            math.isfinite(xc)
            and self.front_spar_xc - 1.0e-12 <= xc <= self.rear_spar_xc + 1.0e-12
        ):
            raise ValueError(
                f"xc ({xc}) must lie within "
                f"[{self.front_spar_xc}, {self.rear_spar_xc}]"
            )
        return (xc - self.front_spar_xc) / (
            self.rear_spar_xc - self.front_spar_xc
        )


@dataclass(frozen=True)
class StringerZone:
    """Piecewise-constant stringer count zone along the half-span.

    Attributes:
        eta_start: Starting half-span fraction 2y/b in [0, 1).
        count_per_skin: Number of stringers on each skin (top and bottom).
    """

    eta_start: float
    count_per_skin: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.eta_start) and 0.0 <= self.eta_start < 1.0):
            raise ValueError(
                f"eta_start must be in [0, 1), got {self.eta_start}"
            )
        if not (isinstance(self.count_per_skin, int) and self.count_per_skin >= 0):
            raise ValueError(
                f"count_per_skin must be an int >= 0, got {self.count_per_skin}"
            )


@dataclass(frozen=True)
class InternalSpar:
    """Internal vertical spar web dividing the wingbox into multiple cells.

    Attributes:
        xc: Chordwise position x/c strictly between front and rear spars [-].
        thickness_m: Web thickness [m].
    """

    xc: float
    thickness_m: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.xc) and 0.0 < self.xc < 1.0):
            raise ValueError(f"internal spar xc must be in (0, 1), got {self.xc}")
        _require_positive("thickness_m", self.thickness_m)


@dataclass(frozen=True)
class WingboxOption:
    """Structural layout of one candidate wingbox design (SI units).

    Attributes:
        name: Short identifier (e.g. "option_1").
        description: Human-readable design philosophy description.
        t_skin_top_m: Upper skin thickness [m].
        t_skin_bot_m: Lower skin thickness [m].
        t_front_spar_m: Front spar web thickness [m].
        t_rear_spar_m: Rear spar web thickness [m].
        stringer_zones: Ordered tuple of spanwise stringer count zones starting at 0.
        stringer_area_m2: Cross-sectional area of one stringer [m^2].
        internal_spars: Strictly increasing tuple of internal vertical spars.
        include_internal_spars_in_bending: Whether internal webs contribute to
            the bending centroid z_c and I_xx (False matches WP4 Assumption 2.8).
    """

    name: str
    description: str
    t_skin_top_m: float
    t_skin_bot_m: float
    t_front_spar_m: float
    t_rear_spar_m: float
    stringer_zones: tuple[StringerZone, ...]
    stringer_area_m2: float
    internal_spars: tuple[InternalSpar, ...]
    include_internal_spars_in_bending: bool

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("option name must be non-empty")
        _require_positive("t_skin_top_m", self.t_skin_top_m)
        _require_positive("t_skin_bot_m", self.t_skin_bot_m)
        _require_positive("t_front_spar_m", self.t_front_spar_m)
        _require_positive("t_rear_spar_m", self.t_rear_spar_m)
        _require_non_negative("stringer_area_m2", self.stringer_area_m2)
        if not self.stringer_zones:
            raise ValueError(f"{self.name}: stringer_zones must be non-empty")
        if self.stringer_zones[0].eta_start != 0.0:
            raise ValueError(
                f"{self.name}: first stringer zone must start at eta_start=0.0, "
                f"got {self.stringer_zones[0].eta_start}"
            )
        etas = [z.eta_start for z in self.stringer_zones]
        if any(b <= a for a, b in zip(etas, etas[1:], strict=False)):
            raise ValueError(
                f"{self.name}: stringer_zones eta_start must be strictly increasing, "
                f"got {etas}"
            )
        has_stringers = any(z.count_per_skin > 0 for z in self.stringer_zones)
        if has_stringers and not (self.stringer_area_m2 > 0.0):
            raise ValueError(
                f"{self.name}: stringer_area_m2 must be > 0 when stringers are "
                f"present, got {self.stringer_area_m2}"
            )
        spar_xcs = [s.xc for s in self.internal_spars]
        if any(b <= a for a, b in zip(spar_xcs, spar_xcs[1:], strict=False)):
            raise ValueError(
                f"{self.name}: internal_spars xc must be strictly increasing, "
                f"got {spar_xcs}"
            )


@dataclass(frozen=True)
class WP51Config:
    """Top-level validated WP5.1 configuration loaded from JSON.

    Attributes:
        schema_version: Config schema integer version.
        safety_factor: Ultimate-to-limit load factor (CS 25.303: 1.5).
        planform: Equivalent unswept wing planform.
        material: Wingbox isotropic material properties.
        profile: Normalized trapezoidal wingbox profile.
        options: Candidate wingbox structural layouts.
    """

    schema_version: int
    safety_factor: float
    planform: WingPlanform
    material: IsotropicMaterial
    profile: BoxProfile
    options: tuple[WingboxOption, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SUPPORTED_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {self.schema_version}; "
                f"expected {SUPPORTED_SCHEMA_VERSION}"
            )
        _require_positive("safety_factor", self.safety_factor)
        if not self.options:
            raise ValueError("options must be non-empty")
        names = [opt.name for opt in self.options]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate wingbox option names: {names}")
        for opt in self.options:
            for spar in opt.internal_spars:
                if not (
                    self.profile.front_spar_xc < spar.xc < self.profile.rear_spar_xc
                ):
                    raise ValueError(
                        f"{opt.name}: internal spar xc={spar.xc} must lie strictly "
                        f"between front ({self.profile.front_spar_xc}) and rear "
                        f"({self.profile.rear_spar_xc}) spars"
                    )

    def option_by_name(self, name: str) -> WingboxOption:
        """Return the candidate option matching ``name``.

        Args:
            name: Option identifier (e.g. "option_2").

        Returns:
            Matching WingboxOption instance.

        Raises:
            KeyError: If no option has that name.
        """
        for opt in self.options:
            if opt.name == name:
                return opt
        known = [opt.name for opt in self.options]
        raise KeyError(f"Unknown wingbox option {name!r}; known: {known}")


def _parse_option(raw: dict[str, object]) -> WingboxOption:
    """Parse and validate a single option JSON object into WingboxOption."""
    raw_zones = raw["stringer_zones"]
    if not isinstance(raw_zones, list):
        raise ValueError("stringer_zones must be a list")
    zones = tuple(
        StringerZone(
            eta_start=float(z["eta_start"]),
            count_per_skin=int(z["count_per_skin"]),
        )
        for z in raw_zones
    )
    raw_spars = raw["internal_spars"]
    if not isinstance(raw_spars, list):
        raise ValueError("internal_spars must be a list")
    spars = tuple(
        InternalSpar(
            xc=float(s["xc"]),
            thickness_m=float(s["thickness_m"]),
        )
        for s in raw_spars
    )
    return WingboxOption(
        name=str(raw["name"]),
        description=str(raw["description"]),
        t_skin_top_m=float(raw["t_skin_top_m"]),  # type: ignore[arg-type]
        t_skin_bot_m=float(raw["t_skin_bot_m"]),  # type: ignore[arg-type]
        t_front_spar_m=float(raw["t_front_spar_m"]),  # type: ignore[arg-type]
        t_rear_spar_m=float(raw["t_rear_spar_m"]),  # type: ignore[arg-type]
        stringer_zones=zones,
        stringer_area_m2=float(raw["stringer_area_m2"]),  # type: ignore[arg-type]
        internal_spars=spars,
        include_internal_spars_in_bending=bool(
            raw["include_internal_spars_in_bending"]
        ),
    )


def load_config(path: Path) -> WP51Config:
    """Load and validate a WP5.1 JSON configuration file.

    Args:
        path: Path to the versioned JSON configuration file.

    Returns:
        Validated immutable WP51Config instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If JSON parsing fails or any field fails validation.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"Could not read WP5.1 config at {path}") from exc

    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in WP5.1 config {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"WP5.1 config root must be a JSON object: {path}")

    try:
        planform_raw = raw["planform"]
        material_raw = raw["material"]
        profile_raw = raw["profile"]
        options_raw = raw["options"]
        if not isinstance(options_raw, list):
            raise ValueError("options must be a JSON list")

        planform = WingPlanform(
            area_m2=float(planform_raw["area_m2"]),
            aspect_ratio=float(planform_raw["aspect_ratio"]),
            taper=float(planform_raw["taper"]),
            root_chord_m=float(planform_raw["root_chord_m"]),
            fuselage_diameter_m=float(planform_raw["fuselage_diameter_m"]),
            engine_y_m=float(planform_raw["engine_y_m"]),
        )
        material = IsotropicMaterial(
            name=str(material_raw["name"]),
            density_kgm3=float(material_raw["density_kgm3"]),
            youngs_modulus_pa=float(material_raw["youngs_modulus_pa"]),
            shear_modulus_pa=float(material_raw["shear_modulus_pa"]),
            poissons_ratio=float(material_raw["poissons_ratio"]),
            tensile_yield_pa=float(material_raw["tensile_yield_pa"]),
            tensile_ultimate_pa=float(material_raw["tensile_ultimate_pa"]),
            compressive_yield_pa=float(material_raw["compressive_yield_pa"]),
            shear_ultimate_pa=float(material_raw["shear_ultimate_pa"]),
        )
        profile = BoxProfile(
            front_spar_xc=float(profile_raw["front_spar_xc"]),
            rear_spar_xc=float(profile_raw["rear_spar_xc"]),
            front_top_z_dat=float(profile_raw["front_top_z_dat"]),
            front_bot_z_dat=float(profile_raw["front_bot_z_dat"]),
            rear_top_z_dat=float(profile_raw["rear_top_z_dat"]),
            rear_bot_z_dat=float(profile_raw["rear_bot_z_dat"]),
            airfoil_tmax_dat=float(profile_raw["airfoil_tmax_dat"]),
            airfoil_tmax_c=float(profile_raw["airfoil_tmax_c"]),
        )
        options = tuple(_parse_option(item) for item in options_raw)
        return WP51Config(
            schema_version=int(raw["schema_version"]),
            safety_factor=float(raw["safety_factor"]),
            planform=planform,
            material=material,
            profile=profile,
            options=options,
        )
    except KeyError as exc:
        raise ValueError(
            f"Missing required key {exc} in WP5.1 config {path}"
        ) from exc
