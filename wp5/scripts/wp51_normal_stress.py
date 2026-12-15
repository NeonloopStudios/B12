# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Kajetan R. Gulaj
# Created: 2026-12-07
"""WP5.1 Part B runner: normal bending stresses for the two critical load cases.

Reads WP5.1 wingbox configuration from ``wp5/configs/wp51/wingbox_options.json``
and WP4.1 critical bending load files (``BC-1`` worst positive and ``BC-2``
worst negative) from ``wp4/out/wp41/bending/``. Writes CSV tables and plots to
``wp5/out/wp51/normal_stress/``.

Usage:
    venv\\Scripts\\python.exe wp5/scripts/wp51_normal_stress.py
"""

from __future__ import annotations

import csv
import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WP5_SRC = _REPO_ROOT / "wp5" / "src"
if str(_WP5_SRC) not in sys.path:
    sys.path.insert(0, str(_WP5_SRC))

from wp51.config import WP51Config, load_config  # noqa: E402
from wp51.normal_stress import (  # noqa: E402
    BendingMomentTable,
    SpanwiseNormalStress,
    compute_spanwise_normal_stress,
    load_wp4_bending_table,
)
from wp51.section import drop_off_stations_m  # noqa: E402

logger = logging.getLogger("wp51_normal_stress")

PA_TO_MPA: Final[float] = 1.0e-6
CONFIG_PATH: Final[Path] = (
    _REPO_ROOT / "wp5" / "configs" / "wp51" / "wingbox_options.json"
)
WP4_BENDING_DIR: Final[Path] = _REPO_ROOT / "wp4" / "out" / "wp41" / "bending"
OUT_DIR: Final[Path] = _REPO_ROOT / "wp5" / "out" / "wp51" / "normal_stress"

CRITICAL_CASES: Final[tuple[tuple[str, str], ...]] = (
    ("BC-1", "worst_positive.txt"),
    ("BC-2", "worst_negative.txt"),
)
OPTION_STYLES: Final[dict[str, tuple[str, str, float]]] = {
    "option_1": ("#1f77b4", "-", 2.0),
    "option_2": ("#d62728", "-", 2.0),
    "option_3": ("#2ca02c", "--", 1.8),
}


def _style_axes(ax: Axes) -> None:
    """Apply clean grid and open top/right spines."""
    ax.grid(True, color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _annotate_span_markers(
    ax: Axes,
    y_fus: float,
    y_eng: float,
    drop_offs: tuple[float, ...],
) -> None:
    """Draw vertical guide lines at fuselage side, engine, and drop-offs."""
    ax.axvspan(0.0, y_fus, color="#efefef", zorder=0)
    ax.axvline(y_fus, color="#777777", linestyle=":", linewidth=1.0)
    ax.axvline(y_eng, color="#555555", linestyle="--", linewidth=1.0)
    for y_drop in drop_offs:
        ax.axvline(y_drop, color="#8c564b", linestyle="-.", linewidth=0.9)


def _plot_spanwise_comparison(
    cfg: WP51Config,
    results_by_case: dict[str, dict[str, SpanwiseNormalStress]],
    out_dir: Path,
) -> None:
    """Plot peak compressive and tensile ultimate stresses along span."""
    y_fus = cfg.planform.fuselage_half_width_m
    y_eng = cfg.planform.engine_y_m
    drop_offs = drop_off_stations_m(cfg.planform, cfg.option_by_name("option_2"))
    f_cy_mpa = cfg.material.compressive_yield_pa * PA_TO_MPA
    f_ty_mpa = cfg.material.tensile_yield_pa * PA_TO_MPA

    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12.0, 7.6))
    for col, (case_name, _) in enumerate(CRITICAL_CASES):
        ax_comp = axes[0, col]
        ax_tens = axes[1, col]
        case_results = results_by_case[case_name]

        for opt in cfg.options:
            res = case_results[opt.name]
            color, style, lw = OPTION_STYLES.get(opt.name, ("#333333", "-", 1.8))
            label = opt.name.replace("_", " ").title()
            ax_comp.plot(
                res.y_m,
                res.max_compression_pa * PA_TO_MPA,
                linestyle=style,
                color=color,
                linewidth=lw,
                label=f"{label} (max skin/spar)",
            )
            if opt.stringer_area_m2 > 0.0 and opt.name == "option_2":
                ax_comp.plot(
                    res.y_m,
                    res.max_stringer_comp_pa * PA_TO_MPA,
                    linestyle=":",
                    color="#ff7f0e",
                    linewidth=1.8,
                    label="Option 2/3 (max stringer)",
                )
            ax_tens.plot(
                res.y_m,
                res.max_tension_pa * PA_TO_MPA,
                linestyle=style,
                color=color,
                linewidth=lw,
                label=label,
            )

        ax_comp.axhline(
            f_cy_mpa,
            color="#000000",
            linestyle="--",
            linewidth=1.1,
            label=f"$F_{{cy}}$ = {f_cy_mpa:.0f} MPa",
        )
        ax_tens.axhline(
            f_ty_mpa,
            color="#000000",
            linestyle="--",
            linewidth=1.1,
            label=f"$F_{{ty}}$ = {f_ty_mpa:.0f} MPa",
        )

        for ax in (ax_comp, ax_tens):
            _style_axes(ax)
            _annotate_span_markers(ax, y_fus, y_eng, drop_offs)
            ax.set_xlim(0.0, cfg.planform.half_span_m)
            ax.set_ylim(bottom=0.0)

        ax_comp.set_title(
            f"{case_name}: Peak Compressive Stress (SF = {cfg.safety_factor:g})",
            fontsize=10.5,
        )
        ax_tens.set_title(
            f"{case_name}: Peak Tensile Stress (SF = {cfg.safety_factor:g})",
            fontsize=10.5,
        )
        ax_tens.set_xlabel("Spanwise station $y$ [m]")
        if col == 0:
            ax_comp.set_ylabel("Ultimate compression $|\\sigma_y|$ [MPa]")
            ax_tens.set_ylabel("Ultimate tension $\\sigma_y$ [MPa]")
            ax_comp.legend(fontsize=7.8, loc="upper right", frameon=True)
            ax_tens.legend(fontsize=8.0, loc="upper right", frameon=True)

    fig.suptitle(
        "WP5.1 Ultimate Normal Bending Stress Along Half-Span "
        "($I_{xz} = 0$, Options 2 & 3 overlap under WP4 Assumption 2.8)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "normal_stress_spanwise.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "normal_stress_spanwise.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_chordwise_profiles(
    cfg: WP51Config,
    bc1_opt2: SpanwiseNormalStress,
    out_dir: Path,
) -> None:
    """Plot chordwise upper/lower skin and stringer stress at key stations."""
    y_fus = cfg.planform.fuselage_half_width_m
    drops = drop_off_stations_m(cfg.planform, cfg.option_by_name("option_2"))
    targets: list[tuple[str, float, str]] = [
        (f"Fuselage side (y = {y_fus:.2f} m, 10 st)", y_fus, "right"),
        (f"40% drop-off inboard (y = {drops[0]:.2f} m-, 10 st)", drops[0], "left"),
        (f"40% drop-off outboard (y = {drops[0]:.2f} m+, 6 st)", drops[0], "right"),
        (f"60% drop-off outboard (y = {drops[1]:.2f} m+, 2 st)", drops[1], "right"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.2))
    for ax, (title, y_target, side_target) in zip(
        axes.ravel(), targets, strict=True
    ):
        sec = min(
            (s for s in bc1_opt2.sections if s.side == side_target),
            key=lambda s: abs(s.y_m - y_target),
        )
        geom = sec.properties.geometry
        spar_xc = geom.spar_x_m / geom.chord_m
        st_xc = geom.top_stringer_x_m / geom.chord_m

        ax.plot(
            spar_xc,
            sec.spar_top_stress_pa * PA_TO_MPA,
            color="#d62728",
            linewidth=2.0,
            label="Upper skin (compression)",
        )
        ax.plot(
            spar_xc,
            sec.spar_bot_stress_pa * PA_TO_MPA,
            color="#1f77b4",
            linewidth=2.0,
            label="Lower skin (tension)",
        )
        if st_xc.size > 0:
            ax.scatter(
                st_xc,
                sec.top_stringer_stress_pa * PA_TO_MPA,
                color="#d62728",
                s=34,
                zorder=4,
                label="Upper stringers",
            )
            ax.scatter(
                st_xc,
                sec.bot_stringer_stress_pa * PA_TO_MPA,
                color="#1f77b4",
                s=34,
                zorder=4,
                label="Lower stringers",
            )
        ax.axhline(0.0, color="#666666", linewidth=0.9)
        _style_axes(ax)
        ax.set_title(title, fontsize=9.8)
        ax.set_xlabel("Chordwise position $x/c$ [-]")
        ax.set_ylabel("Normal stress $\\sigma_y$ [MPa]")

    axes[0, 0].legend(fontsize=8.0, loc="center right", frameon=True)
    fig.suptitle(
        "BC-1 Ultimate Normal Stress Across Wingbox Chord (Option 2 / Option 3)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "normal_stress_chordwise_opt2.pdf", bbox_inches="tight")
    fig.savefig(
        out_dir / "normal_stress_chordwise_opt2.png", dpi=180, bbox_inches="tight"
    )
    plt.close(fig)


def _write_summary(
    cfg: WP51Config,
    results_by_case: dict[str, dict[str, SpanwiseNormalStress]],
    out_dir: Path,
) -> None:
    """Write a summary CSV of peak stresses at root and outboard of fuselage."""
    y_fus = cfg.planform.fuselage_half_width_m
    path = out_dir / "summary.csv"
    fieldnames = (
        "case",
        "option",
        "peak_comp_root_mpa",
        "peak_tens_root_mpa",
        "peak_comp_outboard_fus_mpa",
        "peak_comp_outboard_y_m",
        "peak_tens_outboard_fus_mpa",
        "peak_tens_outboard_y_m",
        "peak_stringer_comp_outboard_mpa",
        "peak_stringer_comp_outboard_y_m",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fieldnames)
        for case_name, _ in CRITICAL_CASES:
            for opt in cfg.options:
                res = results_by_case[case_name][opt.name]
                outboard_mask = res.y_m >= y_fus - 1.0e-6
                out_indices = np.flatnonzero(outboard_mask)

                idx_comp = int(
                    out_indices[int(np.argmax(res.max_compression_pa[out_indices]))]
                )
                idx_tens = int(
                    out_indices[int(np.argmax(res.max_tension_pa[out_indices]))]
                )
                idx_st = int(
                    out_indices[
                        int(np.argmax(res.max_stringer_comp_pa[out_indices]))
                    ]
                )
                writer.writerow(
                    [
                        case_name,
                        opt.name,
                        f"{float(res.max_compression_pa[0]) * PA_TO_MPA:.2f}",
                        f"{float(res.max_tension_pa[0]) * PA_TO_MPA:.2f}",
                        f"{float(res.max_compression_pa[idx_comp]) * PA_TO_MPA:.2f}",
                        f"{float(res.y_m[idx_comp]):.3f}",
                        f"{float(res.max_tension_pa[idx_tens]) * PA_TO_MPA:.2f}",
                        f"{float(res.y_m[idx_tens]):.3f}",
                        f"{float(res.max_stringer_comp_pa[idx_st]) * PA_TO_MPA:.2f}",
                        f"{float(res.y_m[idx_st]):.3f}",
                    ]
                )
    logger.info("Wrote summary to %s", path)


def main() -> None:
    """Run Part B normal stress calculations for all options and critical cases."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    cfg = load_config(CONFIG_PATH)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    load_tables: dict[str, BendingMomentTable] = {
        case_name: load_wp4_bending_table(WP4_BENDING_DIR / filename, case_name)
        for case_name, filename in CRITICAL_CASES
    }

    results_by_case: dict[str, dict[str, SpanwiseNormalStress]] = {}
    for case_name, loads in load_tables.items():
        results_by_case[case_name] = {}
        for opt in cfg.options:
            res = compute_spanwise_normal_stress(
                cfg.planform,
                cfg.profile,
                opt,
                loads,
                safety_factor=cfg.safety_factor,
            )
            results_by_case[case_name][opt.name] = res
            csv_path = OUT_DIR / f"{case_name}_{opt.name}.csv"
            res.to_csv(csv_path)
            logger.info(
                "%s | %s: root max comp = %.1f MPa, root max tens = %.1f MPa",
                case_name,
                opt.name,
                float(res.max_compression_pa[0]) * PA_TO_MPA,
                float(res.max_tension_pa[0]) * PA_TO_MPA,
            )

    _write_summary(cfg, results_by_case, OUT_DIR)
    _plot_spanwise_comparison(cfg, results_by_case, OUT_DIR)
    _plot_chordwise_profiles(cfg, results_by_case["BC-1"]["option_2"], OUT_DIR)
    logger.info("Finished WP5.1 Part B normal stress outputs in %s", OUT_DIR)


if __name__ == "__main__":
    main()
