# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

import json
from pathlib import Path
import sys

CAPSULE_DIR = Path(__file__).resolve().parents[1]
if str(CAPSULE_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSULE_DIR))

from src.hydro_ibr_grid._data_store import get_results_dir
from src.hydro_ibr_grid.copyright_lock import pdf_copyright_metadata, verify_copyright_lock
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle
import numpy as np
import pandas as pd


CONFIG_DIR = CAPSULE_DIR / "config"
RESULTS_DIR = get_results_dir()
FIG_DIR = CAPSULE_DIR / "output" / "figures"
TAB_DIR = CAPSULE_DIR / "output" / "tables"

PAL = {
    "prop": "#23576E",   # Deep mineral petrol-teal (Proposed / primary anchor)
    "warn": "#B8523E",   # Muted sienna-terracotta (Depletion / saturation / hazard)
    "m1": "#767C82",     # Warm editorial graphite (M1 baseline)
    "m2": "#C68B2C",     # Warm mineral ochre-gold (M2 baseline)
    "m3": "#7A5978",     # Muted dusty plum-aubergine (M3 / mid-impulse)
    "limit": "#A64434",  # Deep terracotta security limit
    "wind": "#23576E",   # Petrol-teal
    "hyb": "#488B76",    # Botanical celadon-sage
    "pv": "#C68B2C",     # Mineral ochre
}


def _configure_ieee_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 7.4,
            "axes.titlesize": 7.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.75,
            "axes.prop_cycle": plt.cycler(color=["#23576E", "#488B76", "#C68B2C", "#B8523E", "#7A5978", "#6E757C"]),
            "grid.linewidth": 0.45,
            "grid.alpha": 0.35,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", dpi=300, metadata=pdf_copyright_metadata())
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300)
    plt.close(fig)


def _draw_fig1a_on_ax(ax: plt.Axes) -> None:
    """Subfigure 1(a): Formula-free IEEE single-line HV-MV sending-end network topology."""
    ax.set_xlim(0, 66.0)
    ax.set_ylim(1.2, 33.4)
    ax.set_aspect("equal")
    ax.axis("off")

    blk = "#232931"
    blu = "#23576E"
    red = "#B8523E"
    gry = "#6E757C"

    def _coil_h(x0: float, x1: float, y: float, n: int = 3, r_y: float = 0.56, col: str = blk, lw: float = 0.8) -> None:
        ax.plot([x0, x1], [y, y], color="#FFFFFF", lw=2.2, zorder=3)
        dx = (x1 - x0) / n
        th = np.linspace(0, np.pi, 24)
        for k in range(n):
            xc = x0 + (k + 0.5) * dx
            ax.plot(xc - 0.5 * dx * np.cos(th), y + r_y * np.sin(th), color=col, lw=lw, zorder=4)

    def _coil_v(x: float, y0: float, y1: float, n: int = 3, r_x: float = 0.46, col: str = blk, lw: float = 0.8) -> None:
        ylo, yhi = min(y0, y1), max(y0, y1)
        ax.plot([x, x], [ylo, yhi], color="#FFFFFF", lw=2.2, zorder=3)
        dy = (yhi - ylo) / n
        th = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 24)
        for k in range(n):
            yc = ylo + (k + 0.5) * dy
            ax.plot(x + r_x * np.cos(th), yc + 0.5 * dy * np.sin(th), color=col, lw=lw, zorder=4)

    def _xfmr_v(x: float, yc: float, r: float = 0.66, col: str = blk) -> None:
        ax.add_patch(Rectangle((x - r * 0.55, yc - r * 1.5), r * 1.1, r * 3.0, fc="#FFFFFF", ec="none", zorder=3))
        ax.add_patch(Circle((x, yc + r * 0.55), r, fc="none", ec=col, lw=0.82, zorder=4))
        ax.add_patch(Circle((x, yc - r * 0.55), r, fc="none", ec=col, lw=0.82, zorder=4))

    def _ground_down(x: float, y: float, w: float = 1.42, col: str = blk) -> None:
        for k, frac in enumerate((1.0, 0.64, 0.30)):
            yk = y - k * 0.34
            ax.plot([x - 0.5 * w * frac, x + 0.5 * w * frac], [yk, yk], color=col, lw=0.75)

    def _ground_up(x: float, y: float, w: float = 1.42, col: str = blk) -> None:
        for k, frac in enumerate((1.0, 0.64, 0.30)):
            yk = y + k * 0.34
            ax.plot([x - 0.5 * w * frac, x + 0.5 * w * frac], [yk, yk], color=col, lw=0.75)

    def _batt_v(x: float, y_top: float, col: str = blk) -> float:
        # Four-plate vertical IEEE multi-cell battery symbol returning bottom y coordinate
        ys_p = [y_top, y_top - 0.44, y_top - 0.92, y_top - 1.36]
        ax.add_patch(Rectangle((x - 1.0, ys_p[-1] - 0.08), 2.0, y_top - ys_p[-1] + 0.16, fc="#FFFFFF", ec="none", zorder=3))
        for idx_p, yp in enumerate(ys_p):
            if idx_p % 2 == 0:
                ax.plot([x - 0.92, x + 0.92], [yp, yp], color=col, lw=0.78, zorder=4)
            else:
                ax.plot([x - 0.48, x + 0.48], [yp, yp], color=col, lw=1.42, zorder=4)
        ax.text(x + 1.18, y_top + 0.06, "$+$", ha="left", va="center", fontsize=4.6, color=col)
        ax.text(x + 1.18, ys_p[-1] - 0.04, "$-$", ha="left", va="center", fontsize=4.6, color=col)
        return ys_p[-1]

    def _gen(x: float, y: float, r: float = 1.22, col: str = blk, ls: str = "-") -> None:
        ax.add_patch(Circle((x, y), r, fc="#FFFFFF", ec=col, lw=0.85, ls=ls, zorder=4))
        u = np.linspace(-0.62 * r, 0.62 * r, 36)
        ax.plot(x + u, y + 0.34 * r * np.sin(np.pi * u / (0.62 * r)), color=col, lw=0.8, zorder=5)

    def _vsc(x: float, y: float, w: float = 2.55, h: float = 2.05, col: str = blk, ac_top: bool = True) -> None:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#FFFFFF", ec=col, lw=0.82, zorder=4))
        ax.plot([x - w / 2, x + w / 2], [y - h / 2, y + h / 2], color=col, lw=0.68, zorder=5)
        u = np.linspace(-0.22 * w, 0.22 * w, 24)
        if ac_top:
            ax.plot(x - 0.22 * w + u * 0.72, y + 0.23 * h + 0.14 * h * np.sin(np.pi * u / (0.22 * w)), color=col, lw=0.68, zorder=5)
            ax.plot([x + 0.08 * w, x + 0.34 * w], [y - 0.18 * h, y - 0.18 * h], color=col, lw=0.72, zorder=5)
            ax.plot([x + 0.08 * w, x + 0.34 * w], [y - 0.30 * h, y - 0.30 * h], color=col, lw=0.72, zorder=5)
        else:
            ax.plot([x - 0.34 * w, x - 0.08 * w], [y + 0.28 * h, y + 0.28 * h], color=col, lw=0.72, zorder=5)
            ax.plot([x - 0.34 * w, x - 0.08 * w], [y + 0.16 * h, y + 0.16 * h], color=col, lw=0.72, zorder=5)
            ax.plot(x + 0.22 * w + u * 0.72, y - 0.23 * h + 0.14 * h * np.sin(np.pi * u / (0.22 * w)), color=col, lw=0.68, zorder=5)

    # --- 230-kV 3-Node Inductively Coupled HV Transmission Corridor ---
    y_hv = 19.6
    ax.plot([2.0, 17.0], [y_hv, y_hv], color=blk, lw=2.25)
    ax.plot([24.0, 40.4], [y_hv, y_hv], color=blk, lw=2.25)
    ax.plot([47.2, 64.0], [y_hv, y_hv], color=blk, lw=2.25)

    ax.plot([17.0, 24.0], [y_hv, y_hv], color=blk, lw=0.85)
    _coil_h(18.5, 22.5, y_hv, n=3, r_y=0.56, col=blk)
    ax.text(20.5, y_hv + 0.88, "AC Line", ha="center", va="bottom", fontsize=4.75, color=blk)

    ax.plot([40.4, 47.2], [y_hv, y_hv], color=blk, lw=0.85)
    _coil_h(41.8, 45.8, y_hv, n=3, r_y=0.56, col=blk)
    ax.text(43.8, y_hv + 0.88, "AC Line", ha="center", va="bottom", fontsize=4.75, color=blk)

    ax.text(32.2, y_hv + 1.12, "HV Transmission Grid", ha="center", va="bottom", fontsize=5.35, fontweight="bold", color=blk)
    ax.text(2.1, y_hv - 1.15, "Hydro HV Bus", ha="left", va="top", fontsize=5.15, fontweight="bold", color=blk)
    ax.text(40.3, y_hv - 1.15, "POI HV Bus", ha="right", va="top", fontsize=5.15, fontweight="bold", color=blk)
    ax.text(63.9, y_hv - 1.15, "HVDC Export Bus", ha="right", va="top", fontsize=5.15, fontweight="bold", color=blk)

    # --- Left Hydro HV Bus: Online Synchronous Hydro vs Rough-Zone Decommitted Hydro ---
    x_hon, x_hoff = 6.0, 14.6
    ax.plot([x_hon, x_hon], [y_hv, 29.4], color=blk, lw=0.82)
    _xfmr_v(x_hon, 22.4, r=0.65, col=blk)
    _coil_v(x_hon, 24.1, 26.0, n=3, r_x=0.45, col=blk)
    _gen(x_hon, 27.6, r=1.22, col=blk)
    _ground_up(x_hon, 29.4, w=1.42, col=blk)
    ax.text(x_hon - 1.1, 22.4, "Step-Up\nTransf.", ha="right", va="center", fontsize=4.7, color=blk, linespacing=1.08)
    ax.text(x_hon, 30.55, "Online Sync. Hydro", ha="center", va="bottom", fontsize=5.1, fontweight="bold", color=blk)

    ax.plot([x_hoff, x_hoff], [y_hv, 22.1], color=gry, lw=0.75, ls="--")
    ax.plot([x_hoff, x_hoff + 0.95], [22.1, 23.65], color=red, lw=1.05)
    ax.plot(x_hoff, 22.1, "o", color=red, ms=1.8, zorder=5)
    ax.plot(x_hoff, 23.85, "o", color=red, ms=1.8, zorder=5)
    ax.plot([x_hoff, x_hoff], [23.85, 26.38], color=gry, lw=0.75, ls="--")
    _gen(x_hoff, 27.6, r=1.22, col=gry, ls=(0, (2.2, 1.4)))
    ax.text(x_hoff + 1.65, 26.4, "Decommitted Hydro", ha="left", va="center", fontsize=5.05, color=red)

    # --- Center POI HV Bus -> Collector Transformer -> MV Collector Bus ---
    x_col = 31.0
    y_mv = 12.2
    ax.plot([x_col, x_col], [y_hv, y_mv], color=blu, lw=0.85)
    _xfmr_v(x_col, 17.1, r=0.64, col=blu)
    _coil_v(x_col, 13.35, 15.25, n=3, r_x=0.44, col=blu)
    ax.text(x_col + 1.05, 15.45, "Collector\nTransf.", ha="left", va="center", fontsize=4.95, color=blu, linespacing=1.08)

    ax.plot([3.2, 43.2], [y_mv, y_mv], color=blu, lw=1.85)
    ax.text(3.3, y_mv + 0.52, "MV Collector Bus", ha="left", va="bottom", fontsize=5.1, fontweight="bold", color=blu)

    # Parallel PLL-GFL Inverters & Virtual-Admittance GFM Converters on MV Bus
    x_gfl, x_gfm = 11.2, 31.8
    ax.plot([x_gfl, x_gfl], [y_mv, 8.68], color=blk, lw=0.8)
    _vsc(x_gfl, 7.65, w=2.55, h=2.05, col=blk, ac_top=True)
    ax.plot([x_gfl - 1.28, x_gfl - 2.65, x_gfl - 2.65], [7.65, 7.65, y_mv], color=gry, lw=0.62, ls=":")
    ax.text(x_gfl - 2.85, 10.0, "PLL", ha="right", va="center", fontsize=4.8, color=gry)
    ax.text(x_gfl, 5.25, "PLL-GFL Wind / PV", ha="center", va="center", fontsize=5.05, color=blk)

    ax.plot([x_gfm, x_gfm], [y_mv, 10.85], color=blu, lw=0.85)
    _coil_v(x_gfm, 8.95, 10.75, n=3, r_x=0.44, col=blu)
    _vsc(x_gfm, 7.65, w=2.55, h=2.0, col=blu, ac_top=True)
    ax.plot([x_gfm, x_gfm], [6.65, 5.55], color=blu, lw=0.75)
    _ground_down(x_gfm, 5.55, w=1.38, col=blu)
    ax.text(x_gfm + 1.65, 7.65, "GFM Converters", ha="left", va="center", fontsize=5.05, color=blu)

    # --- Right HV Bus 315: Sending-End HVDC Station + Shunt CC-CV BESS ---
    x_dc = 50.8
    ax.plot([x_dc, x_dc], [y_hv, 27.0], color=blk, lw=0.85)
    _xfmr_v(x_dc, 23.2, r=0.64, col=blk)
    _vsc(x_dc, 28.05, w=2.55, h=2.05, col=blk, ac_top=False)
    ax.text(x_dc - 1.65, 28.05, "Sending-End\nHVDC Station", ha="right", va="center", fontsize=4.95, color=blk, linespacing=1.10)

    ax.plot([x_dc + 1.28, 58.2], [28.45, 28.45], color=blk, lw=0.85)
    _coil_h(53.1, 56.3, 28.45, n=3, r_y=0.46, col=blk)
    ax.plot([x_dc + 1.28, 64.0], [27.65, 27.65], color=blk, lw=0.85)
    ax.plot([58.2, 59.85], [28.45, 29.6], color=red, lw=1.08)
    ax.plot(58.2, 28.45, "o", color=red, ms=1.7, zorder=5)
    ax.plot(60.05, 28.45, "o", color=red, ms=1.7, zorder=5)
    ax.add_patch(FancyArrowPatch((60.1, 28.45), (64.4, 28.45), arrowstyle="-|>,head_length=2.2,head_width=1.4", color=red, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(58.5, 30.15, "HVDC Export Block", ha="center", va="bottom", fontsize=5.15, fontweight="bold", color=red)

    # Dashed delayed runback control path into HVDC converter station
    ax.plot([61.8, 52.35, 52.35], [25.25, 25.25, 26.85], color=gry, lw=0.68, ls="--", solid_joinstyle="miter")
    ax.add_patch(FancyArrowPatch((52.35, 26.1), (52.35, 27.02), arrowstyle="-|>,head_length=1.7,head_width=1.1", color=gry, lw=0.68, shrinkA=0, shrinkB=0))
    ax.text(58.2, 24.8, "Delayed Runback", ha="center", va="top", fontsize=4.85, color=gry)

    # Shunt CC-CV BESS Station at Bus 315 with IEEE Multi-Cell Battery Stack
    x_bs = 55.8
    ax.plot([x_bs, x_bs], [y_hv, 12.82], color=blk, lw=0.82)
    _xfmr_v(x_bs, 16.0, r=0.64, col=blk)
    _vsc(x_bs, 11.8, w=2.55, h=2.05, col=blk, ac_top=True)
    ax.plot([x_bs, x_bs], [10.77, 9.25], color=blk, lw=0.8)
    y_b_end = _batt_v(x_bs, 9.25, col=blk)
    ax.plot([x_bs, x_bs], [y_b_end, 6.65], color=blk, lw=0.78)
    _ground_down(x_bs, 6.65, w=1.35, col=blk)
    ax.text(x_bs, 4.35, "CC\u2013CV BESS", ha="center", va="center", fontsize=5.05, color=blk)


def _draw_fig1b_on_ax(ax: plt.Axes) -> None:
    """Fig. 3: IEEE electrical apparatus & graphical control schematic with minimal formulas."""
    ax.set_xlim(0.0, 74.0)
    ax.set_ylim(0.0, 46.8)
    ax.set_aspect("equal")
    ax.axis("off")

    blk = "#232931"
    blu = "#23576E"
    red = "#B8523E"
    gry = "#6E757C"

    def _arr(x0: float, y0: float, x1: float, y1: float, col: str = blk, lw: float = 0.75, ls: str = "-") -> None:
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>,head_length=1.85,head_width=1.20",
                color=col,
                lw=lw,
                linestyle=ls,
                mutation_scale=1.0,
                shrinkA=0,
                shrinkB=0,
                zorder=5,
            )
        )

    def _coil_h(x0: float, x1: float, y: float, n: int = 3, r_y: float = 0.50, col: str = blk, lw: float = 0.78) -> None:
        ax.plot([x0, x1], [y, y], color="#FFFFFF", lw=2.1, zorder=3)
        dx = (x1 - x0) / n
        th = np.linspace(0.0, np.pi, 22)
        for k in range(n):
            xc = x0 + (k + 0.5) * dx
            ax.plot(xc - 0.5 * dx * np.cos(th), y + r_y * np.sin(th), color=col, lw=lw, zorder=4)

    def _xfmr_h(xc: float, y: float, r: float = 0.66, col: str = blk) -> None:
        ax.add_patch(Rectangle((xc - r * 1.45, y - r * 0.55), r * 2.9, r * 1.1, fc="#FFFFFF", ec="none", zorder=3))
        ax.add_patch(Circle((xc - r * 0.52, y), r, fc="none", ec=col, lw=0.78, zorder=4))
        ax.add_patch(Circle((xc + r * 0.52, y), r, fc="none", ec=col, lw=0.78, zorder=4))

    def _ground(x: float, y: float, w: float = 1.25, col: str = blk) -> None:
        for k, frac in enumerate((1.0, 0.64, 0.30)):
            yk = y - k * 0.32
            ax.plot([x - 0.5 * w * frac, x + 0.5 * w * frac], [yk, yk], color=col, lw=0.72)

    def _res_v(x: float, y_top: float, y_bot: float, n: int = 4, w: float = 0.42, col: str = blk) -> None:
        ys_r = np.linspace(y_top, y_bot, 2 * n + 1)
        xs_r = np.full_like(ys_r, x)
        for k in range(1, 2 * n, 2):
            xs_r[k] = x + (w if (k // 2) % 2 == 0 else -w)
        ax.plot(xs_r, ys_r, color=col, lw=0.74, zorder=4)

    def _cap_h(xc: float, y: float, gap: float = 0.42, h: float = 1.30, col: str = blk) -> None:
        ax.plot([xc - gap / 2, xc + gap / 2], [y, y], color="#FFFFFF", lw=2.2, zorder=3)
        ax.plot([xc - gap / 2, xc - gap / 2], [y - h / 2, y + h / 2], color=col, lw=0.82, zorder=4)
        ax.plot([xc + gap / 2, xc + gap / 2], [y - h / 2, y + h / 2], color=col, lw=0.82, zorder=4)

    def _cap_v(x: float, y_top: float, y_bot: float, gap: float = 0.36, w: float = 0.92, col: str = blk) -> None:
        ym = 0.5 * (y_top + y_bot)
        ax.plot([x, x], [y_top, ym + gap / 2], color=col, lw=0.72)
        ax.plot([x, x], [ym - gap / 2, y_bot], color=col, lw=0.72)
        ax.plot([x - w / 2, x + w / 2], [ym + gap / 2, ym + gap / 2], color=col, lw=0.80)
        ax.plot([x - w / 2, x + w / 2], [ym - gap / 2, ym - gap / 2], color=col, lw=0.80)

    def _gen(x: float, y: float, r: float = 1.24, col: str = blk, double_ring: bool = False) -> None:
        ax.add_patch(Circle((x, y), r, fc="#FFFFFF", ec=col, lw=0.82, zorder=4))
        if double_ring:
            ax.add_patch(Circle((x, y), r * 0.78, fc="none", ec=col, lw=0.55, zorder=4))
        u = np.linspace(-0.56 * r, 0.56 * r, 32)
        ax.plot(x + u, y + 0.32 * r * np.sin(np.pi * u / (0.56 * r)), color=col, lw=0.78, zorder=5)

    def _vsc(x: float, y: float, w: float = 2.6, h: float = 2.1, col: str = blk, dc_left: bool = True) -> None:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="#FFFFFF", ec=col, lw=0.80, zorder=4))
        ax.plot([x - w / 2, x + w / 2], [y - h / 2, y + h / 2], color=col, lw=0.65, zorder=5)
        u = np.linspace(-0.20 * w, 0.20 * w, 22)
        if dc_left:
            ax.plot([x - 0.36 * w, x - 0.10 * w], [y + 0.28 * h, y + 0.28 * h], color=col, lw=0.72, zorder=5)
            ax.plot([x - 0.36 * w, x - 0.10 * w], [y + 0.15 * h, y + 0.15 * h], color=col, lw=0.72, zorder=5)
            ax.plot(x + 0.22 * w + u * 0.72, y - 0.22 * h + 0.14 * h * np.sin(np.pi * u / (0.20 * w)), color=col, lw=0.68, zorder=5)
        else:
            ax.plot(x - 0.22 * w + u * 0.72, y + 0.22 * h + 0.14 * h * np.sin(np.pi * u / (0.20 * w)), color=col, lw=0.68, zorder=5)
            ax.plot([x + 0.10 * w, x + 0.36 * w], [y - 0.15 * h, y - 0.15 * h], color=col, lw=0.72, zorder=5)
            ax.plot([x + 0.10 * w, x + 0.36 * w], [y - 0.28 * h, y - 0.28 * h], color=col, lw=0.72, zorder=5)

    def _batt_stack(xc: float, y: float, col: str = blk) -> None:
        # Standard IEEE multi-cell battery symbol (-|||- alternating long thin & short thick plates)
        xs_b = [xc - 0.85, xc - 0.35, xc + 0.25, xc + 0.75]
        for idx_p, xp in enumerate(xs_b):
            if idx_p % 2 == 0:
                ax.plot([xp, xp], [y - 1.12, y + 1.12], color=col, lw=0.78, zorder=4)
            else:
                ax.plot([xp, xp], [y - 0.60, y + 0.60], color=col, lw=1.45, zorder=4)
        ax.text(xc - 1.32, y + 0.82, "$-$", ha="center", va="center", fontsize=4.6, color=col, zorder=7)
        ax.text(xc + 1.22, y + 0.96, "$+$", ha="center", va="center", fontsize=4.6, color=col, zorder=7)

    def _pv_symbol(xc: float, y: float, col: str = blk) -> None:
        # IEEE PV solar generator symbol (framed photodiode cell + crisp incident solar rays)
        w, h = 2.4, 1.95
        ax.add_patch(Rectangle((xc - w / 2, y - h / 2), w, h, fc="#FFFFFF", ec=col, lw=0.78, zorder=4))
        tri = Polygon([[xc - 0.55, y - 0.44], [xc - 0.55, y + 0.44], [xc + 0.35, y]], closed=True, fc="none", ec=col, lw=0.68, zorder=5)
        ax.add_patch(tri)
        ax.plot([xc + 0.38, xc + 0.38], [y - 0.46, y + 0.46], color=col, lw=0.75, zorder=5)
        ax.plot([xc - w / 2, xc - 0.55], [y, y], color=col, lw=0.65, zorder=5)
        ax.plot([xc + 0.38, xc + w / 2], [y, y], color=col, lw=0.65, zorder=5)
        for dx_ray in (-0.50, 0.22):
            x_s, y_s = xc + dx_ray - 0.72, y + 2.18
            x_e, y_e = xc + dx_ray + 0.05, y + 1.18
            ax.plot([x_s, x_e], [y_s, y_e], color=col, lw=0.62, zorder=6)
            ax.add_patch(Polygon([[x_e, y_e], [x_e - 0.36, y_e + 0.14], [x_e - 0.10, y_e + 0.38]], closed=True, fc=col, ec=col, lw=0.4, zorder=6))
        ax.text(xc + 1.45, y + 1.42, "PV", ha="left", va="bottom", fontsize=4.6, color=col, zorder=7)

    def _gain_tri(x0: float, y: float, w: float = 3.1, h: float = 2.25, lbl: str = "", col: str = blk) -> None:
        tri = Polygon([[x0, y - h / 2], [x0, y + h / 2], [x0 + w, y]], closed=True, fc="#FFFFFF", ec=col, lw=0.78, zorder=4)
        ax.add_patch(tri)
        if lbl:
            ax.text(x0 + 0.38 * w, y + h / 2 + 0.24, lbl, ha="center", va="bottom", fontsize=4.65, color=col, zorder=7)

    def _limiter_box(xc: float, yc: float, w: float = 3.0, h: float = 2.35, col: str = blk, asym: bool = False) -> None:
        ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, fc="#FFFFFF", ec=col, lw=0.75, zorder=4))
        ax.plot([xc - 0.38 * w, xc + 0.38 * w], [yc, yc], color="#94A3B8", lw=0.45, zorder=5)
        ax.plot([xc, xc], [yc - 0.38 * h, yc + 0.38 * h], color="#94A3B8", lw=0.45, zorder=5)
        y_lo = yc - (0.22 * h if asym else 0.32 * h)
        y_hi = yc + 0.32 * h
        ax.plot(
            [xc - 0.36 * w, xc - 0.16 * w, xc + 0.16 * w, xc + 0.36 * w],
            [y_lo, y_lo, y_hi, y_hi],
            color=col,
            lw=0.88,
            zorder=6,
        )

    def _circle_op(xc: float, yc: float, r: float = 0.82, col: str = blk, mode: str = "sum") -> None:
        ax.add_patch(Circle((xc, yc), r, fc="#FFFFFF", ec=col, lw=0.78, zorder=6))
        if mode == "sum":
            ax.plot([xc - r, xc + r], [yc, yc], color=col, lw=0.52, zorder=7)
            ax.plot([xc, xc], [yc - r, yc + r], color=col, lw=0.52, zorder=7)
        else:
            d = r * 0.68
            ax.plot([xc - d, xc + d], [yc - d, yc + d], color=col, lw=0.68, zorder=7)
            ax.plot([xc - d, xc + d], [yc + d, yc - d], color=col, lw=0.68, zorder=7)

    # --- Top Domain Headers & Subtle Control/Electrical Partition ---
    ax.plot([33.4, 33.4], [3.6, 44.5], color="#94A3B8", lw=0.65, ls=":")
    ax.text(16.8, 45.4, "Control & Gate Logic", ha="center", va="center", fontsize=5.2, fontweight="bold", color=blk, zorder=7)
    ax.text(46.6, 45.4, "Electrical Apparatus", ha="center", va="center", fontsize=5.2, fontweight="bold", color=blk, zorder=7)

    # --- Heavy Vertical AC COI Busbar (x = 63.0) ---
    x_ac = 63.0
    ax.plot([x_ac, x_ac], [4.4, 43.0], color=blk, lw=2.35, zorder=5)
    ax.text(x_ac, 43.6, "AC Bus", ha="center", va="bottom", fontsize=5.25, fontweight="bold", color=blk, zorder=7)

    fb_x, fb_y = 1.8, 1.15
    ys = [40.6, 31.8, 22.8, 14.0, 6.4]

    # =========================================================================
    # ROW 1 (y = 40.6): Hydro Governor, Mechanical Dashpot, NMP Penstock & Sync Gen
    # =========================================================================
    y1 = ys[0]
    _gain_tri(3.8, y1, w=3.0, h=2.2, lbl="$R_g^{-1}$")
    _arr(6.8, y1, 9.18, y1)
    _circle_op(10.0, y1, r=0.82, mode="sum")
    ax.text(8.75, y1 + 0.65, "$-$", ha="center", va="center", fontsize=4.8, color=blk, zorder=7)
    ax.text(10.65, y1 - 1.15, "$-$", ha="center", va="center", fontsize=4.8, color=blk, zorder=7)
    _arr(10.82, y1, 12.6, y1)
    _limiter_box(14.1, y1, w=3.0, h=2.3)
    ax.text(14.1, y1 + 1.38, "$\\pm\\dot{g}_{\\max}$", ha="center", va="bottom", fontsize=4.65, color=blk, zorder=7)
    ax.plot([15.6, 17.6], [y1, y1], color=blk, lw=0.75)
    ax.plot(17.6, y1, "o", color=blk, ms=1.8, zorder=6)
    ax.text(17.6, y1 + 0.65, "$\\Delta g$", ha="center", va="bottom", fontsize=4.8, color=blk, zorder=7)

    # Minor mechanical piston-cylinder dashpot damper feedback loop (y = 37.0)
    y1_fb = 37.0
    ax.plot([17.6, 17.6, 15.2], [y1, y1_fb, y1_fb], color=blk, lw=0.68)
    ax.plot([13.2, 15.0], [y1_fb + 0.56, y1_fb + 0.56], color=blk, lw=0.75)
    ax.plot([13.2, 15.0], [y1_fb - 0.56, y1_fb - 0.56], color=blk, lw=0.75)
    ax.plot([13.2, 13.2], [y1_fb - 0.56, y1_fb + 0.56], color=blk, lw=0.75)
    ax.plot([14.2, 14.2], [y1_fb - 0.38, y1_fb + 0.38], color=blk, lw=0.95)
    ax.plot([14.2, 15.2], [y1_fb, y1_fb], color=blk, lw=0.72)
    ax.plot([13.2, 10.0], [y1_fb, y1_fb], color=blk, lw=0.68)
    _arr(10.0, y1_fb, 10.0, y1 - 0.82, lw=0.68)
    ax.text(14.1, y1_fb - 0.82, "Dashpot $r_t,T_r$", ha="center", va="top", fontsize=4.45, color=blk, zorder=7)

    # Graphical Non-Minimum-Phase Penstock Block (reverse water-hammer dip curve)
    _arr(17.6, y1, 19.8, y1)
    ax.add_patch(Rectangle((19.8, y1 - 1.52), 8.2, 3.04, fc="#FFFFFF", ec=red, lw=0.85, zorder=4))
    ax.plot([20.4, 27.4], [y1 - 0.15, y1 - 0.15], color="#94A3B8", lw=0.45, ls=":", zorder=5)
    tx_nmp = np.linspace(0.0, 1.0, 36)
    ty_nmp = (y1 - 0.15) - 0.92 * np.exp(-3.5 * tx_nmp) * np.sin(4.2 * tx_nmp) + 1.12 * (1.0 - np.exp(-2.8 * np.maximum(tx_nmp - 0.22, 0.0)))
    ax.plot(20.5 + 6.8 * tx_nmp, ty_nmp, color=red, lw=0.95, zorder=6)
    ax.text(23.9, y1 + 1.72, "Penstock $T_{w,\\mathrm{eff}}$", ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=red, zorder=7)

    # Mechanical double-line shaft === -> Hydraulic Turbine Trapezoid -> Sync Gen (~) -> Xfmr -> Coil -> AC Bus
    ax.plot([28.0, 35.0], [y1 + 0.18, y1 + 0.18], color=blk, lw=0.72)
    ax.plot([28.0, 35.0], [y1 - 0.18, y1 - 0.18], color=blk, lw=0.72)
    turb = Polygon([[35.0, y1 - 0.72], [35.0, y1 + 0.72], [37.8, y1 + 1.22], [37.8, y1 - 1.22]], closed=True, fc="#FFFFFF", ec=blk, lw=0.80, zorder=4)
    ax.add_patch(turb)
    ax.text(36.4, y1, "T", ha="center", va="center", fontsize=4.9, fontweight="bold", color=blk, zorder=7)
    ax.plot([37.8, 40.3], [y1 + 0.18, y1 + 0.18], color=blk, lw=0.72)
    ax.plot([37.8, 40.3], [y1 - 0.18, y1 - 0.18], color=blk, lw=0.72)
    _gen(41.6, y1, r=1.26, col=blk)
    ax.text(41.6, y1 + 1.55, "Hydro $n_h$", ha="center", va="bottom", fontsize=4.75, color=blk, zorder=7)
    ax.plot([42.86, 48.2], [y1, y1], color=blk, lw=0.78)
    _xfmr_h(48.2, y1, r=0.66, col=blk)
    ax.plot([49.4, 63.0], [y1, y1], color=blk, lw=0.78)
    _coil_h(51.8, 56.2, y1, n=3, r_y=0.48, col=blk)
    _arr(58.2, y1 + 0.75, 62.0, y1 + 0.75, col=red, lw=0.75)
    ax.text(60.1, y1 + 1.15, "$\\Delta P_{\\mathrm{hydro}}$", ha="center", va="bottom", fontsize=4.85, color=red, zorder=7)

    # =========================================================================
    # ROW 2 (y = 31.8): Deloaded PV / PMSG Sustained Droop [MW] with SPDT Switch
    # =========================================================================
    y2 = ys[1]
    _gain_tri(3.8, y2, w=3.0, h=2.2, lbl="$-k_{\\mathrm{sust}}$")
    _arr(6.8, y2, 10.0, y2)
    _limiter_box(11.5, y2, w=3.0, h=2.3, asym=True)
    ax.text(11.5, y2 + 1.38, "$\\Delta P_{\\mathrm{sust}}$", ha="center", va="bottom", fontsize=4.65, color=blk, zorder=7)

    # Electrical SPDT two-throw selector switch (fast electronic tau_up vs mechanical pitch tau_pitch)
    ax.plot([13.0, 15.2], [y2, y2], color=blk, lw=0.75)
    ax.plot([15.2, 15.2], [y2 - 0.85, y2 + 0.85], color=blk, lw=0.72)
    ax.plot([15.2, 18.4], [y2 + 0.85, y2 + 0.85], color=blk, lw=0.72)
    ax.plot([15.2, 18.4], [y2 - 0.85, y2 - 0.85], color=blk, lw=0.72)
    ax.plot(18.4, y2 + 0.85, "o", color=blk, mfc="#FFFFFF", mew=0.75, ms=2.2, zorder=6)
    ax.plot(18.4, y2 - 0.85, "o", color=blk, mfc="#FFFFFF", mew=0.75, ms=2.2, zorder=6)
    ax.plot(21.7, y2, "o", color=blk, mfc="#FFFFFF", mew=0.75, ms=2.2, zorder=6)
    ax.plot([21.7, 18.6], [y2, y2 + 0.78], color=blk, lw=0.95, zorder=5)  # SPDT switch blade
    ax.text(16.9, y2 + 1.15, "$\\tau_{\\mathrm{up}}$", ha="center", va="bottom", fontsize=4.65, color=blk, zorder=7)
    ax.text(16.9, y2 - 1.15, "$\\tau_{\\mathrm{pitch}}$", ha="center", va="top", fontsize=4.65, color=blk, zorder=7)

    # PWM Gate Pulse Box -> dashed firing signal into VSC bridge
    _arr(21.9, y2, 24.3, y2)
    ax.add_patch(Rectangle((24.3, y2 - 1.10), 4.2, 2.2, fc="#FFFFFF", ec=blk, lw=0.75, zorder=4))
    ax.plot(
        [24.8, 25.4, 25.4, 26.2, 26.2, 26.9, 26.9, 27.8, 27.8, 28.1],
        [y2 - 0.55, y2 - 0.55, y2 + 0.55, y2 + 0.55, y2 - 0.55, y2 - 0.55, y2 + 0.55, y2 + 0.55, y2 - 0.55, y2 - 0.55],
        color=blk,
        lw=0.72,
        zorder=6,
    )
    ax.text(26.4, y2 + 1.28, "PWM", ha="center", va="bottom", fontsize=4.6, color=blk, zorder=7)
    ax.plot([28.5, 30.6, 30.6, 46.8], [y2, y2, y2 - 2.35, y2 - 2.35], color=gry, lw=0.68, ls="--")
    _arr(46.8, y2 - 2.35, 46.8, y2 - 1.05, col=gry, lw=0.68, ls="--")

    # PV Solar Array + DC-link Capacitor -> DC/AC VSC Bridge -> Filter Coil -> Xfmr -> AC Bus
    _pv_symbol(37.6, y2, col=blk)
    ax.plot([38.8, 45.5], [y2 + 0.55, y2 + 0.55], color=blk, lw=0.72)
    ax.plot([38.8, 45.5], [y2 - 0.55, y2 - 0.55], color=blk, lw=0.72)
    _cap_v(42.2, y2 + 0.55, y2 - 0.55, gap=0.28, w=0.82, col=blk)
    _vsc(46.8, y2, w=2.6, h=2.1, col=blk, dc_left=True)
    ax.plot([48.1, 63.0], [y2, y2], color=blk, lw=0.78)
    _coil_h(49.8, 54.0, y2, n=3, r_y=0.48, col=blk)
    _xfmr_h(56.8, y2, r=0.64, col=blk)
    _arr(59.0, y2 + 0.75, 62.2, y2 + 0.75, col=blk, lw=0.72)
    ax.text(60.6, y2 + 1.12, "$p_{\\mathrm{sust}}$", ha="center", va="bottom", fontsize=4.85, color=blk, zorder=7)

    # =========================================================================
    # ROW 3 (y = 22.8): RC Washout Fast Impulse, PMSG Rotor & DC Chopper [MW*s]
    # =========================================================================
    y3 = ys[2]
    # Electrical RC High-Pass Washout Filter Symbol (series C + shunt R to ground)
    ax.add_patch(Rectangle((3.8, y3 - 2.50), 5.6, 3.80, fc="none", ec=blu, lw=0.65, ls="--", zorder=3))
    ax.plot([3.8, 9.4], [y3, y3], color=blk, lw=0.75)
    _cap_h(5.6, y3, gap=0.40, h=1.20, col=blu)
    ax.plot(7.8, y3, "o", color=blu, ms=1.6, zorder=5)
    _res_v(7.8, y3, y3 - 1.60, n=3, w=0.34, col=blu)
    _ground(7.8, y3 - 1.70, w=0.95, col=blu)
    ax.text(6.6, y3 + 1.48, "Washout $\\tau_w$", ha="center", va="bottom", fontsize=4.65, color=blu, zorder=7)

    _arr(9.4, y3, 12.1, y3)
    _gain_tri(12.1, y3, w=3.0, h=2.2, lbl="$-k_w$", col=blu)
    _arr(15.1, y3, 17.58, y3, col=blu)
    _circle_op(18.4, y3, r=0.82, col=blu, mode="mult")
    ax.plot([19.22, 21.4], [y3, y3], color=blu, lw=0.75)
    ax.plot(21.4, y3, "o", color=blu, ms=1.8, zorder=6)

    # Minor impulse energy integrator / depletion gate loop (y = 19.3)
    y3_fb = 19.3
    ax.plot([21.4, 21.4, 19.9], [y3, y3_fb, y3_fb], color=blu, lw=0.68)
    ax.add_patch(Rectangle((16.9, y3_fb - 0.95), 3.0, 1.9, fc="#FFFFFF", ec=blu, lw=0.72, zorder=4))
    ax.text(18.4, y3_fb, "$\\int\\!\\mathrm{d}t$", ha="center", va="center", fontsize=4.75, color=blu, zorder=7)
    _arr(18.4, y3_fb + 0.95, 18.4, y3 - 0.82, col=blu, lw=0.68)
    ax.text(16.45, y3_fb, "$\\mathcal{I}_{\\mathrm{fast}}$", ha="right", va="center", fontsize=4.65, color=blu, zorder=7)

    # Dashed blue gate firing signal to DC-Link Chopper & Grid-Side VSC
    ax.plot([21.4, 29.0, 29.0, 52.0], [y3, y3, y3 - 2.65, y3 - 2.65], color=blu, lw=0.68, ls="--")
    _arr(48.0, y3 - 2.65, 48.0, y3 - 1.15, col=blu, lw=0.65, ls="--")
    _arr(52.0, y3 - 2.65, 52.0, y3 - 1.15, col=blu, lw=0.68, ls="--")

    # PMSG (~) -> AC/DC Rectifier -> Back-to-Back DC Link (Shunt C + Switched Chopper R) -> DC/AC VSC -> Coil -> AC Bus
    _gen(36.4, y3, r=1.18, col=blk)
    ax.text(36.4, y3 + 1.48, "PMSG $\\omega_r$", ha="center", va="bottom", fontsize=4.65, color=blk, zorder=7)
    ax.plot([37.58, 39.8], [y3, y3], color=blk, lw=0.75)
    _vsc(41.0, y3, w=2.4, h=2.2, col=blk, dc_left=False)
    y3_hi, y3_lo = y3 + 0.82, y3 - 0.82
    ax.plot([42.2, 50.8], [y3_hi, y3_hi], color=blk, lw=0.74)
    ax.plot([42.2, 50.8], [y3_lo, y3_lo], color=blk, lw=0.74)
    _cap_v(44.6, y3_hi, y3_lo, gap=0.34, w=0.84, col=blk)
    # Braking chopper cleanly across positive & negative DC-link rails (switch + zigzag resistor)
    ax.plot([48.0, 48.0], [y3_hi, y3 + 0.48], color=blu, lw=0.72)
    ax.plot([48.0, 48.45], [y3 + 0.48, y3 + 0.08], color=blu, lw=0.82)  # chopper switch blade
    _res_v(48.0, y3 + 0.04, y3_lo, n=3, w=0.28, col=blu)
    _vsc(52.0, y3, w=2.4, h=2.2, col=blu, dc_left=True)
    ax.plot([53.2, 63.0], [y3, y3], color=blu, lw=0.78)
    _coil_h(54.8, 58.8, y3, n=3, r_y=0.46, col=blu)
    _arr(59.2, y3 + 0.75, 62.2, y3 + 0.75, col=blu, lw=0.75)
    ax.text(60.7, y3 + 1.12, "$p_{\\mathrm{imp}}$", ha="center", va="bottom", fontsize=4.85, color=blu, zorder=7)

    # =========================================================================
    # ROW 4 (y = 14.0): Scheduled-Offset CC-CV Battery Energy Storage [MWh]
    # =========================================================================
    y4 = ys[3]
    _gain_tri(3.8, y4, w=3.0, h=2.2, lbl="$-k_b$")
    _arr(6.8, y4, 9.38, y4)
    _circle_op(10.2, y4, r=0.82, mode="sum")
    _arr(10.2, y4 + 2.10, 10.2, y4 + 0.82, lw=0.68)
    ax.text(10.2, y4 + 2.20, "$p_{\\mathrm{ff}}-b_{\\mathrm{pu}}$", ha="center", va="bottom", fontsize=4.55, color=blk, zorder=7)
    _arr(11.02, y4, 12.8, y4)
    _limiter_box(14.3, y4, w=3.0, h=2.3)
    _arr(15.8, y4, 18.38, y4)
    _circle_op(19.2, y4, r=0.82, mode="mult")

    # Graphical CC-CV taper characteristic box below multiplier
    y4_cv = 10.6
    ax.add_patch(Rectangle((17.5, y4_cv - 0.95), 3.4, 1.9, fc="#FFFFFF", ec=blk, lw=0.72, zorder=4))
    ax.plot([17.9, 19.8, 20.5], [y4_cv + 0.45, y4_cv + 0.45, y4_cv - 0.55], color=red, lw=0.88, zorder=6)
    _arr(19.2, y4_cv + 0.95, 19.2, y4 - 0.82, lw=0.68)
    ax.text(17.1, y4_cv, "CC\u2013CV\n$\\mathrm{SoC}_{\\mathrm{cv}}$", ha="right", va="center", fontsize=4.45, color=blk, linespacing=1.08, zorder=7)

    # Dashed gate firing wire into BESS VSC
    ax.plot([20.02, 28.0, 28.0, 46.8], [y4, y4, y4 - 2.30, y4 - 2.30], color=gry, lw=0.68, ls="--")
    _arr(46.8, y4 - 2.30, 46.8, y4 - 1.05, col=gry, lw=0.68, ls="--")

    # IEEE Multi-Cell Battery Stack (-|||-) -> DC/AC VSC -> Filter Coil -> Xfmr -> AC Bus
    _batt_stack(37.6, y4, col=blk)
    ax.text(37.6, y4 + 1.55, "BESS $E_{\\mathrm{bess}}$", ha="center", va="bottom", fontsize=4.65, color=blk, zorder=7)
    ax.plot([38.4, 45.5], [y4 + 0.52, y4 + 0.52], color=blk, lw=0.72)
    ax.plot([38.4, 45.5], [y4 - 0.52, y4 - 0.52], color=blk, lw=0.72)
    _vsc(46.8, y4, w=2.6, h=2.1, col=blk, dc_left=True)
    ax.plot([48.1, 63.0], [y4, y4], color=blk, lw=0.78)
    _coil_h(49.8, 54.0, y4, n=3, r_y=0.48, col=blk)
    _xfmr_h(56.8, y4, r=0.64, col=blk)
    _arr(59.0, y4 + 0.75, 62.2, y4 + 0.75, col=blk, lw=0.72)
    ax.text(60.6, y4 + 1.12, "$p_{\\mathrm{bess}}$", ha="center", va="bottom", fontsize=4.85, color=blk, zorder=7)

    # =========================================================================
    # ROW 5 (y = 6.4): Deadband, Communication Latency delta & HVDC Rectifier Port
    # =========================================================================
    y5 = ys[4]
    # Graphical Deadband-Droop Box
    ax.add_patch(Rectangle((3.8, y5 - 1.15), 3.2, 2.3, fc="#FFFFFF", ec=blk, lw=0.75, zorder=4))
    ax.plot([4.2, 6.6], [y5, y5], color="#94A3B8", lw=0.42, zorder=5)
    ax.plot([4.2, 5.0, 5.8, 6.6], [y5 - 0.65, y5, y5, y5 + 0.65], color=blk, lw=0.85, zorder=6)
    ax.text(5.4, y5 + 1.32, "Deadband", ha="center", va="bottom", fontsize=4.5, color=blk, zorder=7)

    # Graphical Delay Pulse Shift Block (Latency delta)
    _arr(7.0, y5, 9.6, y5)
    ax.add_patch(Rectangle((9.6, y5 - 1.15), 5.2, 2.3, fc="#FFFFFF", ec=blk, lw=0.75, zorder=4))
    ax.plot([10.1, 10.9, 10.9, 12.1], [y5 - 0.55, y5 - 0.55, y5 + 0.55, y5 + 0.55], color="#94A3B8", lw=0.65, ls=":", zorder=5)
    ax.plot([11.3, 12.4, 12.4, 14.2], [y5 - 0.55, y5 - 0.55, y5 + 0.55, y5 + 0.55], color=blk, lw=0.82, zorder=6)
    _arr(10.9, y5 + 0.15, 12.35, y5 + 0.15, col=red, lw=0.58)
    ax.text(12.2, y5 + 1.32, "Delay $\\delta$", ha="center", va="bottom", fontsize=4.7, color=blk, zorder=7)

    # Firing angle alpha trigger pulse box -> dashed control wire to HVDC Rectifier Bridge
    _arr(14.8, y5, 17.4, y5)
    ax.add_patch(Rectangle((17.4, y5 - 1.05), 3.4, 2.1, fc="#FFFFFF", ec=blk, lw=0.75, zorder=4))
    ax.plot([17.9, 18.7, 18.7, 19.2, 20.3], [y5 - 0.52, y5 - 0.52, y5 + 0.58, y5 - 0.52, y5 - 0.52], color=blk, lw=0.78, zorder=6)
    ax.text(19.1, y5 + 1.24, "Gate $\\alpha$", ha="center", va="bottom", fontsize=4.55, color=blk, zorder=7)
    ax.plot([20.8, 20.8, 49.4], [y5, y5 - 1.85, y5 - 1.85], color=gry, lw=0.68, ls="--")
    _arr(49.4, y5 - 1.85, 49.4, y5 - 1.05, col=gry, lw=0.68, ls="--")

    # Sending-End HVDC Rectifier Bridge + DC Smoothing Reactor + Converter Transformer on AC Bus
    ax.plot([50.7, 63.0], [y5, y5], color=blk, lw=0.78)
    _xfmr_h(56.8, y5, r=0.64, col=blk)
    _vsc(49.4, y5, w=2.6, h=2.1, col=blk, dc_left=True)
    ax.plot([39.2, 48.1], [y5 + 0.52, y5 + 0.52], color=blk, lw=0.75)
    _coil_h(42.2, 46.4, y5 + 0.52, n=3, r_y=0.45, col=blk)
    ax.plot([39.2, 48.1], [y5 - 0.52, y5 - 0.52], color=blk, lw=0.75)
    _arr(41.2, y5 + 0.52, 37.2, y5 + 0.52, col=blk, lw=0.78)
    ax.text(39.6, y5 + 1.18, "HVDC $P_{\\mathrm{hvdc}}$", ha="center", va="bottom", fontsize=4.7, color=blk, zorder=7)
    _arr(59.0, y5 + 0.75, 62.2, y5 + 0.75, col=blk, lw=0.72)
    ax.text(60.6, y5 + 1.12, "$p_{\\mathrm{port}}$", ha="center", va="bottom", fontsize=4.85, color=blk, zorder=7)

    # =========================================================================
    # RIGHT SIDE OF AC BUS (x = 63.0 .. 73.6): Fault Breaker, COI Inertia/Damping & PT/PLL Sensor
    # =========================================================================
    # 1) Top Contingency Open Circuit Breaker (Delta P_dist)
    ax.plot([x_ac, 65.8], [y1, y1], color=red, lw=0.82)
    ax.plot(65.8, y1, "o", color=red, mfc="#FFFFFF", mew=0.8, ms=2.2, zorder=6)
    ax.plot(68.2, y1, "o", color=red, mfc="#FFFFFF", mew=0.8, ms=2.2, zorder=6)
    ax.plot([65.8, 67.9], [y1, y1 + 1.35], color=red, lw=1.05, zorder=6)  # open breaker blade
    _arr(68.2, y1, 71.8, y1, col=red, lw=0.85)
    ax.text(68.8, y1 + 1.85, "Fault $\\Delta P_{\\mathrm{dist}}$", ha="center", va="bottom", fontsize=4.9, fontweight="bold", color=red, zorder=7)

    # 2) Equivalent COI Rotating Inertia Machine H_sys(n_h) & Shunt Load Damping Resistor D_L
    ax.plot([x_ac, 68.8, 68.8], [28.6, 28.6, 27.05], color=blk, lw=0.80)
    _gen(68.8, 25.5, r=1.55, col=blk, double_ring=True)
    ax.text(68.8, 23.55, "COI Inertia\n$H_{\\mathrm{sys}}(n_h)$", ha="center", va="top", fontsize=4.7, fontweight="bold", color=blk, linespacing=1.10, zorder=7)

    ax.plot([x_ac, 68.8], [18.6, 18.6], color=blk, lw=0.78)
    _res_v(68.8, 18.6, 15.3, n=4, w=0.44, col=blk)
    _ground(68.8, 15.15, w=1.30, col=blk)
    ax.text(70.1, 17.0, "$D_L$", ha="left", va="center", fontsize=5.0, fontweight="bold", color=blk, zorder=7)

    # 3) IEEE Instrument PT + Circular Frequency Transducer (f) -> Bottom Feedback Rail
    y_pt = 9.6
    ax.plot([x_ac, 65.0], [y_pt, y_pt], color=blk, lw=0.75)
    _xfmr_h(65.6, y_pt, r=0.46, col=blk)
    ax.plot([66.2, 67.7], [y_pt, y_pt], color=blk, lw=0.75)
    ax.add_patch(Circle((68.8, y_pt), 1.10, fc="#FFFFFF", ec=blk, lw=0.82, zorder=5))
    ax.text(68.8, y_pt, "$f$", ha="center", va="center", fontsize=5.8, fontweight="bold", color=blk, zorder=7)
    ax.text(70.3, y_pt, "PLL/\nPT", ha="left", va="center", fontsize=4.4, color=gry, linespacing=1.05, zorder=7)

    # Bottom Feedback Rail from (68.8, y_pt - 1.10) down to y = 1.15 and left to x = 1.8
    ax.plot([68.8, 68.8, fb_x, fb_x], [y_pt - 1.10, fb_y, fb_y, ys[0]], color=blk, lw=0.82)
    _arr(46.0, fb_y, 42.0, fb_y, col=blk, lw=0.82)
    _arr(16.0, fb_y, 12.0, fb_y, col=blk, lw=0.82)
    for y_tap in ys:
        ax.plot(fb_x, y_tap, "o", color=blk, ms=2.1, zorder=6)
        _arr(fb_x, y_tap, 3.8, y_tap, col=blk, lw=0.75)
    ax.text(31.5, fb_y + 0.42, "Frequency Feedback $\\Delta\\tilde{f}$", ha="center", va="bottom", fontsize=4.95, fontweight="bold", color=blk, zorder=7)


def _make_fig1c() -> None:
    """Subfigure 1(c): Real IEEE quantitative scaling plot + s-plane RHP-zero locus inset (Prop. 1)."""
    fig, ax = plt.subplots(figsize=(2.26, 1.56))
    fig.subplots_adjust(left=0.185, right=0.965, bottom=0.225, top=0.955)

    blk, blu, red = "#000000", "#004C97", "#B8292F"
    eta = np.linspace(0.12, 1.0, 60)
    q_rated, q_nl, tw0 = 0.86, 0.06, 2.0
    h_ibr, h_full = 1.26, 3.79

    tw_dec = np.full_like(eta, q_rated * tw0)
    q_part = q_nl + eta * (q_rated - q_nl)
    tw_part = q_part * tw0
    h_dec = 0.5 * (h_ibr + eta * h_full)
    h_part = np.full_like(eta, 0.5 * (h_ibr + h_full))

    ax.fill_between(eta, tw_part, tw_dec, facecolor="none", edgecolor=red, hatch="////", lw=0.0, alpha=0.35)
    ax.plot(eta, tw_dec, color=red, lw=1.15, label="$T_{w,\\mathrm{eff}}$ (decommit)")
    ax.plot(eta[::10], tw_dec[::10], "o", color=red, mfc="#FFFFFF", mew=0.8, ms=3.1)
    ax.plot(eta, tw_part, color=blu, lw=1.1, label="$T_{w,\\mathrm{eff}}$ (part-load)")
    ax.plot(eta[::10], tw_part[::10], "s", color=blu, mfc="#FFFFFF", mew=0.8, ms=2.9)
    ax.plot(eta, h_dec, color=red, lw=0.95, ls="--", label="$0.5H_{\\mathrm{sys}}$ (decommit)")
    ax.plot(eta, h_part, color=blu, lw=0.9, ls=":", label="$0.5H_{\\mathrm{sys}}$ (part-load)")

    ax.text(0.16, 1.18, "SFR Error\nWedge", fontsize=5.4, fontweight="bold", color=red, bbox=dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.88))
    ax.set_xlim(0.10, 1.02)
    ax.set_ylim(0.15, 2.85)
    ax.set_xlabel("Hydro Dispatch Fraction $\\eta_{\\mathrm{shave}}$", fontsize=6.4, labelpad=2.0)
    ax.set_ylabel("$T_{w,\\mathrm{eff}},\\; 0.5H_{\\mathrm{sys}}$ [s]", fontsize=6.4, labelpad=2.5)
    ax.tick_params(direction="in", top=True, right=True, labelsize=5.8, length=2.4, width=0.65)
    ax.grid(True, ls=":", lw=0.45, alpha=0.45)
    ax.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", framealpha=0.94, fontsize=4.65, handlelength=1.45, borderpad=0.22, labelspacing=0.18)

    # Complex s-plane RHP-zero & LHP-pole locus inset
    ins = ax.inset_axes([0.11, 0.61, 0.44, 0.34])
    ins.axhline(0, color=blk, lw=0.45)
    ins.axvline(0, color=blk, lw=0.55, ls="--")
    # Decommit RHP zero pinned at +0.625 rad/s; part-load moves RHP zero right to +2.8 rad/s
    ins.plot(-1.16, 0.0, "x", color=red, ms=3.8, mew=0.9)
    ins.plot(+0.62, 0.0, "o", color=red, mfc="#FFFFFF", ms=3.6, mew=0.95)
    ins.plot(+2.35, 0.0, "o", color=blu, mfc="#FFFFFF", ms=3.3, mew=0.85)
    ins.annotate("", xy=(2.12, 0.0), xytext=(0.86, 0.0), arrowprops=dict(arrowstyle="-|>", color=blu, lw=0.75, mutation_scale=5.5))
    ins.text(0.32, 0.35, "$z_{\\mathrm{wh}}$ pinned", fontsize=4.25, color=red, fontweight="bold")
    ins.text(1.15, -0.58, "$q_0\\!\\downarrow$", fontsize=4.35, color=blu, fontweight="bold")
    ins.text(-1.55, 0.35, "$s$-plane", fontsize=4.35, color=blk, fontweight="bold")
    ins.set_xlim(-1.75, 2.85)
    ins.set_ylim(-0.85, 0.85)
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_linewidth(0.55)

    _save_fig(fig, "fig1c_rhp_scaling")


def _make_fig1d() -> None:
    """Subfigure 1(d): Exact Case-1 nonlinear HYGOV momentum-integral decomposition (Thm. 1)."""
    fig, (ax_p, ax_f) = plt.subplots(
        2,
        1,
        figsize=(2.40, 1.56),
        sharex=True,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.11},
    )
    fig.subplots_adjust(left=0.195, right=0.965, bottom=0.225, top=0.955)

    blk, blu, red = "#000000", "#004C97", "#B8292F"

    df_c1 = pd.read_csv(RESULTS_DIR / "case1_underfreq_dual_nadir.csv")
    s_c1 = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))["case1_underfreq"]
    sub = df_c1[(df_c1["case_label"] == "LowImp_18MWs") & (df_c1["t_s"] <= 8.0)].sort_values("t_s")

    t = sub["t_s"].to_numpy()
    df_hz = sub["df_hz"].to_numpy()
    h_sys = float(s_c1["h_sys_s"])
    sb_mw = 300.0
    p_hy_mw = sub["p_hydro_pu"].to_numpy() * sb_mw
    p_imp_mw = sub["p_ibr_imp_pu"].to_numpy() * sb_mw
    p_net_mw = 2.0 * h_sys * sb_mw * np.gradient(df_hz / 50.0, t)

    t1 = float(s_c1["LowImp_18MWs"]["t_ext1_s"])
    t2 = float(s_c1["LowImp_18MWs"]["t_ext2_s"])
    i_t1 = int(np.argmin(np.abs(t - t1)))
    i_t2 = int(np.argmin(np.abs(t - t2)))
    # Exact water-hammer zero crossing t_rev and Stage-II net-power zero crossing t_def
    pos_hy = np.where((t > 0.25) & (p_hy_mw >= 0.0))[0]
    i_trev = int(pos_hy[0]) if len(pos_hy) else i_t1 + 10
    neg_mid = np.where((t > t1 + 0.25) & (t < t2) & (p_net_mw < 0.0))[0]
    i_tdef = int(neg_mid[0]) if len(neg_mid) else i_t1 + 15

    # Top plot: Power & Finite-Time Momentum Integrals [MW]
    ax_p.axhline(0.0, color="#64748B", lw=0.5)
    ax_p.fill_between(
        t[: i_t1 + 1],
        0.0,
        p_net_mw[: i_t1 + 1],
        facecolor="#D6EAF8",
        edgecolor=blu,
        hatch="////",
        lw=0.4,
        alpha=0.78,
    )
    ax_p.fill_between(
        t[i_tdef : i_t2 + 1],
        0.0,
        p_net_mw[i_tdef : i_t2 + 1],
        facecolor="#FADBD8",
        edgecolor=red,
        hatch="\\\\\\\\",
        lw=0.4,
        alpha=0.78,
    )
    ax_p.plot(t, p_hy_mw, color=blu, lw=0.95, ls="--", label="$\\Delta P_{\\mathrm{hydro}}$")
    ax_p.plot(t, p_imp_mw, color="#146B4E", lw=0.9, ls="-.", label="$P_{\\mathrm{imp}}$")
    ax_p.plot(t, p_net_mw, color=blk, lw=1.05, label="$\\Delta P_{\\mathrm{net}}$")
    ax_p.set_ylabel("Power [MW]", fontsize=6.0, labelpad=1.5)
    ax_p.set_ylim(-29.0, 23.0)
    ax_p.tick_params(direction="in", top=True, right=True, labelsize=5.3, length=2.1, width=0.65)
    ax_p.grid(True, ls=":", lw=0.42, alpha=0.45)
    ax_p.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=4.4, ncol=3, columnspacing=0.45, handlelength=1.2, borderpad=0.16)
    ax_p.text(0.38, -24.5, "Stage I", fontsize=4.65, fontweight="bold", color=blu, bbox=dict(boxstyle="square,pad=0.03", fc="#FFFFFF", ec="none", alpha=0.88))
    ax_p.text(2.42, -22.5, "$\\int_{t_{\\mathrm{exh}}}^{t_2}\\!\\Delta P_{\\mathrm{def}}\\mathrm{d}\\tau$", ha="center", fontsize=4.7, fontweight="bold", color=red, bbox=dict(boxstyle="square,pad=0.03", fc="#FFFFFF", ec="none", alpha=0.88))

    # Bottom plot: COI Frequency Trajectory Delta f(t) [Hz]
    ax_f.axhline(-0.50, color=red, lw=0.75, ls="--")
    ax_f.plot(t, df_hz, color=blu, lw=1.15)
    ax_f.plot(t[i_t1], df_hz[i_t1], "o", color=blu, mfc="#FFFFFF", mew=0.95, ms=3.2, zorder=6)
    ax_f.plot(t[i_t2], df_hz[i_t2], "o", color=red, ms=3.2, zorder=6)
    for idx_m, col_m in ((i_t1, blu), (i_trev, "#475569"), (i_tdef, "#9A4D08"), (i_t2, red)):
        ax_p.axvline(t[idx_m], color=col_m, lw=0.55, ls=":")
        ax_f.axvline(t[idx_m], color=col_m, lw=0.55, ls=":")
    ax_f.text(t[i_t1] + 0.16, df_hz[i_t1] - 0.11, "$\\Delta f_{\\mathrm{ext},1}$", fontsize=4.8, fontweight="bold", color=blu, bbox=dict(boxstyle="square,pad=0.03", fc="#FFFFFF", ec="none", alpha=0.9))
    ax_f.text(t[i_t2] + 0.16, -0.43, "$\\Delta f_{\\mathrm{ext},2}$", fontsize=4.8, fontweight="bold", color=red, bbox=dict(boxstyle="square,pad=0.03", fc="#FFFFFF", ec="none", alpha=0.9))
    ax_f.text(7.85, -0.48, "$-0.5$ Hz", ha="right", va="bottom", fontsize=4.75, color=red)
    ax_f.set_xlim(0.0, 8.0)
    ax_f.set_ylim(-0.62, 0.03)
    ax_f.set_xlabel("Time $t$ [s] ($t_1$: $0.34$ s, $t_{\\mathrm{exh}}$: $1.06$ s, $t_2$: $3.82$ s)", fontsize=5.85, labelpad=2.0)
    ax_f.set_ylabel("$\\Delta f$ [Hz]", fontsize=6.0, labelpad=1.5)
    ax_f.tick_params(direction="in", top=True, right=True, labelsize=5.3, length=2.1, width=0.65)
    ax_f.grid(True, ls=":", lw=0.42, alpha=0.45)

    _save_fig(fig, "fig1d_momentum_integral")


def _make_fig1e() -> None:
    """Subfigure 1(e): Quantitative 2D three-regime manifold & deliverability cuts (Thm. 2, Props. 4-5)."""
    fig, ax = plt.subplots(figsize=(2.26, 1.56))
    fig.subplots_adjust(left=0.175, right=0.965, bottom=0.225, top=0.955)

    blk, blu, red, grn = "#000000", "#004C97", "#B8292F", "#146B4E"

    imp = np.linspace(0.0, 160.0, 220)
    nh = np.linspace(1.0, 19.0, 220)
    IMP, NH = np.meshgrid(imp, nh)

    # Smooth analytical surrogate of 1st-extremum & 2nd-extremum excursion surfaces calibrated to 73-bus regimes
    f1_abs = 0.50 * (10.5 / np.maximum(NH + 1.2, 1.5)) ** 0.72 * (1.0 - 0.12 * np.tanh(IMP / 55.0))
    f2_abs = 0.50 * (7.0 / np.maximum(NH + 1.2, 1.5)) ** 0.58 * np.exp(-np.maximum(IMP - 16.0, 0.0) / 68.0) + 0.24 * (5.5 / np.maximum(NH, 1.5)) ** 0.35
    f_max = np.maximum(f1_abs, f2_abs)
    gap = f1_abs - f2_abs
    n_gscr = 5.0

    # Shade the 4 exact state-space domains above/below gSCR floor
    reg_map = np.zeros_like(IMP)
    reg_map[(NH >= n_gscr) & (f_max > 0.50) & (gap >= 0)] = 1.0  # Regime I
    reg_map[(NH >= n_gscr) & (f_max > 0.50) & (gap < 0)] = 2.0   # Regime II
    reg_map[(NH >= n_gscr) & (f_max <= 0.50)] = 3.0              # Safe Set F_safe

    cmap_reg = ListedColormap(["#F8E6E6", "#DCEBF7", "#FDEBD2", "#EAF6EE"])
    norm_reg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_reg.N)
    ax.pcolormesh(IMP, NH, reg_map, cmap=cmap_reg, norm=norm_reg, shading="auto", rasterized=True)

    # Hatched low-gSCR Regime III band (n_h < 5)
    ax.axhspan(1.0, n_gscr, facecolor="none", edgecolor=red, hatch="////", lw=0.0, alpha=0.42)
    ax.axhline(n_gscr, color=red, lw=1.0, ls="--")

    # Security frontier max|Delta f| = 0.50 Hz (for n_h >= 5) and zero-gap swapping curve G_f = 0 (inside unsafe domain)
    f_masked = np.where(NH >= n_gscr, f_max, np.nan)
    gap_masked = np.where((NH >= n_gscr) & (f_max >= 0.50), gap, np.nan)
    ax.contour(IMP, NH, f_masked, levels=[0.50], colors=[grn], linewidths=[1.35])
    ax.contour(IMP, NH, gap_masked, levels=[0.0], colors=[blu], linewidths=[1.05], linestyles=["-."])

    ax.text(80.0, 2.7, "Regime III: $\\mathrm{gSCR} < \\mathrm{gSCR}_{\\mathrm{crit}}$", ha="center", va="center", fontsize=4.95, fontweight="bold", color=red, bbox=dict(boxstyle="square,pad=0.06", fc="#FFFFFF", ec="none", alpha=0.88))
    ax.text(22.0, 7.8, "Regime II\n($G_f^{\\mp} < 0$)", ha="center", va="center", fontsize=5.0, fontweight="bold", color="#9A4D08")
    ax.text(112.0, 6.25, "Reg. I ($G_f^{\\mp}\\!>\\!0$)", ha="center", va="center", fontsize=4.8, fontweight="bold", color=blu)
    ax.text(39.0, 6.35, "$G_f^{\\mp}\\!=\\!0$", ha="left", va="center", fontsize=4.6, fontweight="bold", color=blu)
    ax.text(114.0, 17.0, "$\\mathcal{F}_{\\mathrm{safe}}$", ha="center", va="center", fontsize=6.4, fontweight="bold", color=grn)

    # Compact crisp white deliverability box inside F_safe
    ax.text(
        112.0,
        12.5,
        "$\\delta \\leq t - g^{-1}(I/P_{\\mathrm{dc}}^{\\max})$\n"
        "$A_{\\mathrm{req}}(Z_0,\\epsilon) \\leq \\int G_{\\mathrm{rec}}\\,\\mathrm{d}t$\n"
        "$V_j^{\\sigma}$: rainflow wear $L$",
        ha="center",
        va="center",
        fontsize=4.55,
        color=blk,
        linespacing=1.22,
        bbox=dict(boxstyle="square,pad=0.20", fc="#FFFFFF", ec=blk, lw=0.55, alpha=0.95),
    )

    ax.set_xlim(0.0, 160.0)
    ax.set_ylim(1.0, 19.0)
    ax.set_xticks([0, 40, 80, 120, 160])
    ax.set_yticks([1, 5, 10, 15, 19])
    ax.set_xlabel("Fast Impulse $\\mathcal{I}_{\\mathrm{fast}}$ [MW$\\cdot$s] / $\\Delta E_{\\mathrm{cv}}$", fontsize=6.2, labelpad=2.0)
    ax.set_ylabel("Online Hydro $n_h$", fontsize=6.3, labelpad=2.0)
    ax.tick_params(direction="in", top=True, right=True, labelsize=5.6, length=2.3, width=0.65)

    _save_fig(fig, "fig1e_three_regime_manifold")


def make_fig1_architecture() -> None:
    """Generate 5 standalone IEEE TPWRS subfigures (fig1a..fig1e) + combined fig1_hybrid_grid_architecture."""
    fig_a, ax_a = plt.subplots(figsize=(3.28, 1.62))
    fig_a.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    _draw_fig1a_on_ax(ax_a)
    _save_fig(fig_a, "fig1a_hvmv_network")

    fig_b, ax_b = plt.subplots(figsize=(3.72, 1.82))
    fig_b.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    _draw_fig1b_on_ax(ax_b)
    _save_fig(fig_b, "fig1b_closedloop_control")

    _make_fig1c()
    _make_fig1d()
    _make_fig1e()

    # Also assemble composite overview sheet for fig1_hybrid_grid_architecture.{pdf,png} test artifact
    fig, axes = plt.subplots(2, 1, figsize=(7.16, 3.78), gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.08})
    for a in axes:
        a.axis("off")
    ax_top_l = fig.add_axes([0.005, 0.49, 0.458, 0.50])
    ax_top_r = fig.add_axes([0.475, 0.49, 0.520, 0.50])
    _draw_fig1a_on_ax(ax_top_l)
    _draw_fig1b_on_ax(ax_top_r)
    for idx_sub, (stem_sub, box_sub) in enumerate(
        [
            ("fig1c_rhp_scaling", [0.005, 0.01, 0.32, 0.45]),
            ("fig1d_momentum_integral", [0.335, 0.01, 0.34, 0.45]),
            ("fig1e_three_regime_manifold", [0.685, 0.01, 0.31, 0.45]),
        ]
    ):
        ax_s = fig.add_axes(box_sub)
        ax_s.imshow(plt.imread(FIG_DIR / f"{stem_sub}.png"))
        ax_s.axis("off")
    _save_fig(fig, "fig1_hybrid_grid_architecture")


def make_fig2_decommitment_and_aemo() -> None:
    """Fig. 2: (a) Decommitment vs part-loading scaling; (b) AEMO TAS1/SA1 regimes; (c) 4-s FPP traces (7.16 x 2.65 in)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.65), layout="constrained")

    df_m = pd.read_csv(RESULTS_DIR / "mechanism_decommitment_scaling.csv")
    dec = df_m[df_m["strategy"] == "Unit_Decommitment"].sort_values("hydro_total_mw")
    prt = df_m[df_m["strategy"] == "Uniform_PartLoad"].sort_values("hydro_total_mw")

    l1 = ax1.plot(dec["hydro_total_mw"], dec["tw_eff_s"], "-o", color=PAL["warn"], ms=3.0, lw=1.4, label="Decommit $T_{w,\\mathrm{eff}}$")
    l2 = ax1.plot(prt["hydro_total_mw"], prt["tw_eff_s"], "--s", color=PAL["m2"], ms=2.8, lw=1.3, label="Part-load $T_{w,\\mathrm{eff}}$")
    ax1.set_xlabel("Total Hydro Output $P_{h,\\mathrm{tot}}$ (MW)")
    ax1.set_ylabel("Effective $T_{w,\\mathrm{eff}}$ (s)")
    ax1.set_ylim(0.2, 2.25)
    ax1.grid(True)

    ax1_r = ax1.twinx()
    l3 = ax1_r.plot(dec["hydro_total_mw"], dec["h_sys_s"], ":^", color=PAL["prop"], ms=3.0, lw=1.35, label="Decommit $H_{\\mathrm{sys}}$")
    ax1_r.set_ylabel("System Inertia $H_{\\mathrm{sys}}$ (s)", color=PAL["prop"])
    ax1_r.tick_params(axis="y", colors=PAL["prop"])
    ax1_r.set_ylim(1.0, 5.5)
    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=5.8, framealpha=0.92)
    ax1.set_title("(a) Decommitment vs. Part-Load")

    df_a = pd.read_csv(RESULTS_DIR / "aemo_tas1_sa1_regimes.csv")
    tas = df_a[df_a["REGIONID"] == "TAS1"]
    sa = df_a[df_a["REGIONID"] == "SA1"]

    ax2.scatter(
        tas["TOTALDEMAND"],
        tas["BASSLINK_MW"],
        s=5,
        alpha=0.28,
        color=PAL["prop"],
        edgecolors="none",
        label="TAS1 Basslink (5-min)",
    )
    ax2.axhline(0.0, color="#666666", lw=0.7, ls=":")
    ax2.axhline(300.0, color=PAL["limit"], lw=0.85, ls="--", label="Export trip risk ($325$ MW)")
    ax2.text(
        755,
        -420,
        f"SA1 5-min trough:\nmin ${sa['TOTALDEMAND'].min():.1f}$ MW",
        fontsize=5.9,
        color=PAL["warn"],
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF8F0", ec=PAL["warn"], lw=0.6),
    )
    ax2.set_xlabel("TAS1 Regional Demand (MW)")
    ax2.set_ylabel("Basslink HVDC Flow (MW)")
    ax2.set_title("(b) Open AEMO TAS1/SA1 Regimes")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=5.8, framealpha=0.92)

    df_f = pd.read_csv(RESULTS_DIR / "aemo_fpp_4s_traces.csv")
    f_tas = df_f[df_f["region"] == "TAS1"].sort_values("t_rel_s")
    f_main = df_f[df_f["region"] == "MAINLAND"].sort_values("t_rel_s")
    ax3.plot(f_main["t_rel_s"] / 60.0, f_main["df_hz"] * 1e3, color="#6B7280", lw=0.95, ls="--", label="Mainland NEM (4-s)")
    ax3.plot(f_tas["t_rel_s"] / 60.0, f_tas["df_hz"] * 1e3, color=PAL["prop"], lw=1.2, label="Async. TAS1 Island (4-s)")
    ax3.set_xlabel("Elapsed Telemetry Window (min)")
    ax3.set_ylabel("Freq. Dev. $\\Delta f$ (mHz)")
    ax3.set_title("(c) AEMO 4-s FPP Telemetry")
    ax3.grid(True)
    ax3.legend(loc="lower right", fontsize=5.8, framealpha=0.92)

    _save_fig(fig, "fig2_decommitment_and_aemo_telemetry")


def make_fig3_case1_underfreq() -> None:
    """Fig. 3: Case 1 Under-Frequency Dual Nadir & 73-Bus ANDES DAE Cross-Validation (7.16 x 4.05 in)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.05), sharex=True, layout="constrained")

    df = pd.read_csv(RESULTS_DIR / "case1_underfreq_dual_nadir.csv")
    andes_lo = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_low_impulse.csv")
    andes_hi = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_high_impulse.csv")
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    rmse_hi = s["andes_cross_validation"]["cases"]["uf_high_impulse"]["rmse_vs_reduced_hz"]
    c1_lo = s["case1_underfreq"]["LowImp_18MWs"]

    andes_lo = andes_lo[andes_lo["t_post_s"] >= 0.0].iloc[::32]
    andes_hi = andes_hi[andes_hi["t_post_s"] >= 0.0].iloc[::32]

    specs = [
        ("LowImp_18MWs", "Scarce $\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 18$ MW$\\cdot$s (2nd-nadir dominant)", PAL["warn"], "-"),
        ("MidImp_42MWs", "Transition $\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 42$ MW$\\cdot$s", PAL["m3"], "-."),
        ("HighImp_120MWs", "Adequate $\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 120$ MW$\\cdot$s (1st-nadir dominant)", PAL["prop"], "--"),
    ]

    for key, lbl, col, ls in specs:
        sub = df[df["case_label"] == key]
        t = sub["t_s"].to_numpy()
        axes[0, 0].plot(t, sub["df_hz"], color=col, ls=ls, lw=1.5, label=lbl)
        axes[0, 1].plot(t, sub["p_hydro_pu"], color=col, ls=ls, lw=1.4)
        axes[1, 0].plot(t, sub["p_ibr_imp_pu"], color=col, ls=ls, lw=1.45)
        axes[1, 1].plot(t, sub["e_imp_used_mws"], color=col, ls=ls, lw=1.45)

    axes[0, 0].plot(
        andes_lo["t_post_s"],
        andes_lo["df_coi_hz"],
        "o",
        color="#111111",
        ms=3.1,
        mfc="none",
        mew=0.9,
        label=f"73-Bus ANDES DAE (min RMSE ${rmse_hi*1e3:.1f}$ mHz)",
    )
    axes[0, 0].plot(andes_hi["t_post_s"], andes_hi["df_coi_hz"], "s", color="#111111", ms=2.9, mfc="none", mew=0.85)
    axes[0, 1].plot(andes_lo["t_post_s"], andes_lo["dp_hydro_pu"], "o", color="#111111", ms=2.9, mfc="none", mew=0.85, label="73-Bus ANDES HYGOV")

    y_min_c1 = min(-0.66, float(df["df_hz"].min()) - 0.11, float(andes_lo["df_coi_hz"].min()) - 0.11)
    axes[0, 0].axhline(-0.50, color=PAL["limit"], ls=":", lw=1.05)
    axes[0, 0].axhspan(y_min_c1, -0.50, color="#FDE8E8", alpha=0.40)
    axes[0, 0].text(13.8, -0.555, "UFLS Threshold $-0.50$ Hz", fontsize=6.05, color=PAL["limit"], fontweight="bold")
    axes[0, 0].annotate(
        f"2nd Nadir ${c1_lo['ext2_hz']:.2f}$ Hz\n(impulse exhausted)",
        xy=(c1_lo["t_ext2_s"], c1_lo["ext2_hz"]),
        xytext=(0.75, y_min_c1 + 0.022),
        arrowprops=dict(arrowstyle="->", lw=0.75, color=PAL["warn"]),
        fontsize=5.85,
        color=PAL["warn"],
    )
    axes[0, 0].set_ylabel("Freq. Dev. $\\Delta f$ (Hz)")
    axes[0, 0].set_ylim(y_min_c1, 0.04)
    axes[0, 0].set_title("(a) Bidirectional Under-Frequency Dual-Nadir Swapping")
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(0.99, 0.25), fontsize=5.5, framealpha=0.94)

    axes[0, 1].axhline(0.0, color="#666666", ls=":", lw=0.75)
    axes[0, 1].set_ylim(min(-0.017, float(c1_lo["min_p_hydro_pu"]) - 0.007), float(df["p_hydro_pu"].max()) + 0.004)
    axes[0, 1].annotate(
        "Non-minimum-phase\nwater-hammer pit",
        xy=(0.48, float(c1_lo["min_p_hydro_pu"])),
        xytext=(5.2, float(c1_lo["min_p_hydro_pu"]) - 0.0045),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#1F2937"),
        fontsize=5.9,
    )
    axes[0, 1].set_ylabel("Hydro $\\Delta P_{\\mathrm{hydro}}$ (p.u.)")
    axes[0, 1].set_title("(b) Nonlinear IEEE HYGOV Penstock Output")
    axes[0, 1].legend(loc="lower right", fontsize=6.0, framealpha=0.92)

    axes[1, 0].axhline(0.0, color="#666666", ls=":", lw=0.75)
    y_min_imp = min(-0.045, float(df["p_ibr_imp_pu"].min()) - 0.012)
    axes[1, 0].set_ylim(y_min_imp, float(df["p_ibr_imp_pu"].max()) + 0.008)
    axes[1, 0].text(4.8, y_min_imp * 0.78, "Proportional kinetic recharge", fontsize=6.0, color=PAL["warn"])
    axes[1, 0].set_xlabel("Post-Contingency Time $t$ (s)")
    axes[1, 0].set_ylabel("Fast-Impulse $\\Delta P_{\\mathrm{imp}}$ (p.u.)")
    axes[1, 0].set_title("(c) Washout Fast-Impulse Injection & Recharge")

    axes[1, 1].axhline(18.0, color=PAL["warn"], ls=":", lw=0.85)
    axes[1, 1].text(11.5, 20.5, "$18$ MW$\\cdot$s cap + recharge", fontsize=6.0, color=PAL["warn"])
    axes[1, 1].set_xlabel("Post-Contingency Time $t$ (s)")
    axes[1, 1].set_ylabel("Used Impulse $E_{\\mathrm{used}}$ (MW$\\cdot$s)")
    axes[1, 1].set_title("(d) Fast-Impulse Reservoir Conservation (Zero Leakage)")

    for ax in axes.flat:
        ax.set_xlim(0.0, 25.0)
        ax.grid(True)

    _save_fig(fig, "fig3_case1_underfreq_dual_nadir")


def make_fig4_case2_overfreq() -> None:
    """Fig. 4: Case 2 Over-Frequency HVDC Blocking Dual Peak & High-SoC Cutoff with zoomed SoC inset (7.16 x 4.05 in)."""
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.05), sharex=True, layout="constrained")

    df = pd.read_csv(RESULTS_DIR / "case2_overfreq_hvdc_dual_peak.csv")
    andes_hi = pd.read_csv(RESULTS_DIR / "andes_rts73_of_high_soc.csv")
    andes_mid = pd.read_csv(RESULTS_DIR / "andes_rts73_of_mid_soc.csv")
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    c2_hi = s["case2_overfreq"]["FullSoC_0980"]

    andes_hi = andes_hi[andes_hi["t_post_s"] >= 0.0].iloc[::32]
    andes_mid = andes_mid[andes_mid["t_post_s"] >= 0.0].iloc[::32]

    specs = [
        ("FullSoC_0980", "High $\\mathrm{SoC}_0\\! =\\! 0.980$ (2nd peak)", "BESS ($\\mathrm{SoC}_0\\! =\\! 0.98$)", PAL["warn"], "-"),
        ("MidSoC_072", "Headroom $\\mathrm{SoC}_0\\! =\\! 0.720$ (1st peak)", "BESS ($\\mathrm{SoC}_0\\! =\\! 0.72$)", PAL["prop"], "--"),
    ]

    for key, lbl, blbl, col, ls in specs:
        sub = df[df["case_label"] == key]
        t = sub["t_s"].to_numpy()
        axes[0, 0].plot(t, sub["df_hz"], color=col, ls=ls, lw=1.55, label=lbl)
        axes[0, 1].plot(t, sub["p_hydro_pu"], color=col, ls=ls, lw=1.4)
        axes[1, 0].plot(t, sub["p_bess_pu"], color=col, ls=ls, lw=1.45, label=blbl)
        axes[1, 1].plot(t, sub["soc"] * 100.0, color=col, ls=ls, lw=1.45)

    sub_hi = df[df["case_label"] == "FullSoC_0980"]
    axes[1, 0].plot(
        sub_hi["t_s"],
        sub_hi["p_ibr_sust_pu"],
        color=PAL["m2"],
        ls="-.",
        lw=1.3,
        label="Slow wind pitch ($\\tau_{\\mathrm{pitch}}\\! =\\! 8.5$ s)",
    )

    axes[0, 0].plot(andes_hi["t_post_s"], andes_hi["df_coi_hz"], "o", color="#111111", ms=3.0, mfc="none", mew=0.85, label="73-Bus ANDES DAE")
    axes[0, 0].plot(andes_mid["t_post_s"], andes_mid["df_coi_hz"], "s", color="#111111", ms=2.8, mfc="none", mew=0.85)
    axes[0, 0].axhline(0.50, color=PAL["limit"], ls=":", lw=1.0)
    y_top = max(float(df["df_hz"].max()), float(andes_hi["df_coi_hz"].max())) + 0.25
    axes[0, 0].annotate(
        f"1st Peak ${c2_hi['ext1_hz']:+.2f}$ Hz\n(water-hammer spike)",
        xy=(c2_hi["t_ext1_s"], c2_hi["ext1_hz"]),
        xytext=(0.75, c2_hi["ext1_hz"] + 0.34),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#1F2937"),
        fontsize=5.85,
    )
    axes[0, 0].annotate(
        f"Reduced 2nd peak ${c2_hi['ext2_hz']:+.2f}$ Hz\n(CC-CV + buffer cutoff)",
        xy=(c2_hi["t_ext2_s"], c2_hi["ext2_hz"]),
        xytext=(1.8, c2_hi["ext2_hz"] - 0.06),
        arrowprops=dict(arrowstyle="->", lw=0.75, color=PAL["warn"]),
        fontsize=5.95,
        color=PAL["warn"],
    )
    axes[0, 0].set_ylabel("Freq. Dev. $\\Delta f$ (Hz)")
    axes[0, 0].set_ylim(-0.04, y_top)
    axes[0, 0].set_title("(a) Sending-End HVDC Blocking Over-Frequency Dual Peaks")
    axes[0, 0].legend(loc="upper right", fontsize=5.8, framealpha=0.93)

    axes[0, 1].axhline(0.0, color="#666666", ls=":", lw=0.75)
    axes[0, 1].set_ylim(float(df["p_hydro_pu"].min()) - 0.005, float(c2_hi["max_p_hydro_pu"]) + 0.008)
    axes[0, 1].annotate(
        "Gate-closing positive\nwater-hammer spike",
        xy=(0.62, float(c2_hi["max_p_hydro_pu"])),
        xytext=(5.2, float(c2_hi["max_p_hydro_pu"]) - 0.005),
        arrowprops=dict(arrowstyle="->", lw=0.75, color="#1F2937"),
        fontsize=5.9,
    )
    axes[0, 1].set_ylabel("Hydro $\\Delta P_{\\mathrm{hydro}}$ (p.u.)")
    axes[0, 1].set_title("(b) Positive Water-Hammer Surge & Min-Gate Floor")

    axes[1, 0].set_ylim(-0.155, 0.012)
    axes[1, 0].set_xlabel("Post-Contingency Time $t$ (s)")
    axes[1, 0].set_ylabel("Absorption Power (p.u.)")
    axes[1, 0].set_title("(c) BESS Charging Cutoff Before Pitch Settling")
    axes[1, 0].legend(loc="upper right", fontsize=5.8, framealpha=0.93)

    axes[1, 1].axhline(98.35, color=PAL["limit"], ls="--", lw=0.95)
    axes[1, 1].set_xlabel("Post-Contingency Time $t$ (s)")
    axes[1, 1].set_ylabel("BESS $\\mathrm{SoC}$ (%)")
    axes[1, 1].set_ylim(70.5, 100.5)
    axes[1, 1].set_title("(d) State-of-Charge Saturation Trajectory")

    # Zoomed inset for 97.9% -> 98.35% CC-CV saturation trajectory
    ax_ins = axes[1, 1].inset_axes([0.38, 0.22, 0.57, 0.44])
    ax_ins.plot(sub_hi["t_s"], sub_hi["soc"] * 100.0, color=PAL["warn"], lw=1.35)
    ax_ins.axhline(98.35, color=PAL["limit"], ls="--", lw=0.85)
    ax_ins.set_xlim(0.0, 10.5)
    ax_ins.set_ylim(97.92, 98.45)
    ax_ins.set_title("Zoom: CC-CV ceiling $98.35\\%$", fontsize=5.5, pad=2)
    ax_ins.tick_params(labelsize=5.3)
    ax_ins.grid(True, alpha=0.3)

    for ax in axes.flat:
        ax.set_xlim(0.0, 25.0)
        ax.grid(True)

    _save_fig(fig, "fig4_case2_overfreq_hvdc_dual_peak")


def make_fig5_rts73_gscr_spatial() -> None:
    """Fig. 5: (a) 73-Bus RTS-GMLC Multi-Infeed gSCR(n_h, kappa_gfm); (b) Multi-Area Spatial & PLL Verification (7.16 x 2.75 in)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), layout="constrained")

    df_g = pd.read_csv(RESULTS_DIR / "case3_rts73_gscr_grid.csv")
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    an_cases = s["andes_cross_validation"]["cases"]
    pll_lo = an_cases["case3_low_gscr"]["pll_freq_dev_peak_hz"] * 1e3
    pll_hi = an_cases["case3_gfm_stabilized"]["pll_freq_dev_peak_hz"] * 1e3

    for kappa, lbl, col, mk, ls in [
        (0.00, "$\\kappa_{\\mathrm{gfm}} = 0\\%$ (100% GFL)", PAL["m1"], "v", ":"),
        (0.10, "$\\kappa_{\\mathrm{gfm}} = 10\\%$", PAL["warn"], "s", "-."),
        (0.25, "$\\kappa_{\\mathrm{gfm}} = 25\\%$", PAL["m2"], "o", "--"),
        (0.40, "$\\kappa_{\\mathrm{gfm}} = 40\\%$ (GFM-stabilized)", PAL["prop"], "^", "-"),
    ]:
        sub = df_g[np.isclose(df_g["gfm_share"], kappa)].sort_values("n_hydro_rts19")
        ax1.plot(sub["n_hydro_rts19"], sub["gscr"], color=col, marker=mk, ls=ls, ms=3.1, lw=1.35, label=lbl)

    ax1.axhline(1.45, color=PAL["limit"], ls="--", lw=1.0)
    ax1.axhspan(0.0, 1.45, color="#FDE8E8", alpha=0.40)
    ax1.text(7.3, 0.98, "Critical GFL stability floor $\\mathrm{gSCR}_{\\mathrm{crit}} = 1.45$", fontsize=6.0, color=PAL["limit"], fontweight="bold")
    ax1.set_xlabel("Online RTS-GMLC Synchronous Hydro Units $n_h$")
    ax1.set_ylabel("Multi-Infeed $\\mathrm{gSCR}(n_h, \\kappa_{\\mathrm{gfm}})$")
    ax1.set_xlim(0.7, 19.3)
    ax1.set_ylim(0.28, 7.35)
    ax1.set_title("(a) 73-Bus Kron-Reduced Multi-Infeed gSCR")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=5.9, framealpha=0.92)

    df_dae = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_low_impulse.csv")
    df_dae = df_dae[df_dae["t_post_s"] >= -0.5]
    ax2.plot(df_dae["t_post_s"], df_dae["df_area1_bus122_hz"], color=PAL["m2"], ls="--", lw=1.1, label="Area 1 Bus 122 (Hydro+Wind)")
    ax2.plot(df_dae["t_post_s"], df_dae["df_area2_bus215_hz"], color=PAL["m3"], ls="-.", lw=1.1, label="Area 2 Bus 215 (Hydro Hub)")
    ax2.plot(df_dae["t_post_s"], df_dae["df_area3_bus316_hz"], color=PAL["warn"], ls=":", lw=1.2, label="Area 3 Bus 316 (HVDC/IBR)")
    ax2.plot(df_dae["t_post_s"], df_dae["df_coi_hz"], color=PAL["prop"], ls="-", lw=1.5, label="73-Bus COI $\\Delta f_{\\mathrm{COI}}$")
    ax2.text(
        4.6,
        -0.13,
        f"GFL PLL1 slip ($n_h\\!=\\!2$):\n$\\kappa\\!=\\!10\\%$: ${pll_lo:.0f}$ mHz\n$\\kappa\\!=\\!40\\%$: ${pll_hi:.0f}$ mHz",
        fontsize=5.75,
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF8F0", ec=PAL["warn"], lw=0.6),
    )
    ax2.set_xlabel("Post-Contingency Time $t$ (s)")
    ax2.set_ylabel("Bus Frequency Deviation (Hz)")
    ax2.set_xlim(-0.5, 12.0)
    ax2.set_ylim(min(float(df_dae["df_coi_hz"].min()) - 0.08, -0.68), 0.06)
    ax2.set_title(f"(b) 73-Bus Spatial Frequency & PLL ($V_{{\\min}}\\!=\\!{an_cases['uf_low_impulse']['v_min_73bus_pu']:.3f}$ p.u.)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=5.8, framealpha=0.92)

    _save_fig(fig, "fig5_case3_rts73_gscr_spatial")


def make_fig6_phase_maps_and_station_margins() -> None:
    """Fig. 6: Bidirectional 450-point Three-Regime Phase Diagrams + Station Coupled Margins (7.16 x 2.85 in)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.85), layout="constrained")

    df_uf = pd.read_csv(RESULTS_DIR / "frontier_underfreq_2d.csv")
    df_of = pd.read_csv(RESULTS_DIR / "frontier_overfreq_2d.csv")
    df_mg = pd.read_csv(RESULTS_DIR / "critical_margin_pv_vs_pmsg.csv")

    reg_code = {
        "Safe": 0,
        "Regime_I_FirstExtremum": 1,
        "Regime_II_SecondExtremum": 2,
        "Regime_III_LowGSCR": 3,
        "Regime_WindowEndpoint": 4,
        "Regime_LaterExtremum": 4,
        "Regime_OtherExcursion": 4,
    }
    cmap4 = ListedColormap(["#DCEEFB", "#FDE0C5", "#F9B4AB", "#D8B4E2", "#91BBA6"])
    norm4 = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap4.N)

    def mark_missing_pairs(ax, x, y, gap):
        iy, ix = np.where(gap.isna().to_numpy())
        ax.scatter(x[ix], y[iy], s=2, marker=".", color="#333333")

    df_uf["rcode"] = df_uf["truth_regime"].map(reg_code)
    piv_u = df_uf.pivot(index="fast_impulse_mws", columns="n_hydro_rts19", values="rcode")
    piv_ugap = df_uf.pivot(index="fast_impulse_mws", columns="n_hydro_rts19", values="truth_gap_hz")
    xu = piv_u.columns.to_numpy()
    yu = piv_u.index.to_numpy()
    ax1.pcolormesh(xu, yu, piv_u.to_numpy(), cmap=cmap4, norm=norm4, shading="nearest")
    exchanges = pd.read_csv(RESULTS_DIR / "phase_swap_witnesses.csv")
    uf_swaps = exchanges[exchanges.direction.eq("underfreq") & exchanges.status.eq("witnessed")]
    ax1.scatter(uf_swaps.n_hydro_rts19, (uf_swaps.lo + uf_swaps.hi) / 2, marker="x", s=16,
                linewidths=0.8, color="black", label="Verified swap")
    ax1.legend(loc="upper left", fontsize=5.7)
    mark_missing_pairs(ax1, xu, yu, piv_ugap)
    ax1.set_xlabel("Online Hydro Units $n_h$ (RTS-GMLC)")
    ax1.set_ylabel("Fast Impulse $\\mathcal{I}_{\\mathrm{fast}}$ (MW$\\cdot$s)")
    ax1.set_title("(a) Under-Freq. Regime Map")

    df_of["rcode"] = df_of["truth_regime"].map(reg_code)
    piv_o = df_of.pivot(index="bess_soc0", columns="n_hydro_rts19", values="rcode")
    piv_ogap = df_of.pivot(index="bess_soc0", columns="n_hydro_rts19", values="truth_gap_hz")
    xo = piv_o.columns.to_numpy()
    yo = piv_o.index.to_numpy() * 100.0
    ax2.pcolormesh(xo, yo, piv_o.to_numpy(), cmap=cmap4, norm=norm4, shading="nearest")
    mark_missing_pairs(ax2, xo, yo, piv_ogap)
    ax2.set_xlabel("Online Hydro Units $n_h$ (RTS-GMLC)")
    ax2.set_ylabel("Pre-Event BESS $\\mathrm{SoC}_0$ (%)")
    ax2.set_title("(b) Over-Freq. HVDC Regime Map")

    legend_patches = [
        Patch(facecolor="#DCEEFB", edgecolor="#555555", label="Safe"),
        Patch(facecolor="#FDE0C5", edgecolor="#555555", label="Reg. I: 1st Ext."),
        Patch(facecolor="#F9B4AB", edgecolor="#555555", label="Reg. II: 2nd Ext."),
        Patch(facecolor="#D8B4E2", edgecolor="#555555", label="Reg. III: Low gSCR"),
    ]
    if 4 in set(df_uf["rcode"]) | set(df_of["rcode"]):
        legend_patches.append(Patch(facecolor="#91BBA6", label="Other window maximum"))
    ax2.legend(handles=legend_patches, loc="lower right", fontsize=5.7, framealpha=0.94)

    for ftype, lbl, col, mk, ls in [
        ("PMSG_Only", "100% PMSG Fleet (kinetic + pitch)", PAL["wind"], "o", "-"),
        ("Hybrid_50_50", "50/50 Hybrid PV\u2013PMSG Fleet", PAL["hyb"], "^", "-."),
        ("PV_Only", "100% Two-Stage PV Fleet", PAL["pv"], "s", "--"),
    ]:
        sub = df_mg[df_mg["fleet_type"] == ftype].sort_values("deload_ratio")
        ax3.plot(sub["deload_ratio"] * 100.0, sub["p_crit_mw"], color=col, marker=mk, ls=ls, ms=3.2, lw=1.4, label=lbl)

    ax3.set_xlabel("Renewable Deloading Ratio $\\delta_{\\mathrm{del}}$ (%)")
    ax3.set_ylabel("Critical Margin $P_{\\mathrm{crit}}^{\\star}$ (MW)")
    ax3.set_ylim(float(df_mg["p_crit_mw"].min()) - 3.0, float(df_mg["p_crit_mw"].max()) + 4.5)
    ax3.set_title("(c) Coupled Station-to-Grid Margin")
    ax3.grid(True)
    ax3.legend(loc="lower right", fontsize=5.7, framealpha=0.93)

    _save_fig(fig, "fig6_bidirectional_3regime_phase_maps")


def make_fig7_cross_model_audit() -> None:
    """Fig. 7: Cross-model audit, factorial GFM/disturbance audit, and boundary guard band (7.16 x 2.75 in)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.30), layout="constrained")

    df_au = pd.read_csv(RESULTS_DIR / "cross_model_sfr_audit.csv")
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    au = s["cross_model_audit"]
    cross = s["cross_condition_audit"]["methods"]

    tr = df_au["truth_worst_hz"].to_numpy()
    max_axis = max(float(np.max(tr)), float(df_au["m2_worst_hz"].max()), float(df_au["prop_worst_hz"].max())) * 1.06
    ax1.axvspan(0.50, max_axis, ymin=0.0, ymax=(0.50 - 0.08) / (max_axis - 0.08), color="#FDE8E8", alpha=0.45)
    ax1.scatter(tr, df_au["m1_worst_hz"], s=8, alpha=0.45, color=PAL["m1"], marker="x", label="M1: Thermal SFR")
    ax1.scatter(tr, df_au["m2_worst_hz"], s=8, alpha=0.45, color=PAL["m2"], marker="^", label="M2: Linear Hydro")
    ax1.scatter(tr, df_au["prop_worst_hz"], s=9, alpha=0.65, color=PAL["prop"], marker="o", label="Proposed")
    ax1.plot([0.1, max_axis], [0.1, max_axis], "k--", lw=0.85)
    ax1.axhline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    ax1.axvline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    ax1.text(
        0.54 + 0.25 * (max_axis - 0.54),
        0.12,
        "Dangerous\nFalse-Safe Zone",
        fontsize=5.8,
        color=PAL["limit"],
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=PAL["limit"], lw=0.6, alpha=0.92),
    )
    ax1.set_xlim(0.12, max_axis)
    ax1.set_ylim(0.08, max_axis)
    ax1.set_xlabel("Nonlinear Ground Truth $|\\Delta f_{\\max}|$ (Hz)")
    ax1.set_ylabel("Model Predicted $|\\Delta f_{\\max}|$ (Hz)")
    ax1.set_title("(a) Worst-Excursion Parity ($N\\! =\\! 450$)")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=5.8, framealpha=0.93)

    methods = ["M1\nThermal", "M2\nLin-Hydro", "M3\nNo-gSCR", "Proposed\n3-Regime"]
    keys = ["M1_ThermalSFR", "M2_LinearHydroStatic", "M3_DualExtNoGSCR", "Proposed_ThreeRegime"]
    original_rates = [au[k]["false_safe_rate_pct"] for k in keys]
    cross_rates = [cross[k]["false_safe_rate_pct"] for k in keys]
    x = np.arange(len(methods))
    width = 0.36
    b1 = ax2.bar(x - width / 2, original_rates, width, color="#9AA5B1", edgecolor="#222222", lw=0.5, label="450-pt slice")
    b2 = ax2.bar(x + width / 2, cross_rates, width, color=PAL["prop"], edgecolor="#222222", lw=0.5, label="360-pt factorial")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}", ha="center", fontsize=5.6)
    ax2.set_xticks(x, methods)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("False-Safe Miss Rate (%)")
    ax2.set_title("(b) Slice vs. Cross-Condition Audit")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=5.6, framealpha=0.93)

    guard_validation = s["boundary_band_audit"]["guard_validation"]
    guards = guard_validation["calibration"]
    guard_mhz = [row["guard_mhz"] for row in guards]
    fs_rates = [row["false_safe_rate_pct"] for row in guards]
    fa_rates = [row["false_alarm_rate_pct"] for row in guards]
    ax3.plot(guard_mhz, fs_rates, "-o", color=PAL["limit"], ms=3.2, lw=1.35, label="False-safe (calibration)")
    ax3.plot(guard_mhz, fa_rates, "--s", color=PAL["prop"], ms=3.0, lw=1.25, label="False alarm (calibration)")
    selected_guard = float(guard_validation["selected_guard_mhz"])
    validation = guard_validation["validation"]
    ax3.scatter(
        [selected_guard],
        [validation["false_safe_rate_pct"]],
        marker="*",
        s=55,
        color=PAL["limit"],
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
        label="Held-out false-safe",
    )
    ax3.scatter(
        [selected_guard],
        [validation["false_alarm_rate_pct"]],
        marker="D",
        s=24,
        color=PAL["prop"],
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
        label="Held-out false alarm",
    )
    ax3.axvline(selected_guard, color="#444444", ls=":", lw=0.9)
    ax3.text(selected_guard + 0.7, 92.0, f"{selected_guard:.0f} mHz\nselected", fontsize=5.7, color="#444444")
    ax3.set_xlabel("Frequency Guard Band (mHz)")
    ax3.set_ylabel("Boundary-Band Error Rate (%)")
    ax3.set_title("(c) Calibrated Guard + Held-Out Check")
    ax3.set_ylim(0, 112)
    ax3.grid(True)
    ax3.legend(loc="upper left", fontsize=5.2, framealpha=0.93)

    _save_fig(fig, "fig7_cross_model_sfr_blind_audit")


def make_fig8_mitigation_frontier() -> None:
    """Fig. 8: Operational Mitigation Frontiers for Minimum GFM Share & Scheduled BESS SoC Ceiling (3.50 x 3.65 in)."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 2.50), sharex=True, layout="constrained")

    df_sn = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    sub = df_sn[df_sn["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    nh = sub["param_primary"].to_numpy()
    k_pct = sub["min_gfm_share"].to_numpy() * 100.0
    soc_pct = sub["max_safe_soc0"].to_numpy() * 100.0

    ax1.fill_between(nh, k_pct, 40.0, color="#DCEEFB", alpha=0.55, label="gSCR-Safe GFM Region")
    ax1.fill_between(nh, 0.0, k_pct, color="#FDE8E8", alpha=0.45, label="Regime III GFL Risk")
    ax1.plot(nh, k_pct, "-o", color=PAL["prop"], ms=3.0, lw=1.45, label="Min. GFM share $\\kappa_{\\mathrm{gfm}}^{\\min}$")
    ax1.set_ylabel("Min. GFM Share $\\kappa_{\\mathrm{gfm}}^{\\min}$ (%)")
    ax1.set_ylim(0, 30)
    ax1.set_title("(a) Minimum GFM Share to Prevent Low-gSCR Instability")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=5.9, framealpha=0.92)

    y_lo_soc = min(90.0, float(np.min(soc_pct)) - 2.5)
    ax2.fill_between(nh, y_lo_soc, soc_pct, color="#ECFDF5", alpha=0.60, label="2nd-Peak Safe Charging")
    ax2.fill_between(nh, soc_pct, 99.0, color="#FDE8E8", alpha=0.45, label="Regime II Over-Freq. Risk")
    ax2.plot(nh, soc_pct, "-s", color=PAL["warn"], ms=3.0, lw=1.45, label="Max. scheduled $\\mathrm{SoC}_{\\max}^{\\mathrm{sched}}$")
    ax2.set_xlabel("Online Synchronous Hydro Units $n_h$ (RTS-GMLC)")
    ax2.set_ylabel("Max. Safe $\\mathrm{SoC}_0$ (%)")
    ax2.set_xlim(1, 19)
    ax2.set_ylim(y_lo_soc, 99.0)
    ax2.set_title("(b) Scheduled Midday BESS SoC Ceiling Under HVDC Export")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=5.9, framealpha=0.92)

    _save_fig(fig, "fig8_mitigation_design_frontier")


def make_fig9_dispatch_and_robustness() -> None:
    """Fig. 9: 24-h dispatch impact, security/cost tradeoff, and robust boundary evidence."""
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    base = pd.read_csv(RESULTS_DIR / "dispatch_baseline_24h.csv")
    sec = pd.read_csv(RESULTS_DIR / "dispatch_secured_24h.csv")
    swap = pd.read_csv(RESULTS_DIR / "swap_uncertainty_envelope.csv")
    disp = s["dispatch_optimization"]
    rob = s["robustness_analysis"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.16, 2.30), layout="constrained")
    ax1.plot(base["hour"], base["demand_mw"] + base["hvdc_export_mw"], color="#222222", lw=1.2, label="Demand + HVDC")
    ax1.plot(base["hour"], base["renewable_available_mw"], color=PAL["m2"], ls="--", lw=1.1, label="Renewable avail.")
    ax1.plot(base["hour"], base["hydro_mw"], color=PAL["m1"], lw=1.1, label="Baseline hydro")
    ax1.plot(sec["hour"], sec["hydro_mw"], color=PAL["prop"], lw=1.3, label="Secured hydro")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Power (MW)")
    ax1.set_title("(a) 24-h Dispatch")
    ax1.grid(True)
    ax1.legend(loc="upper left", fontsize=5.2, framealpha=0.93)

    labels = ["Cost\n(k$)", "Security\nviolations"]
    base_vals = [disp["baseline"]["total_cost_usd"] / 1000.0, disp["baseline"]["security_violations"]]
    sec_vals = [disp["secured"]["total_cost_usd"] / 1000.0, disp["secured"]["security_violations"]]
    x = np.arange(2)
    width = 0.36
    b1 = ax2.bar(x - width / 2, base_vals, width, color="#9AA5B1", label="Baseline")
    b2 = ax2.bar(x + width / 2, sec_vals, width, color=PAL["prop"], label="Secured")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}", ha="center", fontsize=5.8)
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Cost (k$) / Violation Count")
    ax2.set_title("(b) Cost--Security Tradeoff")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", fontsize=5.5, framealpha=0.93)

    found = swap[swap["swap_found"].astype(bool)]["swap_impulse_mws"].to_numpy(float)
    ax3.hist(found, bins=12, color=PAL["prop"], alpha=0.72, edgecolor="white", linewidth=0.4)
    ax3.axvline(np.percentile(found, 5), color=PAL["limit"], ls="--", lw=0.9, label="5--95% envelope")
    ax3.axvline(np.percentile(found, 95), color=PAL["limit"], ls="--", lw=0.9)
    ci = rob["guard_confidence"]["heldout_guard"]["false_safe_ci95"]
    ax3.text(
        0.04,
        0.95,
        f"Swap found: {len(found)}/{len(swap)}\n15 mHz guard false-safe\n95% CI: [{ci[0]*100:.1f}, {ci[1]*100:.1f}]%",
        transform=ax3.transAxes,
        va="top",
        fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", lw=0.5, alpha=0.94),
    )
    ax3.set_xlabel("Swap Threshold $\\mathcal{I}_{\\mathrm{fast}}^{\\star}$ (MW$\\cdot$s)")
    ax3.set_ylabel("Case Count")
    ax3.set_title("(c) Robust Boundary Evidence")
    ax3.grid(True, axis="y")
    ax3.legend(loc="upper right", fontsize=5.3, framealpha=0.93)

    _save_fig(fig, "fig9_dispatch_and_robustness")


def make_fig10_network_scuc() -> None:
    """Fig. 10: hydro availability and hourly replay of both frequency disturbances."""
    net = json.loads((RESULTS_DIR / "network_scuc_summary.json").read_text(encoding="utf-8"))
    cfg = json.loads((CONFIG_DIR / "grid_params.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 3.75), layout="constrained")
    availability_ax, uf_ax, of_ax = axes[0]
    for filename, label, color, style in (
        ("network_scuc_jan1_hydro_loading_feasibility.csv", "Jan 1, 00:00", "#686868", "--"),
        (
            "network_scuc_hydro_loading_feasibility.csv",
            f"{pd.Timestamp(net['study_date']):%b %d}, {net['start_hour']:02d}:00",
            PAL["prop"],
            "-",
        ),
    ):
        availability = pd.read_csv(RESULTS_DIR / filename)
        availability_ax.step(
            availability["hour_index"], availability["kth_highest_unit_availability_mw"],
            where="mid", label=label, color=color, ls=style, lw=1.5,
        )
    required_mw = float(availability["required_unit_mw"].iloc[0])
    availability_ax.axhline(required_mw, color=PAL["limit"], ls=":", lw=1.1,
                           label=f"Required: {required_mw:g} MW")
    availability_ax.set_title("(a) Fifth-ranked hydro unit")
    availability_ax.set_ylabel("Output cap (MW)")
    availability_ax.set_yticks([0, 12.5, 25, 37.5, 50])
    availability_ax.set_ylim(bottom=0)
    availability_ax.legend(loc="center", bbox_to_anchor=(0.50, 0.56), fontsize=5.7,
                           labelspacing=0.14, handlelength=1.6, frameon=False)

    cases = [
        ("baseline", "Baseline", "#575757", "-", "o"),
        ("secured_low_loading", rf"Control ($q_0\geq {net['secured_low_loading']['hydro_loading_floor']:.2f}$)", PAL["hyb"], "--", "s"),
        ("secured", rf"Main ($q_0\geq {net['secured']['hydro_loading_floor']:.2f}$)", PAL["prop"], "-.", "^"),
    ]
    for case, label, color, style, marker in cases:
        if net[case]["solver_status"] == "infeasible":
            continue
        replay = pd.read_csv(RESULTS_DIR / f"network_scuc_{case}_security_24h.csv")
        for ax, field in ((uf_ax, "underfreq_hz"), (of_ax, "overfreq_hz")):
            ax.plot(
                replay["hour_index"], replay[field], color=color, ls=style,
                marker=marker, ms=2.5, lw=1.0, label=label, markerfacecolor="white",
            )
    uf_ax.set_title("(b) Generation loss")
    of_ax.set_title("(c) Export blocking")
    uf_ax.set_ylabel(r"$|\Delta f|$ (Hz)")
    of_ax.set_ylabel(r"$|\Delta f|$ (Hz)")
    for ax in (uf_ax, of_ax):
        ax.axhline(cfg["df_max_hz"], color=PAL["limit"], ls=":", lw=1.1,
                   label=f"{cfg['df_max_hz']:.2f} Hz limit")
        ymax = max(float(np.max(line.get_ydata())) for line in ax.lines)
        tick_step = 0.25 if ymax > 0.75 else 0.10
        ax.set_yticks(np.arange(0, ymax * 1.10 + 1e-9, tick_step))
        ax.set_ylim(0, ymax * 1.10)
    for ax in (availability_ax, uf_ax, of_ax):
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour from start")
        ax.grid(True, axis="y")
    uf_ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.64), fontsize=5.1, frameon=False)
    cuts = pd.read_csv(RESULTS_DIR / "matched_scuc_cut_grid.csv")
    dae = pd.read_csv(RESULTS_DIR / "matched_scuc_dae_hourly.csv")
    if not dae["status"].eq("complete").all():
        raise ValueError("Figure 10 requires complete paired DAE replays.")
    cut_ax, loss_ax, block_ax = axes[1]
    block_zoom = block_ax.inset_axes([0.55, 0.48, 0.41, 0.37])
    for arm, label, color, style in (
        ("first", "First only", PAL["hyb"], "--"),
        ("dual", "Full window", PAL["prop"], "-"),
    ):
        subset = cuts[cuts["arm"].eq(arm) & cuts["admissible"]]
        cut_ax.plot(subset.hydro_online, subset.min_headroom_mw, color=color, ls=style,
                    label=label, marker=".", ms=2.8)
        for ax, direction in ((loss_ax, "uf"), (block_ax, "of")):
            group = dae[dae["case"].eq(arm) & dae.direction.eq(direction)]
            worst = group.loc[group.worst_abs_hz.idxmax()]
            trace = pd.read_csv(RESULTS_DIR / "matched_scuc_dae_traces" / worst.trace)
            ax.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls=style, lw=1.2, label=label)
            if direction == "of":
                block_zoom.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls=style, lw=0.9)
                block_zoom.plot(worst.worst_time_s, worst.worst_abs_hz, marker=".", ms=2.5, color=color)
    block_zoom.axhline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    block_zoom.set(xlim=(0.72, 1.02), ylim=(0.497, 0.516), xticks=[0.75, 1.0], yticks=[0.50, 0.515])
    block_zoom.tick_params(labelsize=4.1, length=1.3, pad=0.6)
    cut_ax.set(xlabel="Online hydro units", ylabel="Headroom (MW)", title="(d) Matched reserve cuts")
    cut_ax.legend(fontsize=5.7, frameon=False)
    for ax, limit, title in ((loss_ax, -0.5, "(e) DAE generation loss"),
                             (block_ax, 0.5, "(f) DAE export blocking")):
        ax.axhline(limit, color=PAL["limit"], ls=":", lw=1)
        ax.set(xlim=(0, 25), xlabel="Post-event time (s)", ylabel=r"$\Delta f_{\rm COI}$ (Hz)", title=title)
    for ax in axes[1]:
        ax.grid(True, axis="y")
    _save_fig(fig, "fig10_network_scuc")


def make_fig11_terminal_aware_of() -> None:
    """Fig. 11: terminal-aware OF envelope, export schedule, DAE replay and penalty frontier."""
    samples = pd.read_csv(RESULTS_DIR / "terminal_of_envelope_samples.csv")
    envelope = pd.read_csv(RESULTS_DIR / "terminal_of_envelope.csv")
    schedule = pd.read_csv(RESULTS_DIR / "terminal_aware_scuc_security_24h.csv")
    dae = pd.read_csv(RESULTS_DIR / "paired_terminal_hourly.csv")

    fig, axes = plt.subplots(3, 2, figsize=(7.16, 5.05), layout="constrained")
    envelope_ax, export_ax, trace_ax, penalty_ax, schedule_ax, saving_ax = axes.ravel()

    for n, group in samples[samples.status.eq("complete")].groupby("n_online"):
        if n < 3 or n > 8:
            continue
        group = group.sort_values("export_mw")
        envelope_ax.plot(group.export_mw, group.worst_abs_hz, marker="o", ms=2.6, lw=1.0, label=f"n={n}")
        cap = envelope.loc[envelope.hydro_online.eq(n)].iloc[0]
        envelope_ax.plot(cap.max_hvdc_export_mw, cap.worst_at_cap_hz, marker="*", ms=5.0, color=PAL["prop"])
    envelope_ax.axhline(0.485, color=PAL["limit"], ls="--", lw=1.0, label="0.485 Hz design limit")
    envelope_ax.axhline(0.50, color=PAL["limit"], ls=":", lw=1.0, label="0.50 Hz screen")
    envelope_ax.set(xlabel="Regional-base HVDC export (MW)", ylabel="Worst OF excursion (Hz)", title="(a) Explicit-terminal safety envelope")
    envelope_ax.set_xlim(10, 48)
    envelope_ax.set_ylim(0.10, 0.57)
    envelope_ax.legend(fontsize=5.5, frameon=False, ncol=2, loc="lower right")

    export_ax.step(schedule.hour_index, schedule.hvdc_export_mw, where="mid", color=PAL["prop"], lw=1.4, label="Scheduled export")
    export_ax.step(schedule.hour_index, schedule.terminal_of_export_cap_mw, where="mid", color=PAL["hyb"], ls="--", lw=1.1, label="Terminal-aware cap")
    early = dae.query("arm == 'early' and direction == 'of' and scale == 1")
    export_ax.step(early.hour, early.export_mw, where="mid", color=PAL["limit"], lw=1.1, label="Early sink")
    export_ax.set(xlabel="Hour from start", ylabel="Export (MW, 300-MVA base)", title="(b) Co-optimized export schedule")
    export_ax.set_ylim(0, 50)
    export_ax.set_xticks([0, 6, 12, 18, 23])
    export_ax.legend(fontsize=5.6, frameon=False)

    nominal = dae.query("direction == 'of' and scale == 1")
    for arm, label, color in (("cap","Cap","hyb"), ("early_off","Early disabled","limit"),
                              ("early","Early enabled","prop")):
        group = nominal[nominal.arm.eq(arm)]
        worst = group.loc[group.worst_abs_hz.idxmax()]
        trace = pd.read_csv(RESULTS_DIR / "paired_terminal_traces" / worst.trace)
        trace_ax.plot(trace.t_post_s, trace.df_coi_hz, color=PAL[color], lw=1.1, label=label)
    trace_ax.axhline(0.50, color=PAL["limit"], ls=":", lw=1.0)
    trace_ax.set(xlim=(0, 25), xlabel="Post-event time (s)", ylabel=r"$\Delta f_{\rm COI}$ (Hz)", title="(c) OF DAE replay at worst hour")
    trace_ax.legend(fontsize=5.6, frameon=False)

    folder = RESULTS_DIR/"continuous_boundary"
    grid = pd.read_csv(folder/"surface.csv")
    for n,color in [(5,PAL["prop"]),(6,PAL["hyb"])]:
        g=grid[grid.n==n]
        penalty_ax.plot(g.q,g.required_mw,color=color,label=f"{n} units",lw=1.4)
    penalty_ax.set(xlabel=r"Operating point $q_0$ (p.u.)",ylabel="Reserve (MW)",
                   title="(d) Interpolated 0.495-Hz boundary")
    penalty_ax.legend(frameon=False,fontsize=6,loc="center right")
    boundary = RESULTS_DIR/"resource_boundary"
    lag = pd.read_csv(boundary/"verification.csv").query(
        "up and reserve==9 and offset==0 and scale==1.02").sort_values("delay")
    probes = pd.read_csv(boundary/"probes.csv").query("reserve==9 and plateau==29")
    schedule_ax.plot(lag.delay*1000,lag.peak,lw=1.15,color=PAL["prop"],label="Reduced")
    schedule_ax.scatter(probes.delay*1000,probes.peak,s=13,marker="s",color=PAL["m1"],label="ANDES")
    schedule_ax.axhline(.495,ls=":",color="0.3",lw=.8)
    schedule_ax.set(xlabel="HVDC delay (ms)",ylabel="COI drop (Hz)",xlim=(0,200),
                    title="(e) Delay sensitivity, 9 MW")
    schedule_ax.legend(frameon=False,fontsize=6,loc="upper left")
    cycles = pd.read_csv(RESULTS_DIR/"rotor_cycle"/"grid.csv").query(
        "reserve==48 and offset==0").set_index("rate")
    x = np.arange(1,4)
    for rate,color,label in [(0,PAL["m1"],"Original"),(-8,"#B48016","Recovery"),(8,PAL["prop"],"Joint")]:
        saving_ax.plot(x,cycles.loc[rate,["peak1","peak2","peak3"]].astype(float),
                       marker="o",ms=3,lw=1.2,label=label,color=color)
    saving_ax.axhline(.495,color="0.35",ls=":",lw=.8)
    saving_ax.set(title="(f) Three losses, reduced model",ylabel="Max. deviation (Hz)",
                  xlabel="Event number",xticks=x,ylim=(.4,1.03))
    saving_ax.legend(frameon=False,ncol=3,loc="upper center",fontsize=5.8)
    for ax in axes.ravel():
        ax.grid(True, axis="y")
    _save_fig(fig, "fig11_terminal_aware_of")


def generate_latex_tables_and_macros() -> None:
    """Generate Table I..VII and complete data-linked metrics_macros.tex from results/summary_metrics.json."""
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((CONFIG_DIR / "grid_params.json").read_text(encoding="utf-8"))
    df_mg = pd.read_csv(RESULTS_DIR / "critical_margin_pv_vs_pmsg.csv")
    df_sn = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    df_stab_eig = pd.read_csv(RESULTS_DIR / "stability_eigenvalue_screen.csv")
    df_stab_tds = pd.read_csv(RESULTS_DIR / "stability_tds_screen.csv")

    aemo = s["aemo_telemetry"]
    an = s["andes_cross_validation"]
    au = s["cross_model_audit"]
    cross = s["cross_condition_audit"]
    boundary = s["boundary_band_audit"]
    stability = s["dynamic_stability_screen"]
    dispatch = s["dispatch_optimization"]
    network_scuc = s["network_scuc"]
    jan1_reference = s["network_scuc_jan1"]
    january_control = jan1_reference["secured_low_loading"]
    window_selection = s["network_scuc_window_selection"]
    load_shed_cases = s["network_scuc_load_shed_sensitivity"]["cases"]
    shed_low = next(row for row in load_shed_cases if float(row["load_shed_penalty_usd_mwh"]) == 100.0)
    shed_mid = next(row for row in load_shed_cases if float(row["load_shed_penalty_usd_mwh"]) == 500.0)
    shed_high = next(row for row in load_shed_cases if float(row["load_shed_penalty_usd_mwh"]) == 2000.0)
    shed_max_precontingency = max(
        float(case[name]["load_shed_mwh"]) for case in load_shed_cases for name in ("baseline", "secured")
    )
    shed_max_emergency = max(
        float(case[name]["contingency_load_shed_mwh"]) for case in load_shed_cases for name in ("baseline", "secured")
    )
    robustness = s["robustness_analysis"]
    guard_rows = robustness["guard_cost_tradeoff"]
    guard10 = next(row for row in guard_rows if float(row["guard_mhz"]) == 10.0)
    guard20 = next(row for row in guard_rows if float(row["guard_mhz"]) == 20.0)
    rt = s["runtime_benchmark"]
    c1 = s["case1_underfreq"]
    c2 = s["case2_overfreq"]
    gs = s["rts73_gscr_highlights"]
    reg_d = s["regime_distribution_450pts"]
    prov = s["provenance"]

    # Table I: Open-Source Benchmark & Empirical Telemetry Parameters (100% matched to grid_params.json & network_gscr.py)
    t1 = rf"""\begin{{table}}[!htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{3.0pt}}
\caption{{Benchmark network, hydraulic penstock, converter control, and empirical telemetry parameters.}}
\label{{tab:params}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lllc@{{}}}}
\toprule
\textbf{{Subsystem}} & \textbf{{Parameter}} & \textbf{{Symbol}} & \textbf{{Value}} \\
\midrule
73-Bus \texttt{{RTS-GMLC}} & Buses / AC branches / collector hubs & $N_b, N_\ell, N_{{\mathrm{{ibr}}}}$ & $73, 120, 18$ \\
Network & Synchronous hydro fleet & $N_h, P_{{h,\max}}, x_{{\mathrm{{tot}}}}$ & $19 \times 50\ \mathrm{{MW}}, 0.38\ \mathrm{{p.u.}}$ \\
 & Full hydro / residual IBR inertia & $H_{{h,\mathrm{{full}}}}, H_{{\mathrm{{ibr}}}}$ & ${cfg['hydro']['h_hydro_full_s']:.2f}\ \mathrm{{s}}, {cfg['hydro']['h_base_ibr_s']:.2f}\ \mathrm{{s}}$ \\
 & Regional base / frequency limit & $S_b, \Delta f_{{\max}}$ & ${cfg['s_base_mw']:.0f}\ \mathrm{{MW}}, \pm {cfg['df_max_hz']:.2f}\ \mathrm{{Hz}}$ \\
 & Critical multi-infeed gSCR & $\mathrm{{gSCR}}_{{\mathrm{{crit}}}}$ & ${cfg['gscr_crit']:.2f}$ \\
\midrule
IEEE \texttt{{HYGOV}} & Rated water starting time / sweep & $T_{{w0}}$ & $2.0\ \mathrm{{s}},\ 0.8\text{{--}}3.6\ \mathrm{{s}}$ \\
Penstock & Permanent / transient droop & $R_g, r_t, T_r$ & ${cfg['hydro']['r_gov']:.2f}, 0.08, 4.5\ \mathrm{{s}}$ \\
 & Servo lag / gate velocity / floor & $T_g, \dot{{g}}_{{\max}}, g_{{\min}}$ & ${cfg['hydro']['t_g_s']:.2f}\ \mathrm{{s}}, \pm {cfg['hydro']['dg_max_pu_s']:.2f}\ \mathrm{{p.u./s}}, 0.58$ \\
 & Turbine gain / no-load flow & $A_t, q_{{\mathrm{{nl}}}}$ & ${cfg['hydro']['a_t']:.2f}, {cfg['hydro']['q_nl_pu']:.2f}\ \mathrm{{p.u.}}$ \\
 & Full reverse-impulse factor & $\kappa_{{\mathrm{{wh}}}}^{{\infty}}$ & $0.244\text{{--}}0.383$ \\
\midrule
Hybrid GFL/GFM & Nominal GFM / GFL split & $\kappa_{{\mathrm{{gfm}}}}, 1-\kappa_{{\mathrm{{gfm}}}}$ & $30\% / 70\%$ \\
\& BESS Fleet & Upward / pitch-down lags & $\tau_{{\mathrm{{up}}}}, \tau_{{\mathrm{{pitch}}}}$ & ${cfg['ibr']['tau_sust_up_s']:.2f}\ \mathrm{{s}}, {cfg['ibr']['tau_pitch_down_s']:.1f}\ \mathrm{{s}}$ \\
 & Washout time constant & $\tau_w$ & ${cfg['ibr']['tau_washout_s']:.1f}\ \mathrm{{s}}$ \\
 & BESS CC--CV cutoff ceiling & $\mathrm{{SoC}}_{{\mathrm{{cv}}}}$ & ${cfg['bess']['soc_cv_cutoff']*100:.2f}\%$ \\
\midrule
Open AEMO NEM & \texttt{{TAS1}} Basslink flow range & $P_{{\mathrm{{hvdc}}}}$ & $[{aemo['tas1_basslink_max_import_mw']:.0f}, +{aemo['tas1_basslink_max_export_mw']:.0f}]\ \mathrm{{MW}}$ \\
Telemetry & \texttt{{SA1}} operational demand & $P_{{L,\mathrm{{SA1}}}}$ & $[{aemo['sa1_min_demand_mw']:.1f}, {aemo['sa1_max_demand_mw']:.0f}]\ \mathrm{{MW}}$ \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""
    (TAB_DIR / "table1_params.tex").write_text(t1, encoding="utf-8")

    # Table II: 73-Bus ANDES Nonlinear Multi-Converter DAE Verification & 450-Point 4-Method Blind Audit
    def _au_row(key: str, label: str, bold: bool = False) -> str:
        d = au[key]
        cells = [
            label,
            f"{d['false_safe_count']}/{d['n_unsafe_truth']}",
            f"{d['false_safe_rate_pct']:.2f}\\%",
            f"{d['classification_acc_pct']:.2f}\\%",
            f"{d['mae_worst_hz']:.4f}",
            f"{d['rmse_worst_hz']:.4f}",
            f"{d['mean_capacity_overest_mw']:.2f}",
        ]
        if bold:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        return " & ".join(cells) + r" \\"

    def _custom_au_row(
        label: str,
        false_safe_count: int,
        n_unsafe: int,
        false_safe_rate: float,
        accuracy: float,
        mae: float,
        rmse: float,
        margin: str,
        bold: bool = False,
    ) -> str:
        cells = [
            label,
            f"{false_safe_count}/{n_unsafe}",
            f"{false_safe_rate:.2f}\\%",
            f"{accuracy:.2f}\\%",
            f"{mae:.4f}",
            f"{rmse:.4f}",
            margin,
        ]
        if bold:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        return " & ".join(cells) + r" \\"

    c_ufl = an["cases"]["uf_low_impulse"]
    c_ufh = an["cases"]["uf_high_impulse"]
    c_ofh = an["cases"]["of_high_soc"]
    c_ofm = an["cases"]["of_mid_soc"]
    cross_prop = cross["methods"]["Proposed_ThreeRegime"]
    boundary_overall = boundary["overall"]
    guard_validation = boundary["guard_validation"]
    selected_guard_validation = guard_validation["validation"]

    def _dom_tag(case: dict, is_of: bool) -> str:
        names = {"first_extremum": "1st", "second_extremum": "2nd", "later_extremum": "Later"}
        kind = names.get(case["worst_kind"], case["worst_kind"].replace("_", " "))
        noun = "peak" if is_of else "nadir"
        return f"{kind} {noun}, {case['worst_abs_hz']:.3f}"

    t2 = rf"""\begin{{table*}}[!tbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.0pt}}
\caption{{Nonlinear 73-bus DAE cross-validation and multi-condition frequency security predictor audits.}}
\label{{tab:audit}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
\textbf{{73-Bus \texttt{{RTS-GMLC}} Nonlinear DAE Case}} & $\Delta f_{{\mathrm{{ext}},1}}^{{\mathrm{{DAE}}}}$, Hz & $\Delta f_{{\mathrm{{ext}},2}}^{{\mathrm{{DAE}}}}$, Hz & $G_f^{{\mathrm{{DAE}}}}$, Hz & Window extremum, Hz & $V_{{\min}}$, p.u. & COI RMSE, Hz \\
\midrule
UF-1: Gen trip, ${c1['dist_pu']:.3f}$ p.u., $n_h={c1['n_online']}/19$, $\mathcal{{I}}_{{\mathrm{{fast}}}}=18\ \mathrm{{MW\cdot s}}$ & ${c_ufl['observed_first_hz']:+.3f}$ & ${c_ufl['observed_second_hz']:+.3f}$ & ${c_ufl['observed_gap_hz']:+.3f}$ & {_dom_tag(c_ufl, False)} & ${c_ufl['v_min_73bus_pu']:.3f}$ & ${c_ufl['rmse_vs_reduced_hz']:.4f}$ \\
UF-2: Gen trip, ${c1['dist_pu']:.3f}$ p.u., $n_h={c1['n_online']}/19$, $\mathcal{{I}}_{{\mathrm{{fast}}}}=120\ \mathrm{{MW\cdot s}}$ & ${c_ufh['observed_first_hz']:+.3f}$ & ${c_ufh['observed_second_hz']:+.3f}$ & ${c_ufh['observed_gap_hz']:+.3f}$ & {_dom_tag(c_ufh, False)} & ${c_ufh['v_min_73bus_pu']:.3f}$ & ${c_ufh['rmse_vs_reduced_hz']:.4f}$ \\
OF-1: HVDC block, ${c2['dist_pu']:+.2f}$ p.u., $n_h={c2['n_online']}/19$, $\mathrm{{SoC}}_0=0.980$ & ${c_ofh['observed_first_hz']:+.3f}$ & ${c_ofh['observed_second_hz']:+.3f}$ & ${c_ofh['observed_gap_hz']:+.3f}$ & {_dom_tag(c_ofh, True)} & ${c_ofh['v_min_73bus_pu']:.3f}$ & ${c_ofh['rmse_vs_reduced_hz']:.4f}$ \\
OF-2: HVDC block, ${c2['dist_pu']:+.2f}$ p.u., $n_h={c2['n_online']}/19$, $\mathrm{{SoC}}_0=0.720$ & ${c_ofm['observed_first_hz']:+.3f}$ & ${c_ofm['observed_second_hz']:+.3f}$ & ${c_ofm['observed_gap_hz']:+.3f}$ & {_dom_tag(c_ofm, True)} & ${c_ofm['v_min_73bus_pu']:.3f}$ & ${c_ofm['rmse_vs_reduced_hz']:.4f}$ \\
\midrule
\textbf{{Predictor and Audit Set}} & False-Safe Count & False-Safe Rate & Safety Accuracy & MAE, Hz & RMSE, Hz & Margin Error, MW \\
\midrule
{_au_row("M1_ThermalSFR", "M1: Classical minimum-phase thermal SFR, 450-pt slice")}
{_au_row("M2_LinearHydroStatic", "M2: Transient-droop fleet-averaged hydro SFR, 450-pt slice")}
{_au_row("M3_DualExtNoGSCR", "M3: Operating-point dual-extremum boundary without gSCR, 450-pt slice")}
{_au_row("Proposed_ThreeRegime", r"TMSD: Unified three-regime manifold predictor, 450-pt slice", bold=True)}
{_custom_au_row(r"TMSD: 360-pt factorial GFM and disturbance audit", cross_prop['false_safe_count'], cross_prop['n_unsafe_truth'], cross_prop['false_safe_rate_pct'], cross_prop['classification_acc_pct'], cross_prop['mae_worst_hz'], cross_prop['rmse_worst_hz'], "--", bold=True)}
{_custom_au_row(rf"TMSD: targeted $\pm 20$ mHz boundary band, $N={boundary_overall['n_total']}$", boundary_overall['false_safe_count'], boundary_overall['n_unsafe_truth'], boundary_overall['false_safe_rate_pct'], boundary_overall['classification_acc_pct'], boundary_overall['mae_worst_hz'], boundary_overall['rmse_worst_hz'], f"{boundary['margin_audit']['mae_pcrit_mw']:.2f}")}
\bottomrule
\end{{tabular}}%
}}
\end{{table*}}
"""
    (TAB_DIR / "table2_cross_model_audit.tex").write_text(t2, encoding="utf-8")

    # Table III: Coupled Station-to-Grid Critical Contingency Margins Across Deloading Ratios
    rows_t3: list[str] = []
    for rd in (0.00, 0.05, 0.10, 0.15, 0.20, 0.25):
        sub_pv = df_mg[(np.isclose(df_mg["deload_ratio"], rd)) & (df_mg["fleet_type"] == "PV_Only")].iloc[0]
        sub_w = df_mg[(np.isclose(df_mg["deload_ratio"], rd)) & (df_mg["fleet_type"] == "PMSG_Only")].iloc[0]
        labels = {"Regime_I_FirstExtremum": "1st nadir", "Regime_II_SecondExtremum": "2nd nadir",
                  "Regime_LaterExtremum": "Later nadir", "Regime_WindowEndpoint": "Endpoint",
                  "Regime_OtherExcursion": "Other", "Regime_III_LowGSCR": "Low gSCR"}
        reg_pv = labels[sub_pv["binding_regime"]]
        reg_w = labels[sub_w["binding_regime"]]
        rows_t3.append(
            f"${rd*100:.0f}\\%$ & ${sub_pv['sustained_mw']:.1f}$ & ${sub_pv['fast_impulse_mws']:.1f} / {sub_w['fast_impulse_mws']:.1f}$ & "
            f"${sub_pv['p_crit_mw']:.1f}$ & {reg_pv} & ${sub_w['p_crit_mw']:.1f}$ & {reg_w} \\\\"
        )
    rows_t3_str = "\n".join(rows_t3)

    t3 = rf"""\begin{{table}}[!htbp]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.4pt}}
\caption{{Critical under-frequency contingency margins across converter deloading ratios.}}
\label{{tab:margins}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{@{{}}ccccccc@{{}}}}
\toprule
$\delta_{{\mathrm{{del}}}}$ & $\Delta P_{{\mathrm{{sust}}}}$, MW & PV / PMSG $\mathcal{{I}}_{{\mathrm{{fast}}}}$, $\mathrm{{MW\cdot s}}$ & PV $P_{{\mathrm{{crit}}}}^{{\star}}$, MW & PV Regime & PMSG $P_{{\mathrm{{crit}}}}^{{\star}}$, MW & PMSG Regime \\
\midrule
{rows_t3_str}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""
    (TAB_DIR / "table3_regime_margins.tex").write_text(t3, encoding="utf-8")

    # Table IV: compact ANDES small-signal and nonlinear stress screening around gSCR = 1.45.
    rows_t4: list[str] = []
    for safe_screen in (False, True):
        eig_sub = df_stab_eig[df_stab_eig["is_gscr_safe"].astype(bool) == safe_screen]
        for area3_flag in (False, True):
            sub_tds = df_stab_tds[
                (df_stab_tds["is_gscr_safe"].astype(bool) == safe_screen)
                & (df_stab_tds["area3_localized"].astype(bool) == area3_flag)
            ]
            screen_tag = "Pass" if safe_screen else "Low"
            location_tag = "Area 3" if area3_flag else "Global"
            eig_count_cell = f"${len(eig_sub)}$" if not area3_flag else "--"
            rows_t4.append(
                f"{screen_tag} & {location_tag} & {eig_count_cell} & ${float(eig_sub['min_damping_pct'].min()):.2f}$ & "
                f"${len(sub_tds)}$ & ${int(sub_tds['tds_busted'].astype(bool).sum())}$ & "
                f"${float(sub_tds['max_rotor_angle_spread_deg'].max()):.1f}$ & ${float(sub_tds['v_min_73bus_pu'].min()):.4f}$ & "
                f"${float(sub_tds['pll_freq_dev_peak_hz'].max()):.3f}$ \\\\"
            )
    rows_t4_str = "\n".join(rows_t4)
    t4 = rf"""\begin{{table*}}[!tbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3.8pt}}
\caption{{Small-signal eigenvalue and nonlinear time-domain stress screening across grid-strength regimes.}}
\label{{tab:stability}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}llrrrrrrr@{{}}}}
\toprule
$\mathrm{{gSCR}}$ Screen & Location & EIG Cases & Min. Damping, \% & TDS Cases & TDS Busts & Max. $\Delta\delta$, deg & $V_{{\min}}$, p.u. & PLL Slip, Hz \\
\midrule
{rows_t4_str}
\bottomrule
\end{{tabular*}}
\end{{table*}}
"""
    (TAB_DIR / "table4_dynamic_stability.tex").write_text(t4, encoding="utf-8")

    # Table V: dispatch impact and robust-boundary evidence.
    base_m = dispatch["baseline"]
    sec_m = dispatch["secured"]
    swap_m = robustness["swap_uncertainty"]
    guard_m = robustness["guard_confidence"]["heldout_guard"]
    t5 = rf"""\begin{{table*}}[!tbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{4.0pt}}
\caption{{Aggregated 24-h security-constrained dispatch performance and boundary-guard robustness.}}
\label{{tab:dispatch}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lccc@{{}}}}
\toprule
\textbf{{Dispatch Metric}} & \textbf{{Baseline}} & \textbf{{TMSD Secured}} & \textbf{{Change}} \\
\midrule
Total operating cost, USD/day & ${base_m['total_cost_usd']:.0f}$ & ${sec_m['total_cost_usd']:.0f}$ & $+{dispatch['cost_increase_pct']:.1f}\%$ \\
Renewable curtailment, MWh/day & ${base_m['total_curtailment_mwh']:.1f}$ & ${sec_m['total_curtailment_mwh']:.1f}$ & $+{sec_m['total_curtailment_mwh']-base_m['total_curtailment_mwh']:.1f}$ \\
Average installed GFM share, \% & ${base_m['average_gfm_share_pct']:.1f}$ & ${sec_m['average_gfm_share_pct']:.1f}$ & $+{sec_m['average_gfm_share_pct']-base_m['average_gfm_share_pct']:.1f}$ pp \\
Minimum online hydro units & ${base_m['min_hydro_online']}$ & ${sec_m['min_hydro_online']}$ & $+{sec_m['min_hydro_online']-base_m['min_hydro_online']}$ \\
Security-violation hours & ${base_m['security_violations']}$ & ${sec_m['security_violations']}$ & $-{base_m['security_violations']-sec_m['security_violations']}$ \\
Worst UF / OF excursion, Hz & ${base_m['max_underfreq_hz']:.3f}$ / ${base_m['max_overfreq_hz']:.3f}$ & ${sec_m['max_underfreq_hz']:.3f}$ / ${sec_m['max_overfreq_hz']:.3f}$ & within $\pm 0.50$ Hz \\
\midrule
\textbf{{Boundary-Guard Metric}} & \textbf{{Estimate}} & \textbf{{P5--P95 / 95\% CI}} & \textbf{{Sample}} \\
\midrule
Swap threshold, MW$\cdot$s & ${swap_m['swap_median_mws']:.1f}$ & $[{swap_m['swap_p05_mws']:.1f}, {swap_m['swap_p95_mws']:.1f}]$ & ${swap_m['n_swap_found']}/{swap_m['n_cases']}$ found; ${swap_m['n_right_censored']}$ censored; ${swap_m['n_unresolved']}$ jump \\
10 mHz guard false-safe / false-alarm & ${guard10['false_safe_count']}/{guard10['n_unsafe_truth']}$ / ${guard10['false_alarm_count']}/{guard10['n_safe_truth']}$ & -- & ${guard10['n_total']}$ validation \\
15 mHz guard false-safe rate & ${guard_m['false_safe_count']}/{guard_m['n_unsafe']}$ & $[{guard_m['false_safe_ci95'][0]*100:.1f}, {guard_m['false_safe_ci95'][1]*100:.1f}]\%$ & ${guard_m['n_unsafe']}$ unsafe \\
15 mHz guard false-alarm rate & ${guard_m['false_alarm_count']}/{guard_m['n_safe']}$ & $[{guard_m['false_alarm_ci95'][0]*100:.1f}, {guard_m['false_alarm_ci95'][1]*100:.1f}]\%$ & ${guard_m['n_safe']}$ safe \\
20 mHz guard false-alarm count & ${guard20['false_alarm_count']}/{guard20['n_safe_truth']}$ & -- & ${guard20['n_total']}$ validation \\
\bottomrule
\end{{tabular*}}
\end{{table*}}
"""
    (TAB_DIR / "table5_dispatch_robustness.tex").write_text(t5, encoding="utf-8")

    # Table VI reports all three MILPs on the same operating day.
    paired = json.loads((RESULTS_DIR / "matched_scuc_summary.json").read_text(encoding="utf-8"))
    dae = json.loads((RESULTS_DIR / "matched_scuc_dae_summary.json").read_text(encoding="utf-8"))
    multi = s["matched_scuc_multiwindow"]
    multi_dae = s["matched_scuc_multiwindow_dae"]
    strong = s["strong_baseline_audit"]
    price_sensitivity = s["refined_scuc_price_sensitivity"]
    price_deltas = price_sensitivity["refined_full_minus_control_usd"]
    first, dual = paired["first"], paired["dual"]
    nb = network_scuc["baseline"]
    nl = network_scuc["secured_low_loading"]
    ns = network_scuc["secured"]
    cases = [nb, nl, ns]
    max_gap = max(case["mip_gap"] for case in cases if case.get("mip_gap") is not None) * 100.0

    def _range(low: float, high: float, digits: int = 0) -> str:
        lower = f"{abs(low) if round(low, digits) == 0 else low:.{digits}f}"
        upper = f"{abs(high) if round(high, digits) == 0 else high:.{digits}f}"
        return lower if lower == upper else f"{lower}--{upper}"

    def _table_row(label, render):
        values = ["---" if case["solver_status"] == "infeasible" else render(case) for case in cases]
        return " & ".join([label, *values]) + r" \\"

    def _status(case):
        return {"optimal": "Optimal", "time_limit": "Feasible", "infeasible": "Infeasible"}[case["solver_status"]]

    table_rows = [
        "Solve outcome & " + " & ".join(_status(case) for case in cases) + r" \\",
        _table_row("Preventive dispatch cost, USD/day", lambda c: f"{c['dispatch_cost_usd']:,.0f}"),
        _table_row(r"\quad Fuel and startup cost, USD/day", lambda c: f"{c['fuel_cost_usd']+c['startup_cost_usd']:,.0f}"),
        _table_row(r"\quad Curtailment valuation, USD/day", lambda c: f"{c['curtailment_cost_usd']:,.0f}"),
        _table_row("Renewable curtailment, MWh/day", lambda c: f"{c['renewable_curtailment_mwh']:,.1f}"),
        _table_row("Load shedding, base / outages, MWh/day", lambda c: f"{c['load_shed_mwh']:.1f} / {c['contingency_load_shed_mwh']:.1f}"),
        _table_row("Online hydro units / individual loading, p.u.", lambda c: _range(c["min_hydro_online"], c["max_hydro_online"]) + " / " + _range(c["min_online_unit_loading"], c["max_online_unit_loading"], 3)),
        _table_row(r"Mean GFM share, \% / minimum gSCR", lambda c: f"{c['average_gfm_share_pct']:.2f} / {c['min_gscr']:.3f}"),
        _table_row("Regional violation hours, total / gSCR / UF / OF", lambda c: f"{c['regional_violation_hours']:.0f} / {c['gscr_violation_hours']:.0f} / {c['underfreq_violation_hours']:.0f} / {c['overfreq_violation_hours']:.0f}"),
        _table_row("Worst UF / OF excursion magnitude, Hz", lambda c: f"{c['max_underfreq_hz']:.4f} / {c['max_overfreq_hz']:.4f}"),
        _table_row(r"Maximum branch loading, \% / violation hours", lambda c: f"{c['max_branch_loading_pct']:.1f} / {c['n1_branch_violation_hours']:.0f}"),
        _table_row(r"MIP optimality gap, \%", lambda c: f"{100*c['mip_gap']:.2f}"),
    ]
    def paired_row(label, first_value, dual_value):
        return f"{label} & {first_value} & {dual_value} & ---" + r" \\"

    dae_by_arm = [dae["cases"][arm] for arm in ("first", "dual")]
    table_rows.extend([
        r"\midrule \textbf{Matched four-unit schedules at $q_0\ge 0.75$} & \textbf{First-Extremum Cuts} & \textbf{TMSD Full-Window} & \\",
        paired_row("Preventive dispatch cost, USD/day", f"{first['dispatch_cost_usd']:,.0f}", f"{dual['dispatch_cost_usd']:,.0f}"),
        paired_row("Renewable curtailment, MWh/day", f"{first['renewable_curtailment_mwh']:.0f}", f"{dual['renewable_curtailment_mwh']:.0f}"),
        paired_row("Reduced-model worst UF / OF, Hz", *[f"{c['max_underfreq_hz']:.4f} / {c['max_overfreq_hz']:.4f}" for c in (first, dual)]),
        paired_row("73-bus DAE worst UF / OF, Hz", *[f"{c['uf']['worst_abs_hz']:.4f} / {c['of']['worst_abs_hz']:.4f}" for c in dae_by_arm]),
        paired_row("73-bus DAE UF / OF violation hours", *[f"{c['uf']['violation_hours']} / {c['of']['violation_hours']}" for c in dae_by_arm]),
    ])
    rows_tex = "\n".join(table_rows)
    t6 = rf"""\begin{{table*}}[!tbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\caption{{Preventive 24-h DC-SCUC schedules and matched loading-floor comparison on the 73-bus system.}}
\label{{tab:network_scuc}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lccc@{{}}}}
\toprule
\textbf{{Metric}} & \textbf{{Baseline}} & \textbf{{{nl['hydro_loading_floor']*100:.0f}\% Loading Floor}} & \textbf{{{ns['hydro_loading_floor']*100:.0f}\% Loading Floor}} \\
\midrule
{rows_tex}
\bottomrule
\end{{tabular*}}
\end{{table*}}
"""
    (TAB_DIR / "table6_network_scuc.tex").write_text(t6, encoding="utf-8")

    # Table VII isolates the mechanism contribution and the multi-window decision evidence.
    strong_rows = []
    method_labels = (
        ("M1_ThermalSFR", "M1 thermal SFR"),
        ("M2_LinearHydroStatic", "M2 linear hydro static"),
        ("M3_FullWindow_NoGSCR", "M3 full-window without gSCR"),
        ("FirstOnly_GSCR", "First-extremum + gSCR"),
        ("Proposed_FullWindow_GSCR", "TMSD full-window + gSCR"),
    )
    for method, label in method_labels:
        stats = strong["summary"][f"matched_first/uf/{method}"]
        strong_rows.append(
            f"{label} & {stats['false_safe_count']}/{stats['n_unsafe']} & {stats['mae_hz']:.3f} & {stats['max_abs_error_hz']:.3f} " + r"\\"
        )
    feasible_windows = [w for w in multi["windows"] if w["status"] == "complete"]
    multi_rows = []
    for window in feasible_windows:
        first_uf = int(window["first"]["underfreq_violation_hours"])
        dual_uf = int(window["dual"]["underfreq_violation_hours"])
        multi_rows.append(
            f"{window['window_start'].replace('T', ' ')} & {first_uf} & {dual_uf} & {window['incremental_dispatch_cost_pct']:.2f}" + r"\% " + r"\\"
        )
    multi_rows.append(
        f"Total & {multi['totals']['first']['underfreq_violation_hours']} & {multi['totals']['dual']['underfreq_violation_hours']} & "
        f"{multi['incremental_cost_pct']['min']:.2f}--{multi['incremental_cost_pct']['max']:.2f}" + r"\% " + r"\\"
    )
    of = multi_dae["of_mapping_sensitivity"]
    terminal_scuc = s["terminal_aware_scuc"]
    terminal_dae = s["terminal_aware_scuc_dae"]
    terminal_metrics = terminal_scuc["metrics"]
    costs = s["paired_terminal_costs"]
    scores = {(r["arm"],r["direction"],r["scale"]): r for r in s["paired_terminal_replay"]["scores"]}
    paired_rows = []
    for arm, name in (("cap","Count cap"),("early","Early sink"),("guarded","Early sink + UF guard"),
                      ("stress",r"Early sink + 5\% UF design"),
                      ("inertia",r"Same design, $n\ge5$")):
        peaks = " / ".join(f"{scores[arm,d,1]['worst_hz']:.4f}" for d in ("uf","of"))
        violations = " / ".join(str(scores[arm,d,1.02]["violations"]) for d in ("uf","of"))
        paired_rows.append(f"{name} & {costs[arm]['total_cost_usd']/1000:.2f} & {peaks} & {violations}" + r" \\")
    t7 = rf"""\begin{{table*}}[!tbp]
\centering
\footnotesize
\setlength{{\tabcolsep}}{{6pt}}
\caption{{Multi-window decision validation, spatial disturbance placement, and scheduled storage offset ablation.}}
\label{{tab:decision_validation}}
\begin{{tabular*}}{{\textwidth}}{{@{{\extracolsep{{\fill}}}}lccc@{{}}}}
\toprule
\textbf{{Same-state under-frequency predictor}} & \textbf{{False-Safe}} & \textbf{{MAE, Hz}} & \textbf{{Max. Error, Hz}} \\
\midrule
{chr(10).join(strong_rows)}
\midrule
\textbf{{Matched multi-window DC-SCUC}} & \textbf{{First-Only UF h}} & \textbf{{TMSD UF h}} & \textbf{{Cost Premium}} \\
\midrule
{chr(10).join(multi_rows)}
\midrule
\textbf{{Over-frequency disturbance placement, {of['paired_hour_events']} h}} & \textbf{{Violation h}} & \textbf{{Worst Peak, Hz}} & \textbf{{Min. Margin, mHz}} \\
\midrule
Global PQ equivalent & {of['global_violation_hours']} & {multi_dae['totals']['of/global_pq']['worst_abs_hz']:.4f} & ${(0.50-multi_dae['totals']['of/global_pq']['worst_abs_hz'])*1000:.1f}$ \\
Area-3 localized proxy & {of['area3_violation_hours']} & {multi_dae['totals']['of/area3_localized']['worst_abs_hz']:.4f} & ${of['minimum_area3_margin_hz']*1000:.1f}$ \\
Explicit Bus-315 HVDC terminal & {of['terminal_violation_hours']} & {multi_dae['totals']['of/hvdc_terminal']['worst_abs_hz']:.4f} & ${of['minimum_terminal_margin_hz']*1000:.1f}$ \\
\midrule
\textbf{{Terminal-aware Bus-315 export cap}} & \textbf{{Cost Premium}} & \textbf{{Export Shortfall, MWh}} & \textbf{{DAE OF Violation h}} \\
\midrule
45-MW target, count-indexed cap & {terminal_scuc['incremental_dispatch_cost_pct']:.2f}\% & {terminal_metrics['hvdc_export_shortfall_mwh']:.2f} & {terminal_dae['violation_hours']}/{terminal_dae['hours']} \\
\midrule
\textbf{{Scheduled BESS offset and mitigation}} & \textbf{{Objective, kUSD}} & \textbf{{Nominal UF / OF, Hz}} & \textbf{{2\%-Stress UF / OF h}} \\
\midrule
{chr(10).join(paired_rows)}
\bottomrule
\end{{tabular*}}
\end{{table*}}
"""
    (TAB_DIR / "table7_decision_validation.tex").write_text(t7, encoding="utf-8")

    # The solver cannot assign costs or excursions to an infeasible schedule.
    network_values = {}

    def metric(name, value, digits=0, *, percent=False):
        number = r"\text{n/a}" if value is None else f"{value:.{digits}f}"
        if value is not None and percent:
            number += r"\%"
        network_values[name] = number

    for prefix, case in (("Base", nb), ("Control", nl), ("Sec", ns)):
        for suffix, key, digits in (
            ("Cost", "total_cost_usd", 0), ("DispatchCost", "dispatch_cost_usd", 0),
            ("CurtMWh", "renewable_curtailment_mwh", 1), ("GSCR", "min_gscr", 2),
            ("RegionalViolations", "regional_violation_hours", 0), ("GSCRViolations", "gscr_violation_hours", 0),
            ("UFViolations", "underfreq_violation_hours", 0), ("OFViolations", "overfreq_violation_hours", 0),
            ("MaxUFHz", "max_underfreq_hz", 4), ("MaxOFHz", "max_overfreq_hz", 4),
            ("MinHydro", "min_hydro_online", 0), ("MaxHydro", "max_hydro_online", 0),
            ("LoadShedMWh", "load_shed_mwh", 1), ("ContingencyLoadShedMWh", "contingency_load_shed_mwh", 1),
            ("MaxContingencyLoadShedMW", "max_contingency_load_shed_mw", 1),
        ):
            metric(prefix + suffix, case.get(key), digits)
        metric(prefix + "GFMSharePct", case.get("average_gfm_share_pct"), 1, percent=True)

    def delta(case, reference, *keys):
        if "dispatch_cost_usd" in case and "dispatch_cost_usd" in reference:
            return sum(case[key] - reference[key] for key in keys)
        return None

    cost_delta = delta(ns, nb, "dispatch_cost_usd")
    fuel_delta = delta(ns, nb, "fuel_cost_usd", "startup_cost_usd")
    curtailment_delta = delta(ns, nb, "curtailment_cost_usd")
    metric("PreventiveDeltaUsd", cost_delta)
    metric("FuelCostDeltaUsd", fuel_delta)
    metric("CurtailmentCostDeltaUsd", curtailment_delta)
    metric("FuelCostSharePct", 100 * fuel_delta / cost_delta if cost_delta else None, percent=True)
    metric("CurtailmentCostSharePct", 100 * curtailment_delta / cost_delta if cost_delta else None, percent=True)
    metric("GFMCostSecUsd", ns.get("gfm_cost_usd"))
    metric("BaseHydroOnline", nb["min_hydro_online"])
    metric("MainUFViolations", ns.get("underfreq_violation_hours"))
    metric("MainOFViolations", ns.get("overfreq_violation_hours"))
    for label, key in (("SecUFMarginMhz", "max_underfreq_hz"), ("SecOFMarginMhz", "max_overfreq_hz")):
        metric(label, (cfg["df_max_hz"] - ns[key]) * 1000 if key in ns else None, 1)
    metric("EligibleWindows", window_selection["eligible_windows"])
    metric("CandidateWindows", window_selection["candidate_windows"])
    metric("SecMinGFMSharePct", 100 * ns["min_gfm_share"] if "min_gfm_share" in ns else None, 1, percent=True)
    metric("LoadShedDeltaMWh", delta(ns, nb, "load_shed_mwh"), 1)
    metric("ContingencyLoadShedDeltaMWh", delta(ns, nb, "contingency_load_shed_mwh"), 1)
    metric("FloorCostDeltaUsd", delta(ns, nl, "dispatch_cost_usd"))
    metric("FloorCurtDeltaMWh", delta(ns, nl, "renewable_curtailment_mwh"), 1)
    metric("FloorCostIncreasePct", network_scuc["high_vs_low_dispatch_cost_increase_pct"], 2, percent=True)
    metric("ControlCostIncreasePct", network_scuc["low_loading_dispatch_cost_increase_pct"], 2, percent=True)
    metric("DispatchCostIncreasePct", network_scuc["dispatch_cost_increase_pct"], 2, percent=True)
    metric("CostIncreasePct", network_scuc["cost_increase_pct"], 2, percent=True)
    for prefix, key in (("CostIncrease", "cost_increase_bounds_pct"), ("FloorCostIncrease", "high_vs_low_cost_increase_bounds_pct")):
        lower, upper = network_scuc[key] or (None, None)
        metric(prefix + "LowerPct", lower, 2, percent=True)
        metric(prefix + "UpperPct", upper, 2, percent=True)
    metric("MaxMIPGapPct", max_gap, 2, percent=True)
    metric("DailyEnergyGWh", network_scuc["daily_load_gwh"], 1)
    metric("PeakLoadGW", network_scuc["peak_load_mw"] / 1000, 2)
    metric("ThermalCapacityGW", network_scuc["thermal_capacity_mw"] / 1000, 2)
    metric("GeneratorGroups", network_scuc["n_generator_groups"])
    network_values["Contingencies"] = ", ".join(network_scuc["contingencies"])
    metric("MatchedCostUSD", paired["incremental_dispatch_cost_usd"])
    metric("MatchedPremium", 100 * paired["incremental_dispatch_cost_usd"] / first["dispatch_cost_usd"], 2, percent=True)
    metric("MatchedCurtDelta", dual["renewable_curtailment_mwh"] - first["renewable_curtailment_mwh"])
    metric("PriceFullMinusFirstZeroUsd", price_deltas["refined_first"]["0"])
    metric("PriceFullMinusFirstDesignUsd", price_deltas["refined_first"]["150"])
    metric("PriceFullMinusFirstHighUsd", price_deltas["refined_first"]["300"])
    metric("PriceFullMinusLegacyZeroUsd", price_deltas["refined_legacy_full"]["0"])
    metric("PriceFullMinusLegacyDesignUsd", price_deltas["refined_legacy_full"]["150"])
    metric("PriceMatchedFullMinusFirstZeroUsd", price_sensitivity["matched_dual_minus_first_usd"]["0"])
    metric("PriceMatchedFullMinusFirstDesignUsd", price_sensitivity["matched_dual_minus_first_usd"]["150"])
    metric("PriceMatchedFullMinusFirstHighUsd", price_sensitivity["matched_dual_minus_first_usd"]["300"])
    metric("StrongFirstOnlyFalseSafePct", strong["summary"]["matched_first/uf/FirstOnly_GSCR"]["false_safe_rate_pct"], 0, percent=True)
    metric("StrongMOneMAEHz", strong["summary"]["matched_first/uf/M1_ThermalSFR"]["mae_hz"], 3)
    metric("StrongMTwoMAEHz", strong["summary"]["matched_first/uf/M2_LinearHydroStatic"]["mae_hz"], 3)
    metric("StrongMThreeMAEHz", strong["summary"]["matched_first/uf/M3_FullWindow_NoGSCR"]["mae_hz"], 3)
    metric("StrongProposedMAEHz", strong["summary"]["matched_first/uf/Proposed_FullWindow_GSCR"]["mae_hz"], 3)
    metric("MultiWindowFeasible", multi["n_feasible_windows"])
    metric("MultiWindowInfeasible", multi["n_infeasible_windows"])
    metric("MultiWindowSCUCFirstUF", multi["totals"]["first"]["underfreq_violation_hours"])
    metric("MultiWindowSCUCFullUF", multi["totals"]["dual"]["underfreq_violation_hours"])
    metric("MultiWindowDAEFirstUF", sum(w["cases"]["first"]["uf"]["global_pq"]["violation_hours"] for w in multi_dae["windows"].values()))
    metric("MultiWindowDAEFullUF", sum(w["cases"]["dual"]["uf"]["global_pq"]["violation_hours"] for w in multi_dae["windows"].values()))
    metric("MultiWindowDAEHours", sum(w["cases"]["first"]["uf"]["global_pq"]["hours"] for w in multi_dae["windows"].values()))
    metric("MultiWindowPremiumMinPct", multi["incremental_cost_pct"]["min"], 2, percent=True)
    metric("MultiWindowPremiumMaxPct", multi["incremental_cost_pct"]["max"], 2, percent=True)
    metric("OFGlobalViolationHours", of["global_violation_hours"])
    metric("OFAreaThreeViolationHours", of["area3_violation_hours"])
    metric("OFGlobalWorstHz", multi_dae["totals"]["of/global_pq"]["worst_abs_hz"], 4)
    metric("OFAreaThreeWorstHz", multi_dae["totals"]["of/area3_localized"]["worst_abs_hz"], 4)
    metric("OFTerminalViolationHours", of["terminal_violation_hours"])
    metric("OFTerminalWorstHz", multi_dae["totals"]["of/hvdc_terminal"]["worst_abs_hz"], 4)
    metric("OFTerminalMinMarginMhz", of["minimum_terminal_margin_hz"] * 1000.0, 3)
    metric("TerminalAwarePhysicalCostPremiumPct", terminal_scuc["incremental_dispatch_cost_pct"], 2, percent=True)
    metric("TerminalAwareTotalCostPremiumPct", 100.0 * (terminal_metrics["total_cost_usd"] / terminal_scuc["baseline_matched_dual_metrics"]["total_cost_usd"] - 1.0), 2, percent=True)
    metric("TerminalAwareExportMWh", terminal_metrics["hvdc_export_mwh"], 2)
    metric("TerminalAwareShortfallMWh", terminal_metrics["hvdc_export_shortfall_mwh"], 2)
    metric("TerminalAwareDAEViolationHours", terminal_dae["violation_hours"])
    metric("TerminalAwareDAEWorstHz", terminal_dae["worst_abs_hz"], 4)
    metric("TerminalAwareDAEMinMarginMhz", terminal_dae["min_nominal_margin_hz"] * 1000.0, 3)
    metric("TerminalAwareCapFourMW", 42.0, 0)
    metric("TerminalAwareCapEightMW", 45.0, 0)
    metric("OFMappingEffectAbsMhz", abs(of["mean_mapping_effect_hz"]) * 1000.0, 2)
    metric("OFAreaThreeMinMarginMhz", of["minimum_area3_margin_hz"] * 1000.0, 3)
    for arm, label in (("first", "First"), ("dual", "Full")):
        for direction in ("uf", "of"):
            case = dae["cases"][arm][direction]
            metric(f"Matched{label}{direction.upper()}", case["worst_abs_hz"], 4)
            metric(f"Matched{label}{direction.upper()}Hours", case["violation_hours"])
    cap, early = costs["cap"], costs["early"]
    metric("EarlySaving", cap["total_cost_usd"] - early["total_cost_usd"], 2)
    metric("EarlyPremium", early["dispatch_cost_usd"] - cap["dispatch_cost_usd"], 2)
    metric("EarlyOffHz", scores["early_off","of",1]["worst_hz"], 4)
    metric("EarlyOnHz", scores["early","of",1]["worst_hz"], 4)
    metric("EarlySink", scores["early","of",1]["sink_mws"], 2)
    cv = pd.read_csv(RESULTS_DIR / "paired_terminal_cv.csv")
    enabled = cv[cv.anticipatory].set_index("soc")
    metric("EarlyBeforeCV", enabled.at[.965, "worst_abs_hz"], 3)
    metric("EarlyNearCV", enabled.at[.98, "worst_abs_hz"], 3)
    metric("GuardCurt", costs["guarded"]["renewable_curtailment_mwh"])
    metric("GuardStress", scores["guarded","uf",1.02]["worst_hz"], 4)
    metric("StressCurt", costs["stress"]["renewable_curtailment_mwh"])
    metric("StressUF", scores["stress","uf",1.02]["worst_hz"], 4)
    metric("InertiaUF", scores["inertia","uf",1.02]["worst_hz"], 4)
    metric("InertiaCurt", costs["inertia"]["renewable_curtailment_mwh"])
    boundary_dir = RESULTS_DIR/"continuous_boundary"
    selected = pd.read_csv(boundary_dir/"selection.csv")
    july = pd.read_csv(boundary_dir/"comparison.csv").query("window=='0713T04'").set_index("policy")
    metric("BoundaryGain", july.at["balance","common_gain_usd"], 2)
    metric("BoundaryLower", july.at["equal","mip_dual_bound_usd"], 2)
    metric("BoundaryError", pd.read_csv(boundary_dir/"interior.csv").residual_hz.abs().max()*1000, 3)
    main = selected.query("hours==24").iloc[0]
    held = selected.query("hours==8")
    metric("JointSaving", main.saving_usd, 0)
    metric("JointSpill", main.saved_mwh, 0)
    metric("HeldSaving", held.saving_usd.sum(), 0)
    metric("HeldSpill", held.saved_mwh.sum(), 1)
    metric("JointUF", selected.uf_hz.max(), 4)
    metric("JointOF", selected.of_hz.max(), 4)
    timing = RESULTS_DIR/"impulse_timing"
    paired = pd.read_csv(timing/"summary.csv")
    main = paired.query("window=='0713T04'").iloc[0]
    held = paired.query("hours==8")
    replay = pd.read_csv(timing/"replay.csv")
    metric("TimedSaving",main.saving_usd,2)
    metric("TimedSpill",main.saved_mwh,0)
    metric("TimedHeld",held.saving_usd.sum(),2)
    metric("TimedHeldSpill",held.saved_mwh.sum(),0)
    metric("TimedLower",paired.lower_saving_usd.min(),2)
    for label,control in [("Timed","timed"),("Legacy","legacy"),("Shared","shared")]:
        part = replay.loc[replay.control==control]
        metric(label+"Peak",part.worst_abs_hz.max(),5)
        if control!="shared":
            metric(label+"Gross",part.gross_mws.max(),2)
    rotor = RESULTS_DIR/"rotor_cycle"
    grid = pd.read_csv(rotor/"grid.csv").query("reserve==48").groupby("rate").max(numeric_only=True)
    metric("NoRecovery",grid.loc[0,"peak"],3)
    metric("RecoveryOnly",grid.loc[-8,"peak"],3)
    metric("RecoveryJoint",grid.loc[8,"peak"],3)
    metric("RecoveryDebt",grid.loc[8,["debt1","debt2","debt3"]].max(),4)
    days = pd.read_csv(rotor/"hourly.csv").query("reserve in [15,16]").drop_duplicates(["window","reserve"])
    totals = days.groupby("reserve")[["cost_usd","spill_mwh"]].sum()
    metric("ScarceSaving",totals.loc[16,"cost_usd"]-totals.loc[15,"cost_usd"],2)
    metric("ScarceSpill",totals.loc[16,"spill_mwh"]-totals.loc[15,"spill_mwh"],0)
    traces = pd.read_csv(rotor/"dae.csv")
    for name,policy,up in [("CycleUF","cycle",True),("CycleOF","split",False),
                            ("CycleOff","cycle",False),("ScarceUF","scarce",True),
                            ("ScarceOF","scarce",False),("ReferenceUF","reference",True)]:
        block = traces[(traces.policy==policy)&(traces.up==up)]
        metric(name,block.peak.max(),5)
        if name=="CycleUF":
            metric("CycleDebt",block[["debt1","debt2","debt3"]].max().max(),5)
    coordination = RESULTS_DIR/"coordination"
    plans = pd.read_csv(coordination/"plans.csv")
    staged = plans.loc[plans.policy=="stage9_"]
    reference = plans.loc[plans.policy=="stage11_"]
    if len(staged)!=2 or len(reference)!=2 or not staged.ok.all() or not reference.ok.all():
        raise ValueError("Incomplete paired runback results")
    metric("RunSaving",reference.total.sum()-staged.total.sum(),2)
    metric("RunSpill",reference.spill.sum()-staged.spill.sum(),0)
    metric("RunUF",staged.uf.max(),5)
    metric("RunOF",staged.of.max(),5)
    metric("RunRefUF",reference.uf.max(),5)
    metric("RunLoss",staged.lost_mwh.max(),4)
    metric("RunRefLoss",reference.lost_mwh.max(),4)
    corrected = pd.read_csv(coordination/"dae.csv").query("n==5 and up")
    metric("KineticLoss",corrected.loss_mwh.max(),5)
    metric("KineticDebt",corrected.end_debt.max(),5)
    limit = RESULTS_DIR/"resource_boundary"
    paired = pd.read_csv(limit/"paired.csv")
    selected = paired.query("arm=='optimal' and reserve==9")
    for arm,suffix in [("prior","Prior"),("optimal","Peer")]:
        other=paired[(paired.arm==arm)&(paired.reserve==11)]
        if len(selected)!=2 or len(other)!=2 or not selected.ok.all() or not other.ok.all():
            raise ValueError("Incomplete delay comparison")
        metric("DelaySaving"+suffix,other.total.sum()-selected.total.sum(),2)
        metric("DelayUF"+suffix,other.uf.max(),5)
        metric("DelayLost"+suffix,other.shortfall.max(),4)
    metric("DelayUF",selected.uf.max(),5)
    metric("DelayOF",selected.of.max(),5)
    metric("DelayLost",selected.shortfall.max(),4)
    probe = pd.read_csv(limit/"probes.csv").set_index("tag")
    for name,ms in [("Short",100),("Mid",125),("Long",150)]:
        metric("Delay"+name,probe.at[f"optlag{ms}","peak"],5)
    network_macros = "\n".join(
        rf"\newcommand{{\MetricNetwork{name}}}{{{value}}}" for name, value in network_values.items()
    )

    # Data-linked LaTeX macros (100% coverage of all Case 1/2/3, Phase-Map, Audit, and Mitigation numbers)
    df_tw = df_sn[(df_sn["sweep_type"] == "tw_velm_swap") & (np.isclose(df_sn["param_secondary"], 0.16))].sort_values("param_primary")
    df_mit = df_sn[df_sn["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    k_gfm_n1 = float(df_mit[df_mit["param_primary"] == 1.0]["min_gfm_share"].iloc[0]) * 100.0
    k_gfm_n3 = float(df_mit[df_mit["param_primary"] == 3.0]["min_gfm_share"].iloc[0]) * 100.0
    soc_max_n3 = float(df_mit[df_mit["param_primary"] == 3.0]["max_safe_soc0"].iloc[0]) * 100.0
    soc_max_n15 = float(df_mit[df_mit["param_primary"] == 15.0]["max_safe_soc0"].iloc[0]) * 100.0
    w15_gain_pct = 100.0 * (s["station_coupled_margins_mw"]["pmsg_15pct_deload_mw"] - s["station_coupled_margins_mw"]["pv_15pct_deload_mw"]) / max(s["station_coupled_margins_mw"]["pv_15pct_deload_mw"], 1e-3)
    stab_min_damping = min(
        float(group["min_damping_pct"]) for group in stability["eigenvalue"]["by_gscr_screen"].values()
    )
    stab_max_pll = max(
        float(group["max_pll_slip_hz"]) for group in stability["time_domain"]["by_location"].values()
    )
    stab_min_voltage = min(
        float(group["min_voltage_pu"]) for group in stability["time_domain"]["by_location"].values()
    )

    macros = rf"""% Auto-generated from results/summary_metrics.json — DO NOT EDIT MANUALLY
\newcommand{{\MetricTotalFrontierPts}}{{{prov['total_2d_frontier_points']}}}
\newcommand{{\MetricPhaseMapGFMSharePct}}{{{prov['phase_map_gfm_share']*100:.1f}\%}}
\newcommand{{\MetricCrossConditionPts}}{{{cross['n_total']}}}
\newcommand{{\MetricCrossMOneFalseSafePct}}{{{cross['methods']['M1_ThermalSFR']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricCrossMTwoFalseSafePct}}{{{cross['methods']['M2_LinearHydroStatic']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricCrossMThreeFalseSafePct}}{{{cross['methods']['M3_DualExtNoGSCR']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricCrossPropFalseSafePct}}{{{cross_prop['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricCrossPropAccPct}}{{{cross_prop['classification_acc_pct']:.1f}\%}}
\newcommand{{\MetricCrossPropRMSEHz}}{{{cross_prop['rmse_worst_hz']:.4f}}}
\newcommand{{\MetricBoundaryBandPts}}{{{boundary['n_near_boundary']}}}
\newcommand{{\MetricBoundaryFalseSafePct}}{{{boundary_overall['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricBoundaryFalseAlarmPct}}{{{boundary_overall['false_alarm_rate_pct']:.1f}\%}}
\newcommand{{\MetricBoundaryMAEmHz}}{{{boundary_overall['mae_worst_hz']*1e3:.1f}}}
\newcommand{{\MetricBoundaryRMSEmHz}}{{{boundary_overall['rmse_worst_hz']*1e3:.1f}}}
\newcommand{{\MetricBoundaryUFFalseSafePct}}{{{boundary['by_direction']['underfreq']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricBoundaryOFFalseSafePct}}{{{boundary['by_direction']['overfreq']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricBoundaryUFMAEmHz}}{{{boundary['by_direction']['underfreq']['mae_worst_hz']*1e3:.1f}}}
\newcommand{{\MetricBoundaryOFMAEmHz}}{{{boundary['by_direction']['overfreq']['mae_worst_hz']*1e3:.1f}}}
\newcommand{{\MetricSelectedGuardMHZ}}{{{guard_validation['selected_guard_mhz']:.0f}}}
\newcommand{{\MetricGuardValidationPts}}{{{selected_guard_validation['n_total']}}}
\newcommand{{\MetricGuardValidationUnsafePts}}{{{selected_guard_validation['n_unsafe_truth']}}}
\newcommand{{\MetricGuardValidationSafePts}}{{{selected_guard_validation['n_safe_truth']}}}
\newcommand{{\MetricGuardValidationFalseSafeCount}}{{{selected_guard_validation['false_safe_count']}}}
\newcommand{{\MetricGuardValidationFalseAlarmCount}}{{{selected_guard_validation['false_alarm_count']}}}
\newcommand{{\MetricGuardFifteenFalseSafePct}}{{{selected_guard_validation['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricGuardFifteenFalseAlarmPct}}{{{selected_guard_validation['false_alarm_rate_pct']:.1f}\%}}

\newcommand{{\MetricStabilityEIGCases}}{{{stability['eigenvalue']['n_cases']}}}
\newcommand{{\MetricStabilityTDSCases}}{{{stability['time_domain']['n_cases']}}}
\newcommand{{\MetricStabilityUnstableCases}}{{{stability['eigenvalue']['unstable_cases']}}}
\newcommand{{\MetricStabilityBustedCases}}{{{stability['time_domain']['busted_cases']}}}
\newcommand{{\MetricStabilityDampingSpearman}}{{{stability['eigenvalue']['gscr_damping_spearman']:.2f}}}
\newcommand{{\MetricStabilityMinDampingPct}}{{{stab_min_damping:.2f}}}
\newcommand{{\MetricStabilityMaxAngleDeg}}{{{stability['time_domain']['max_rotor_angle_spread_deg']:.1f}}}
\newcommand{{\MetricStabilityMaxPLLSlipHz}}{{{stab_max_pll:.3f}}}
\newcommand{{\MetricStabilityMinVoltagePu}}{{{stab_min_voltage:.4f}}}

\newcommand{{\MetricDispatchBaseCost}}{{{dispatch['baseline']['total_cost_usd']:.0f}}}
\newcommand{{\MetricDispatchSecCost}}{{{dispatch['secured']['total_cost_usd']:.0f}}}
\newcommand{{\MetricDispatchCostIncreasePct}}{{{dispatch['cost_increase_pct']:.1f}\%}}
\newcommand{{\MetricDispatchBaseViolations}}{{{dispatch['baseline']['security_violations']}}}
\newcommand{{\MetricDispatchSecViolations}}{{{dispatch['secured']['security_violations']}}}
\newcommand{{\MetricDispatchBaseCurtMWh}}{{{dispatch['baseline']['total_curtailment_mwh']:.1f}}}
\newcommand{{\MetricDispatchSecCurtMWh}}{{{dispatch['secured']['total_curtailment_mwh']:.1f}}}
\newcommand{{\MetricDispatchSecGFMSharePct}}{{{dispatch['secured']['average_gfm_share_pct']:.1f}\%}}
\newcommand{{\MetricDispatchSecMinHydro}}{{{dispatch['secured']['min_hydro_online']}}}
{network_macros}
\newcommand{{\MetricJanuaryControlDispatchCost}}{{{january_control['dispatch_cost_usd']:.0f}}}
\newcommand{{\MetricJanuaryControlCurtMWh}}{{{january_control['renewable_curtailment_mwh']:.1f}}}
\newcommand{{\MetricJanuaryControlMaxUFHz}}{{{january_control['max_underfreq_hz']:.4f}}}
\newcommand{{\MetricJanuaryControlMaxOFHz}}{{{january_control['max_overfreq_hz']:.4f}}}
\newcommand{{\MetricJanuaryControlUFViolations}}{{{january_control['underfreq_violation_hours']:.0f}}}
\newcommand{{\MetricJanuaryControlOFViolations}}{{{january_control['overfreq_violation_hours']:.0f}}}
\newcommand{{\MetricShedPenaltyUsdMWh}}{{{network_scuc['load_shed_penalty_usd_mwh']:.0f}}}
\newcommand{{\MetricShedLowPreventiveIncreasePct}}{{{shed_low['dispatch_cost_increase_pct']:.1f}\%}}
\newcommand{{\MetricShedMidPreventiveIncreasePct}}{{{shed_mid['dispatch_cost_increase_pct']:.1f}\%}}
\newcommand{{\MetricShedHighPreventiveIncreasePct}}{{{shed_high['dispatch_cost_increase_pct']:.1f}\%}}
\newcommand{{\MetricShedMidCostIncreaseLowerPct}}{{{shed_mid['cost_increase_bounds_pct'][0]:.1f}\%}}
\newcommand{{\MetricShedMidCostIncreaseUpperPct}}{{{shed_mid['cost_increase_bounds_pct'][1]:.1f}\%}}
\newcommand{{\MetricShedHighCostIncreaseLowerPct}}{{{shed_high['cost_increase_bounds_pct'][0]:.1f}\%}}
\newcommand{{\MetricShedHighCostIncreaseUpperPct}}{{{shed_high['cost_increase_bounds_pct'][1]:.1f}\%}}
\newcommand{{\MetricShedMaxPreContingencyMWh}}{{{shed_max_precontingency:.2f}}}
\newcommand{{\MetricShedLowBasePreContingencyMWh}}{{{shed_low['baseline']['load_shed_mwh']:.2f}}}
\newcommand{{\MetricShedLowBasePreContingencyPct}}{{{shed_low['baseline']['load_shed_mwh']/(jan1_reference['daily_load_gwh']*1000.0)*100:.3f}\%}}
\newcommand{{\MetricShedMaxEmergencyMWh}}{{{shed_max_emergency:.1f}}}
\newcommand{{\MetricSwapFoundPts}}{{{robustness['swap_uncertainty']['n_swap_found']}}}
\newcommand{{\MetricSwapRightCensoredPts}}{{{robustness['swap_uncertainty']['n_right_censored']}}}
\newcommand{{\MetricSwapCensorLowerMWs}}{{640}}
\newcommand{{\MetricSwapMedianMWs}}{{{robustness['swap_uncertainty']['swap_median_mws']:.1f}}}
\newcommand{{\MetricSwapLowerMWs}}{{{robustness['swap_uncertainty']['swap_p05_mws']:.1f}}}
\newcommand{{\MetricSwapUpperMWs}}{{{robustness['swap_uncertainty']['swap_p95_mws']:.1f}}}
\newcommand{{\MetricSwapDampingSpearmanFound}}{{{robustness['swap_uncertainty']['spearman']['damping']:.2f}}}
\newcommand{{\MetricSwapDampingSpearmanCensored}}{{{robustness['swap_uncertainty']['spearman_with_censored_lower_bounds']['damping']:.2f}}}
\newcommand{{\MetricGuardFalseSafeUpperCIPct}}{{{robustness['guard_confidence']['heldout_guard']['false_safe_ci95'][1]*100:.1f}\%}}
\newcommand{{\MetricGuardFalseAlarmLowerCIPct}}{{{robustness['guard_confidence']['heldout_guard']['false_alarm_ci95'][0]*100:.1f}\%}}
\newcommand{{\MetricGuardFalseAlarmUpperCIPct}}{{{robustness['guard_confidence']['heldout_guard']['false_alarm_ci95'][1]*100:.1f}\%}}
\newcommand{{\MetricGuardTenFalseSafeCount}}{{{guard10['false_safe_count']}}}
\newcommand{{\MetricGuardTenFalseAlarmCount}}{{{guard10['false_alarm_count']}}}
\newcommand{{\MetricGuardTwentyFalseAlarmCount}}{{{guard20['false_alarm_count']}}}
\newcommand{{\MetricUnsafeTruthPts}}{{{au['Proposed_ThreeRegime']['n_unsafe_truth']}}}
\newcommand{{\MetricSafeTruthPts}}{{{reg_d.get('Safe', 0)}}}
\newcommand{{\MetricRegOnePts}}{{{reg_d.get('Regime_I_FirstExtremum', 0)}}}
\newcommand{{\MetricRegTwoPts}}{{{reg_d.get('Regime_II_SecondExtremum', 0)}}}
\newcommand{{\MetricRegThreePts}}{{{reg_d.get('Regime_III_LowGSCR', 0)}}}

\newcommand{{\MetricPropFalseSafeCount}}{{{au['Proposed_ThreeRegime']['false_safe_count']}}}
\newcommand{{\MetricPropFalseAlarmCount}}{{{au['Proposed_ThreeRegime']['false_alarm_count']}}}
\newcommand{{\MetricPropFalseSafePct}}{{{au['Proposed_ThreeRegime']['false_safe_rate_pct']:.2f}\%}}
\newcommand{{\MetricPropAccPct}}{{{au['Proposed_ThreeRegime']['classification_acc_pct']:.2f}\%}}
\newcommand{{\MetricPropMAEHz}}{{{au['Proposed_ThreeRegime']['mae_worst_hz']:.4f}}}
\newcommand{{\MetricPropRMSEHz}}{{{au['Proposed_ThreeRegime']['rmse_worst_hz']:.4f}}}
\newcommand{{\MetricMOneFalseSafeCount}}{{{au['M1_ThermalSFR']['false_safe_count']}}}
\newcommand{{\MetricMTwoFalseSafeCount}}{{{au['M2_LinearHydroStatic']['false_safe_count']}}}
\newcommand{{\MetricMThreeFalseSafeCount}}{{{au['M3_DualExtNoGSCR']['false_safe_count']}}}
\newcommand{{\MetricMOneFalseSafePct}}{{{au['M1_ThermalSFR']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricMTwoFalseSafePct}}{{{au['M2_LinearHydroStatic']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricMThreeFalseSafePct}}{{{au['M3_DualExtNoGSCR']['false_safe_rate_pct']:.1f}\%}}
\newcommand{{\MetricMOneRMSEHz}}{{{au['M1_ThermalSFR']['rmse_worst_hz']:.4f}}}
\newcommand{{\MetricMTwoRMSEHz}}{{{au['M2_LinearHydroStatic']['rmse_worst_hz']:.4f}}}
\newcommand{{\MetricMOneOverestMW}}{{{au['M1_ThermalSFR']['mean_capacity_overest_mw']:.1f}}}
\newcommand{{\MetricMTwoOverestMW}}{{{au['M2_LinearHydroStatic']['mean_capacity_overest_mw']:.1f}}}

\newcommand{{\MetricAndesMeanRMSEHz}}{{{an['mean_rmse_hz']:.4f}}}
\newcommand{{\MetricAndesMinRMSEmHz}}{{{an['min_rmse_hz']*1e3:.1f}}}
\newcommand{{\MetricAndesMaxRMSEHz}}{{{an['max_rmse_hz']:.4f}}}
\newcommand{{\MetricAndesUFLowRMSEmHz}}{{{c_ufl['rmse_vs_reduced_hz']*1e3:.1f}}}
\newcommand{{\MetricAndesUFHighRMSEmHz}}{{{c_ufh['rmse_vs_reduced_hz']*1e3:.1f}}}
\newcommand{{\MetricAndesOFMidRMSEmHz}}{{{c_ofm['rmse_vs_reduced_hz']*1e3:.1f}}}
\newcommand{{\MetricAndesUFLowExtOne}}{{{c_ufl['observed_first_hz']:.3f}}}
\newcommand{{\MetricAndesUFLowExtTwo}}{{{c_ufl['observed_second_hz']:.3f}}}
\newcommand{{\MetricAndesOFHighExtOne}}{{{c_ofh['observed_first_hz']:+.3f}}}
\newcommand{{\MetricAndesOFHighWorst}}{{{c_ofh['worst_abs_hz']:+.3f}}}
\newcommand{{\MetricAndesVminUF}}{{{c_ufl['v_min_73bus_pu']:.3f}}}
\newcommand{{\MetricAndesVmaxUF}}{{{c_ufl['v_max_73bus_pu']:.3f}}}
\newcommand{{\MetricCaseThreePLLLowmHz}}{{{an['cases']['case3_low_gscr']['pll_freq_dev_peak_hz']*1e3:.0f}}}
\newcommand{{\MetricCaseThreePLLGFMmHz}}{{{an['cases']['case3_gfm_stabilized']['pll_freq_dev_peak_hz']*1e3:.0f}}}
\newcommand{{\MetricPropTimeMs}}{{{rt['proposed_ms_per_point']:.2f}}}
\newcommand{{\MetricPropTailTimeMs}}{{{rt['proposed_p95_ms_per_point']:.2f}}}
\newcommand{{\MetricPropColdStartMs}}{{{rt['cold_start_ms']:.0f}}}
\newcommand{{\MetricPropMemoryMB}}{{{rt['memory']['rss_delta_cold_mb']:.2f}}}
\newcommand{{\MetricPropGSCRTimeMs}}{{{rt['component_median_ms']['gscr']:.2f}}}
\newcommand{{\MetricPropHeunTimeMs}}{{{rt['component_median_ms']['analytical']:.2f}}}
\newcommand{{\MetricAndesTimeS}}{{{rt['andes_73bus_s_per_point']:.1f}}}
\newcommand{{\MetricSpeedupVsAndes}}{{{s['speedup_vs_andes_73bus']:.0f}}}

\newcommand{{\MetricAEMOTasIntervals}}{{{aemo['tas1_intervals']}}}
\newcommand{{\MetricAEMOTasMaxExportMW}}{{{aemo['tas1_basslink_max_export_mw']:.0f}}}
\newcommand{{\MetricAEMOTasMaxImportMW}}{{{abs(aemo['tas1_basslink_max_import_mw']):.0f}}}
\newcommand{{\MetricAEMOTasExportRatioPct}}{{{aemo['tas1_max_export_to_demand_ratio']*100:.1f}\%}}
\newcommand{{\MetricAEMOTasRaiseSixMW}}{{{aemo['tas1_raise6s_median_mw']:.1f}}}
\newcommand{{\MetricAEMOSaMinDemandMW}}{{{aemo['sa1_min_demand_mw']:.1f}}}
\newcommand{{\MetricAEMOSaMaxDemandMW}}{{{aemo['sa1_max_demand_mw']:.0f}}}
\newcommand{{\MetricAEMOSaTroughPct}}{{{aemo['sa1_trough_fraction_below_400mw']*100:.1f}\%}}

\newcommand{{\MetricCOneNh}}{{{c1['n_online']}/{c1['n_total']}}}
\newcommand{{\MetricCOneDistPu}}{{{c1['dist_pu']:.3f}}}
\newcommand{{\MetricCOneSustMW}}{{{c1['sustained_mw']:.1f}}}
\newcommand{{\MetricCOneHsys}}{{{c1['h_sys_s']:.2f}}}
\newcommand{{\MetricCOneTwEff}}{{{c1['tw_eff_s']:.2f}}}
\newcommand{{\MetricCOneMinHydroPu}}{{{c1['LowImp_18MWs']['min_p_hydro_pu']:.3f}}}
\newcommand{{\MetricCOneLowTexhS}}{{{c1['LowImp_18MWs']['t_exh_s']:.1f}}}
\newcommand{{\MetricCOneLowExtOne}}{{{c1['LowImp_18MWs']['ext1_hz']:.3f}}}
\newcommand{{\MetricCOneLowExtTwo}}{{{c1['LowImp_18MWs']['ext2_hz']:.3f}}}
\newcommand{{\MetricCOneLowGap}}{{{c1['LowImp_18MWs']['gap_hz']:.2f}}}
\newcommand{{\MetricCOneLowTTwo}}{{{c1['LowImp_18MWs']['t_ext2_s']:.2f}}}
\newcommand{{\MetricCOneMidExtTwo}}{{{c1['MidImp_42MWs']['ext2_hz']:.3f}}}
\newcommand{{\MetricCOneHighExtOne}}{{{c1['HighImp_120MWs']['ext1_hz']:.3f}}}
\newcommand{{\MetricCOneHighExtTwo}}{{{c1['HighImp_120MWs']['ext2_hz']:.3f}}}
\newcommand{{\MetricCOneHighGap}}{{{c1['HighImp_120MWs']['gap_hz']:+.3f}}}
\newcommand{{\MetricCOneHighEusedMWs}}{{{c1['HighImp_120MWs']['e_used_end_mws']:.1f}}}

\newcommand{{\MetricCTwoNh}}{{{c2['n_online']}/{c2['n_total']}}}
\newcommand{{\MetricCTwoDistPu}}{{{c2['dist_pu']:+.2f}}}
\newcommand{{\MetricCTwoEbessMWh}}{{{c2['energy_mwh']:.0f}}}
\newcommand{{\MetricCTwoIfastMWs}}{{{c2['fast_impulse_mws']:.0f}}}
\newcommand{{\MetricCTwoMaxHydroPu}}{{{c2['FullSoC_0980']['max_p_hydro_pu']:+.3f}}}
\newcommand{{\MetricCTwoMinHydroPu}}{{{c2['FullSoC_0980']['min_p_hydro_pu']:.3f}}}
\newcommand{{\MetricCTwoPeakOne}}{{{c2['FullSoC_0980']['ext1_hz']:+.3f}}}
\newcommand{{\MetricCTwoTOneS}}{{{c2['FullSoC_0980']['t_ext1_s']:.2f}}}
\newcommand{{\MetricCTwoHighPeakTwo}}{{{c2['FullSoC_0980']['ext2_hz']:+.3f}}}
\newcommand{{\MetricCTwoTTwoS}}{{{c2['FullSoC_0980']['t_ext2_s']:.2f}}}
\newcommand{{\MetricCTwoHighGap}}{{{c2['FullSoC_0980']['gap_hz']:.3f}}}
\newcommand{{\MetricCTwoCutoffS}}{{{c2['FullSoC_0980']['t_cv_cutoff_s']:.1f}}}
\newcommand{{\MetricCTwoChopperEndS}}{{{c2['FullSoC_0980']['t_chopper_end_s']:.1f}}}
\newcommand{{\MetricCTwoMidEnd}}{{{c2['MidSoC_072']['end_hz']:+.3f}}}
\newcommand{{\MetricAndesOFSecond}}{{{c_ofh['observed_second_hz']:+.3f}}}
\newcommand{{\MetricCTwoMidEndSoCPct}}{{{c2['MidSoC_072']['soc_end_pct']:.1f}\%}}

\newcommand{{\MetricUFGridImpMin}}{{{prov['uf_grid_imp_range_mws'][0]:.0f}}}
\newcommand{{\MetricUFGridImpMax}}{{{prov['uf_grid_imp_range_mws'][1]:.0f}}}
\newcommand{{\MetricUFGridDistPu}}{{{prov['uf_grid_dist_pu']:.3f}}}
\newcommand{{\MetricOFGridSoCMinPct}}{{{prov['of_grid_soc_range_pct'][0]:.1f}\%}}
\newcommand{{\MetricOFGridSoCMaxPct}}{{{prov['of_grid_soc_range_pct'][1]:.2f}\%}}
\newcommand{{\MetricOFGridDistPu}}{{{prov['of_grid_dist_pu']:+.3f}}}
\newcommand{{\MetricMitigHVDCDistPu}}{{{prov['mitigation_hvdc_dist_pu']:+.3f}}}

\newcommand{{\MetricGSCRFull}}{{{gs['gscr_n19_gfm30']:.2f}}}
\newcommand{{\MetricGSCRLowGFM}}{{{gs['gscr_n2_gfm10']:.2f}}}
\newcommand{{\MetricGSCRHighGFM}}{{{gs['gscr_n2_gfm45']:.2f}}}
\newcommand{{\MetricWeakestBusID}}{{{gs['weakest_bus_id']}}}

\newcommand{{\MetricPVZeroMarginMW}}{{{s['station_coupled_margins_mw']['pv_0pct_deload_mw']:.1f}}}
\newcommand{{\MetricHybridZeroMarginMW}}{{{s['station_coupled_margins_mw']['hybrid_0pct_deload_mw']:.1f}}}
\newcommand{{\MetricPMSGZeroMarginMW}}{{{s['station_coupled_margins_mw']['pmsg_0pct_deload_mw']:.1f}}}
\newcommand{{\MetricPVFifteenMarginMW}}{{{s['station_coupled_margins_mw']['pv_15pct_deload_mw']:.1f}}}
\newcommand{{\MetricPMSGFifteenMarginMW}}{{{s['station_coupled_margins_mw']['pmsg_15pct_deload_mw']:.1f}}}
\newcommand{{\MetricPMSGFifteenGainPct}}{{{w15_gain_pct:.1f}\%}}

\newcommand{{\MetricSwapImpMinTw}}{{{float(df_tw['swap_impulse_mws'].min()):.1f}}}
\newcommand{{\MetricSwapImpMaxTw}}{{{float(df_tw['swap_impulse_mws'].max()):.1f}}}
\newcommand{{\MetricMinGFMAtNOnePct}}{{{k_gfm_n1:.1f}\%}}
\newcommand{{\MetricMinGFMAtNThreePct}}{{{k_gfm_n3:.1f}\%}}
\newcommand{{\MetricMaxSoCAtNThreePct}}{{{soc_max_n3:.1f}\%}}
\newcommand{{\MetricMaxSoCAtNFifteenPct}}{{{soc_max_n15:.1f}\%}}
"""
    (TAB_DIR / "metrics_macros.tex").write_text(macros, encoding="utf-8")


def _ieee_ax(ax: plt.Axes, grid_axis: str = "both") -> None:
    """Apply strict IEEE Transactions 4-wall inward-tick axis formatting."""
    ax.tick_params(direction="in", which="both", top=True, right=True, labelsize=6.3, length=2.5, width=0.68)
    for sp in ax.spines.values():
        sp.set_linewidth(0.72)
        sp.set_color("#000000")
    if grid_axis == "both":
        ax.grid(True, ls=":", lw=0.45, alpha=0.42)
    elif grid_axis in ("x", "y"):
        ax.grid(True, axis=grid_axis, ls=":", lw=0.45, alpha=0.42)
    else:
        ax.grid(False)


def _panel_tag(ax: plt.Axes, tag: str, x: float = 0.022, y: float = 0.91, ha: str = "left") -> None:
    """Place crisp IEEE in-panel sub-label (a), (b), ... without overhead title banners."""
    ax.text(
        x,
        y,
        tag,
        transform=ax.transAxes,
        ha=ha,
        va="top",
        fontsize=6.8,
        fontweight="bold",
        color="#000000",
        bbox=dict(boxstyle="square,pad=0.10", fc="#FFFFFF", ec="none", alpha=0.86),
        zorder=8,
    )


def make_single_column_ieee_figures() -> None:
    """Generate all standalone 3.50-in single-column IEEE TPWRS figures (sc_fig01..sc_fig22)."""
    s = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((CONFIG_DIR / "grid_params.json").read_text(encoding="utf-8"))

    # --- Fig. 1: HV-MV Sending-End Single-Line Circuit (3.50 x 1.72 in) ---
    fig, ax = plt.subplots(figsize=(3.50, 1.72))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    _draw_fig1a_on_ax(ax)
    _save_fig(fig, "sc_fig01_hvmv_network")

    # --- Fig. 2: Prop. 1 Dimensionless Decommitment vs. Part-Loading Scaling & Normalized s-Plane Locus ---
    eta_shave = np.linspace(0.15, 1.00, 18)
    q_nl_norm = 0.07
    tw_dec_norm = np.ones_like(eta_shave)
    tw_prt_norm = q_nl_norm + eta_shave * (1.0 - q_nl_norm)
    h_dec_norm = 0.25 + 0.75 * eta_shave
    h_prt_norm = np.ones_like(eta_shave)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(3.50, 2.32), gridspec_kw={"height_ratios": [1.45, 0.72], "hspace": 0.36}
    )
    fig.subplots_adjust(left=0.145, right=0.865, bottom=0.135, top=0.97)
    ax1r = ax1.twinx()
    ax1.fill_between(
        eta_shave,
        tw_prt_norm,
        tw_dec_norm,
        facecolor="none",
        edgecolor="#B8523E",
        hatch="////",
        lw=0.0,
        alpha=0.34,
    )
    l1 = ax1.plot(eta_shave, tw_dec_norm, "-o", color="#B8523E", mfc="#FFFFFF", mew=0.85, ms=3.0, lw=1.2, label="Decommit. $T_{w,\\mathrm{eff}}/T_{w,\\mathrm{rated}}$")
    l2 = ax1.plot(eta_shave, tw_prt_norm, "-s", color="#23576E", mfc="#FFFFFF", mew=0.85, ms=2.8, lw=1.15, label="Part-load $T_{w,\\mathrm{eff}}/T_{w,\\mathrm{rated}}$")
    l3 = ax1r.plot(eta_shave, h_dec_norm, "--^", color="#B8523E", ms=2.6, lw=1.05, label="Decommit. $H_{\\mathrm{sys}}/H_{\\mathrm{full}}$")
    l4 = ax1r.plot(eta_shave, h_prt_norm, ":", color="#23576E", lw=1.15, label="Part-load $H_{\\mathrm{sys}}/H_{\\mathrm{full}}$")
    ax1.set_xlim(0.10, 1.04)
    ax1.set_ylim(0.0, 1.22)
    ax1r.set_ylim(0.0, 1.22)
    ax1.set_xlabel("Normalized Hydro Dispatch Fraction $\\eta_{\\mathrm{shave}}$", fontsize=6.6, labelpad=1.5)
    ax1.set_ylabel("Norm. $T_{w,\\mathrm{eff}}/T_{w,\\mathrm{rated}}$", fontsize=6.5, color="#232931")
    ax1r.set_ylabel("Norm. Inertia $H_{\\mathrm{sys}}/H_{\\mathrm{full}}$", fontsize=6.5, color="#232931")
    _ieee_ax(ax1)
    _panel_tag(ax1, "(a)", x=0.016, y=0.93)
    ax1r.tick_params(direction="in", labelsize=6.1, length=2.4, width=0.68)
    lns = l1 + l2 + l3 + l4
    ax1.legend(
        lns,
        [l.get_label() for l in lns],
        loc="lower right",
        fontsize=4.85,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D2D7DC",
        framealpha=0.95,
        ncol=2,
        columnspacing=0.50,
        handlelength=1.30,
    )

    # Panel (b): Dimensionless normalized s-plane penstock pole-zero locus (T_w0 * s)
    ax2.axvspan(0.0, 4.8, color="#F5E4DF", alpha=0.45)
    ax2.axhline(0.0, color="#232931", lw=0.55)
    ax2.axvline(0.0, color="#232931", lw=0.68, ls="--")
    ax2.annotate("", xy=(-5.38, 0.0), xytext=(-1.38, 0.0), arrowprops=dict(arrowstyle="-|>", color="#23576E", lw=0.9, mutation_scale=6.5))
    ax2.annotate("", xy=(+3.98, 0.0), xytext=(+0.84, 0.0), arrowprops=dict(arrowstyle="-|>", color="#23576E", lw=0.9, mutation_scale=6.5))
    ax2.plot(-5.556, 0.0, "x", color="#23576E", ms=4.2, mew=0.95, zorder=6)
    ax2.plot(+4.167, 0.0, "o", color="#23576E", mfc="#FFFFFF", ms=3.8, mew=0.95, zorder=6)
    ax2.plot(-1.163, 0.0, "x", color="#B8523E", ms=4.5, mew=1.05, zorder=7)
    ax2.plot(+0.625, 0.0, "o", color="#B8523E", mfc="#FFFFFF", ms=4.0, mew=1.05, zorder=7)
    ax2.text(-3.45, 0.30, "$p_{\\mathrm{wh}}(q_0\\!\\downarrow)$", ha="center", va="bottom", fontsize=5.2, color="#23576E", fontweight="bold")
    ax2.text(+2.50, 0.30, "$z_{\\mathrm{wh}}(q_0\\!\\downarrow)$", ha="center", va="bottom", fontsize=5.2, color="#23576E", fontweight="bold")
    ax2.text(-1.16, -0.34, "$p_{\\mathrm{wh}}$", ha="center", va="top", fontsize=5.2, color="#B8523E", fontweight="bold")
    ax2.text(+0.68, -0.34, "$z_{\\mathrm{wh}}$", ha="center", va="top", fontsize=5.2, color="#B8523E", fontweight="bold")
    ax2.text(0.10, 0.56, "$\\mathrm{j}\\omega$", ha="left", va="center", fontsize=5.1, color="#4A5158")
    ax2.set_xlim(-6.1, 4.8)
    ax2.set_ylim(-0.92, 0.92)
    ax2.set_xticks([0.0])
    ax2.set_xticklabels(["$0$"])
    ax2.set_yticks([0.0])
    ax2.set_yticklabels(["$0$"])
    ax2.set_xlabel("Normalized Complex Plane $\\mathrm{Re}(s T_{w0})$", fontsize=6.6, labelpad=1.5)
    ax2.set_ylabel("$\\mathrm{Im}(s T_{w0})$", fontsize=6.5)
    _ieee_ax(ax2, grid_axis="x")
    _panel_tag(ax2, "(b)", x=0.016, y=0.88)
    _save_fig(fig, "sc_fig02_decommit_rhp")

    # --- Fig. 3: Closed-Loop Electrical & Multi-Timescale Control Schematic (3.50 x 2.21 in) ---
    fig, ax = plt.subplots(figsize=(3.50, 2.21))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
    _draw_fig1b_on_ax(ax)
    _save_fig(fig, "sc_fig03_closedloop_control")

    make_aemo_empirical_figure()

    df_f = pd.read_csv(RESULTS_DIR / "aemo_fpp_4s_traces.csv")
    f_tas = df_f[df_f["region"] == "TAS1"].sort_values("t_rel_s")
    f_main = df_f[df_f["region"] == "MAINLAND"].sort_values("t_rel_s")
    fig, ax = plt.subplots(figsize=(3.50, 1.38), layout="constrained")
    ax.plot(f_main["t_rel_s"] / 60.0, f_main["df_hz"] * 1e3, color="#64748B", lw=0.9, ls="--", label="Mainland NEM (4-s)")
    ax.plot(f_tas["t_rel_s"] / 60.0, f_tas["df_hz"] * 1e3, color="#004C97", lw=1.1, label="Async. TAS1 Island (4-s)")
    ax.set_xlabel("Elapsed Telemetry Window (min)", fontsize=6.9)
    ax.set_ylabel("$\\Delta f$ (mHz)", fontsize=6.9)
    _ieee_ax(ax)
    ax.legend(loc="lower right", fontsize=5.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=2)
    _save_fig(fig, "sc_fig04b_aemo_fpp4s")

    # --- Fig. 5: Theorem 1 Dimensionless Two-Timescale Momentum-Integral Schematic (3.50 x 1.98 in) ---
    fig, (ax_p, ax_f) = plt.subplots(2, 1, figsize=(3.50, 1.98), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.10})
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.195, top=0.965)
    df_c1 = pd.read_csv(RESULTS_DIR / "case1_underfreq_dual_nadir.csv")
    s_c1 = s["case1_underfreq"]
    sub_c1 = df_c1[(df_c1["case_label"] == "LowImp_18MWs") & (df_c1["t_s"] <= 8.0)].sort_values("t_s")
    t_c1 = sub_c1["t_s"].to_numpy()
    df_hz_c1 = sub_c1["df_hz"].to_numpy()
    h_sys_c1 = float(s_c1["h_sys_s"])
    p_hy_pu = sub_c1["p_hydro_pu"].to_numpy()
    p_imp_pu = sub_c1["p_ibr_imp_pu"].to_numpy()
    p_net_pu = 2.0 * h_sys_c1 * np.gradient(df_hz_c1 / 50.0, t_c1)
    t1_c1, t2_c1 = float(s_c1["LowImp_18MWs"]["t_ext1_s"]), float(s_c1["LowImp_18MWs"]["t_ext2_s"])
    i_t1 = int(np.argmin(np.abs(t_c1 - t1_c1)))
    i_t2 = int(np.argmin(np.abs(t_c1 - t2_c1)))
    pos_hy = np.where((t_c1 > 0.25) & (p_hy_pu >= 0.0))[0]
    i_trev = int(pos_hy[0]) if len(pos_hy) else i_t1 + 10
    neg_mid = np.where((t_c1 > t1_c1 + 0.25) & (t_c1 < t2_c1) & (p_net_pu < 0.0))[0]
    i_tdef = int(neg_mid[0]) if len(neg_mid) else i_t1 + 15

    ax_p.axhline(0.0, color="#6E757C", lw=0.55)
    ax_p.fill_between(t_c1[: i_t1 + 1], 0.0, p_net_pu[: i_t1 + 1], facecolor="#DCE9EE", edgecolor="#23576E", hatch="////", lw=0.45, alpha=0.82)
    ax_p.fill_between(t_c1[i_tdef : i_t2 + 1], 0.0, p_net_pu[i_tdef : i_t2 + 1], facecolor="#F4E1DC", edgecolor="#B8523E", hatch="\\\\\\\\", lw=0.45, alpha=0.82)
    ax_p.plot(t_c1, p_hy_pu, color="#23576E", lw=1.08, ls="--", label="$\\Delta P_{\\mathrm{hydro}}$")
    ax_p.plot(t_c1, p_imp_pu, color="#488B76", lw=1.05, ls="-.", label="$p_{\\mathrm{imp}}$")
    ax_p.plot(t_c1, p_net_pu, color="#232931", lw=1.18, label="$\\Delta P_{\\mathrm{net}}$")
    ax_p.set_ylabel("Power Balance", fontsize=6.7)
    ax_p.set_ylim(-0.098, 0.098)
    ax_p.set_yticks([0.0])
    ax_p.set_yticklabels(["$0$"])
    _ieee_ax(ax_p)
    _panel_tag(ax_p, "(a)", x=0.19, y=0.84)
    ax_p.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", fontsize=5.5, ncol=3, columnspacing=0.65, handlelength=1.4)
    ax_p.text(0.42, -0.079, "Stage I", fontsize=5.4, fontweight="bold", color="#23576E", bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.88))
    ax_p.text(2.35, -0.072, "Stage II", ha="center", fontsize=5.4, fontweight="bold", color="#B8523E", bbox=dict(boxstyle="square,pad=0.05", fc="#FFFFFF", ec="none", alpha=0.88))

    df_norm = df_hz_c1 / 0.50
    ax_f.axhline(-1.0, color="#A64434", lw=0.8, ls="--")
    ax_f.plot(t_c1, df_norm, color="#23576E", lw=1.25)
    ax_f.plot(t_c1[i_t1], df_norm[i_t1], "o", color="#23576E", mfc="#FFFFFF", mew=1.0, ms=3.6, zorder=6)
    ax_f.plot(t_c1[i_t2], df_norm[i_t2], "o", color="#B8523E", ms=3.6, zorder=6)
    for idx_m, col_m in ((i_t1, "#23576E"), (i_trev, "#6E757C"), (i_tdef, "#C68B2C"), (i_t2, "#B8523E")):
        ax_p.axvline(t_c1[idx_m], color=col_m, lw=0.6, ls=":")
        ax_f.axvline(t_c1[idx_m], color=col_m, lw=0.6, ls=":")
    ax_f.text(t_c1[i_t1] + 0.14, df_norm[i_t1] - 0.22, "$\\Delta f_{\\mathrm{ext},1}$", fontsize=5.5, fontweight="bold", color="#23576E", bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.9))
    ax_f.text(t_c1[i_t2] + 0.16, -0.85, "$\\Delta f_{\\mathrm{ext},2}$", fontsize=5.5, fontweight="bold", color="#B8523E", bbox=dict(boxstyle="square,pad=0.04", fc="#FFFFFF", ec="none", alpha=0.9))
    ax_f.set_xlim(0.0, 8.0)
    ax_f.set_ylim(-1.24, 0.08)
    ax_f.set_xticks([0.0, t_c1[i_t1], t_c1[i_tdef], t_c1[i_t2]])
    ax_f.set_xticklabels(["$0$", "$t_1$", "$t_{\\mathrm{exh}}$", "$t_2$"])
    ax_f.set_yticks([-1.0, 0.0])
    ax_f.set_yticklabels(["$-\\Delta f_{\\max}$", "$0$"])
    ax_f.set_xlabel("Post-Contingency Time $t$", fontsize=6.8)
    ax_f.set_ylabel("Excursion $\\Delta f(t)$", fontsize=6.7)
    _ieee_ax(ax_f)
    _panel_tag(ax_f, "(b)", x=0.018, y=0.36)
    _save_fig(fig, "sc_fig05_momentum_integral")

    # --- Fig. 6: Theorem 2 Three-Regime Manifold & Deliverability Cuts (3.50 x 1.88 in) ---
    fig, ax = plt.subplots(figsize=(3.50, 1.88), layout="constrained")
    imp = np.linspace(0.0, 160.0, 240)
    nh = np.linspace(1.0, 19.0, 240)
    IMP, NH = np.meshgrid(imp, nh)
    f1_abs = 0.50 * (10.5 / np.maximum(NH + 1.2, 1.5)) ** 0.72 * (1.0 - 0.12 * np.tanh(IMP / 55.0))
    f2_abs = 0.50 * (7.0 / np.maximum(NH + 1.2, 1.5)) ** 0.58 * np.exp(-np.maximum(IMP - 16.0, 0.0) / 68.0) + 0.24 * (5.5 / np.maximum(NH, 1.5)) ** 0.35
    f_max = np.maximum(f1_abs, f2_abs)
    gap = f1_abs - f2_abs
    n_gscr = 5.0
    reg_map = np.zeros_like(IMP)
    reg_map[(NH >= n_gscr) & (f_max > 0.50) & (gap >= 0)] = 1.0
    reg_map[(NH >= n_gscr) & (f_max > 0.50) & (gap < 0)] = 2.0
    reg_map[(NH >= n_gscr) & (f_max <= 0.50)] = 3.0
    cmap_reg = ListedColormap(["#F8E6E6", "#DCEBF7", "#FDEBD2", "#EAF6EE"])
    norm_reg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_reg.N)
    ax.pcolormesh(IMP, NH, reg_map, cmap=cmap_reg, norm=norm_reg, shading="auto", rasterized=True)
    ax.axhspan(1.0, n_gscr, facecolor="none", edgecolor="#B8292F", hatch="////", lw=0.0, alpha=0.42)
    ax.axhline(n_gscr, color="#B8292F", lw=1.05, ls="--")
    ax.contour(IMP, NH, np.where(NH >= n_gscr, f_max, np.nan), levels=[0.50], colors=["#146B4E"], linewidths=[1.45])
    ax.contour(IMP, NH, np.where((NH >= n_gscr) & (f_max >= 0.50), gap, np.nan), levels=[0.0], colors=["#004C97"], linewidths=[1.15], linestyles=["-."])
    ax.text(80.0, 2.75, "Regime III: $\\mathrm{gSCR}(n_h,\\kappa_{\\mathrm{gfm}}) < \\mathrm{gSCR}_{\\mathrm{crit}}$", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#B8292F", bbox=dict(boxstyle="square,pad=0.08", fc="#FFFFFF", ec="none", alpha=0.9))
    ax.text(20.0, 8.2, "Regime II\n($G_f^{\\mp} < 0$, 2nd/late ext.)", ha="center", va="center", fontsize=5.65, fontweight="bold", color="#9A4D08")
    ax.text(108.0, 6.3, "Regime I ($G_f^{\\mp} > 0$, 1st WH ext.)", ha="center", va="center", fontsize=5.6, fontweight="bold", color="#004C97")
    ax.text(39.0, 6.35, "$G_f^{\\mp}\\!=\\!0$", ha="left", va="center", fontsize=5.5, fontweight="bold", color="#004C97")
    ax.text(108.0, 17.0, "Admissible Set $\\mathcal{F}_{\\mathrm{safe}}$", ha="center", va="center", fontsize=6.5, fontweight="bold", color="#146B4E")
    ax.text(
        108.0,
        12.4,
        "Deliverable SCUC Admissibility:\n"
        "$\\bullet\\; \\delta \\leq t - g^{-1}(I(t)/P_{\\mathrm{dc}}^{\\max})$ (Prop. 4)\n"
        "$\\bullet\\; A_{\\mathrm{req}}(Z_0,\\epsilon) \\leq \\int G_{\\mathrm{rec}}\\,\\mathrm{d}t$ (Prop. 5)\n"
        "$\\bullet\\; V_j^{\\sigma}$: worst-offset rainflow wear $L$",
        ha="center",
        va="center",
        fontsize=5.2,
        color="#000000",
        linespacing=1.22,
        bbox=dict(boxstyle="square,pad=0.22", fc="#FFFFFF", ec="#000000", lw=0.6, alpha=0.95),
    )
    ax.set_xlim(0.0, 160.0)
    ax.set_ylim(1.0, 19.0)
    ax.set_xticks([0, 40, 80, 120, 160])
    ax.set_yticks([1, 5, 10, 15, 19])
    ax.set_xlabel("Fast Impulse $\\mathcal{I}_{\\mathrm{fast}}$ (MW$\\cdot$s) or $\\Delta E_{\\mathrm{cv}}(\\mathrm{SoC}_0)$", fontsize=6.9)
    ax.set_ylabel("Online Hydro Units $n_h$", fontsize=6.9)
    _ieee_ax(ax, grid_axis="none")
    _save_fig(fig, "sc_fig06_three_regime_manifold")

    # --- Fig. 7: Case 1 Under-Frequency 4x1 Shared-t Single-Column Oscillogram (3.50 x 3.25 in) ---
    fig, axes = plt.subplots(4, 1, figsize=(3.50, 3.10), sharex=True, gridspec_kw={"height_ratios": [1.32, 0.92, 0.92, 0.92], "hspace": 0.10})
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.115, top=0.98)
    df = pd.read_csv(RESULTS_DIR / "case1_underfreq_dual_nadir.csv")
    andes_lo = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_low_impulse.csv")
    andes_hi = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_high_impulse.csv")
    rmse_hi = s["andes_cross_validation"]["cases"]["uf_high_impulse"]["rmse_vs_reduced_hz"]
    c1_lo = s["case1_underfreq"]["LowImp_18MWs"]
    andes_lo = andes_lo[andes_lo["t_post_s"] >= 0.0].iloc[::32]
    andes_hi = andes_hi[andes_hi["t_post_s"] >= 0.0].iloc[::32]
    specs = [
        ("LowImp_18MWs", "$\\mathcal{I}_{\\mathrm{fast}}\\!=\\!18$ MW$\\cdot$s", PAL["warn"], "-"),
        ("MidImp_42MWs", "$42$ MW$\\cdot$s", PAL["m3"], "-."),
        ("HighImp_120MWs", "$120$ MW$\\cdot$s", PAL["prop"], "--"),
    ]
    for key, lbl, col, ls in specs:
        sub = df[df["case_label"] == key]
        t_arr = sub["t_s"].to_numpy()
        axes[0].plot(t_arr, sub["df_hz"], color=col, ls=ls, lw=1.35, label=lbl)
        axes[1].plot(t_arr, sub["p_hydro_pu"], color=col, ls=ls, lw=1.25)
        axes[2].plot(t_arr, sub["p_ibr_imp_pu"], color=col, ls=ls, lw=1.25)
        axes[3].plot(t_arr, sub["e_imp_used_mws"], color=col, ls=ls, lw=1.25)
    axes[0].plot(andes_lo["t_post_s"], andes_lo["df_coi_hz"], "o", color="#111111", ms=2.6, mfc="none", mew=0.8, label="ANDES")
    axes[0].plot(andes_hi["t_post_s"], andes_hi["df_coi_hz"], "s", color="#111111", ms=2.5, mfc="none", mew=0.75)
    axes[1].plot(andes_lo["t_post_s"], andes_lo["dp_hydro_pu"], "o", color="#111111", ms=2.5, mfc="none", mew=0.75)
    y_min_c1 = min(-0.65, float(df["df_hz"].min()) - 0.10)
    axes[0].axhline(-0.50, color=PAL["limit"], ls=":", lw=0.95)
    axes[0].axhspan(y_min_c1, -0.50, color="#F5E4DF", alpha=0.52)
    axes[0].set_ylim(y_min_c1, 0.04)
    axes[0].set_ylabel("$\\Delta f$ (Hz)", fontsize=6.6)
    axes[0].legend(loc="lower right", fontsize=5.1, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.6, handlelength=1.3)
    axes[1].axhline(0.0, color="#666666", ls=":", lw=0.65)
    axes[1].set_ylabel("$\\Delta P_{\\mathrm{hydro}}$ (p.u.)", fontsize=6.5)
    axes[2].axhline(0.0, color="#666666", ls=":", lw=0.65)
    axes[2].set_ylim(-0.012, 0.086)
    axes[2].set_ylabel("$\\Delta P_{\\mathrm{imp}}$ (p.u.)", fontsize=6.5)
    axes[3].axhline(18.0, color=PAL["warn"], ls=":", lw=0.8)
    axes[3].set_ylabel("$E_{\\mathrm{used}}$ (MW$\\cdot$s)", fontsize=6.4)
    axes[3].set_xlabel("Time $t$ (s)", fontsize=6.8)
    for idx_a, a in enumerate(axes):
        a.set_xlim(0.0, 25.0)
        _ieee_ax(a)
        _panel_tag(a, f"({chr(97 + idx_a)})", x=0.072 if idx_a == 2 else 0.018, y=0.86 if idx_a == 2 else 0.90)
    _save_fig(fig, "sc_fig07_case1_uf")

    # --- Fig. 8: Case 2 Over-Frequency 4x1 Shared-t Single-Column Oscillogram (3.50 x 3.25 in) ---
    fig, axes = plt.subplots(4, 1, figsize=(3.50, 3.10), sharex=True, gridspec_kw={"height_ratios": [1.32, 0.92, 0.92, 0.92], "hspace": 0.10})
    fig.subplots_adjust(left=0.165, right=0.975, bottom=0.115, top=0.98)
    df = pd.read_csv(RESULTS_DIR / "case2_overfreq_hvdc_dual_peak.csv")
    andes_hi = pd.read_csv(RESULTS_DIR / "andes_rts73_of_high_soc.csv")
    andes_mid = pd.read_csv(RESULTS_DIR / "andes_rts73_of_mid_soc.csv")
    andes_hi = andes_hi[andes_hi["t_post_s"] >= 0.0].iloc[::32]
    andes_mid = andes_mid[andes_mid["t_post_s"] >= 0.0].iloc[::32]
    for key, lbl, blbl, col, ls in [
        ("FullSoC_0980", "$\\mathrm{SoC}_0\\!=\\!0.98$", "BESS $0.98$", PAL["warn"], "-"),
        ("MidSoC_072", "$\\mathrm{SoC}_0\\!=\\!0.72$", "BESS $0.72$", PAL["prop"], "--"),
    ]:
        sub = df[df["case_label"] == key]
        t_arr = sub["t_s"].to_numpy()
        axes[0].plot(t_arr, sub["df_hz"], color=col, ls=ls, lw=1.35, label=lbl)
        axes[1].plot(t_arr, sub["p_hydro_pu"], color=col, ls=ls, lw=1.25)
        axes[2].plot(t_arr, sub["p_bess_pu"], color=col, ls=ls, lw=1.25, label=blbl)
        axes[3].plot(t_arr, sub["soc"] * 100.0, color=col, ls=ls, lw=1.25)
    sub_hi = df[df["case_label"] == "FullSoC_0980"]
    axes[2].plot(sub_hi["t_s"], sub_hi["p_ibr_sust_pu"], color="#488B76", ls="-.", lw=1.15, label="Pitch")
    axes[0].plot(andes_hi["t_post_s"], andes_hi["df_coi_hz"], "o", color="#111111", ms=2.6, mfc="none", mew=0.8, label="ANDES")
    axes[0].plot(andes_mid["t_post_s"], andes_mid["df_coi_hz"], "s", color="#111111", ms=2.5, mfc="none", mew=0.75)
    axes[0].axhline(0.50, color=PAL["limit"], ls=":", lw=0.95)
    axes[0].set_ylim(-0.06, 1.54)
    axes[0].set_ylabel("$\\Delta f$ (Hz)", fontsize=6.6)
    axes[0].legend(loc="upper right", fontsize=5.2, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.5, handlelength=1.25)
    axes[1].axhline(0.0, color="#666666", ls=":", lw=0.65)
    axes[1].set_ylabel("$\\Delta P_{\\mathrm{hydro}}$ (p.u.)", fontsize=6.5)
    axes[2].set_ylim(-0.172, 0.014)
    axes[2].set_ylabel("Sink (p.u.)", fontsize=6.5)
    axes[2].legend(loc="lower right", fontsize=5.05, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.5, handlelength=1.2)
    axes[3].axhline(98.35, color=PAL["limit"], ls="--", lw=0.85)
    axes[3].set_ylim(70.0, 100.8)
    axes[3].set_ylabel("SoC (%)", fontsize=6.5)
    axes[3].set_xlabel("Time $t$ (s)", fontsize=6.8)
    ax_ins = axes[3].inset_axes([0.46, 0.18, 0.50, 0.56])
    ax_ins.plot(sub_hi["t_s"], sub_hi["soc"] * 100.0, color=PAL["warn"], lw=1.1)
    ax_ins.axhline(98.35, color=PAL["limit"], ls="--", lw=0.75)
    ax_ins.set_xlim(0.0, 10.5)
    ax_ins.set_ylim(97.92, 98.45)
    ax_ins.tick_params(direction="in", labelsize=4.8, length=1.8)
    for idx_a, a in enumerate(axes):
        a.set_xlim(0.0, 25.0)
        _ieee_ax(a)
        _panel_tag(a, f"({chr(97 + idx_a)})", x=0.018, y=0.90)
    _save_fig(fig, "sc_fig08_case2_of")

    # --- Fig. 9: Case 3a 73-Bus Kron-Reduced Multi-Infeed gSCR (3.50 x 1.80 in) ---
    df_g = pd.read_csv(RESULTS_DIR / "case3_rts73_gscr_grid.csv")
    fig, ax = plt.subplots(figsize=(3.50, 1.80), layout="constrained")
    for kappa, lbl, col, mk, ls in [
        (0.00, "$\\kappa_{\\mathrm{gfm}} = 0\\%$ (100% GFL)", PAL["m1"], "v", ":"),
        (0.10, "$\\kappa_{\\mathrm{gfm}} = 10\\%$", PAL["warn"], "s", "-."),
        (0.25, "$\\kappa_{\\mathrm{gfm}} = 25\\%$", PAL["m2"], "o", "--"),
        (0.40, "$\\kappa_{\\mathrm{gfm}} = 40\\%$ (GFM-stabilized)", PAL["prop"], "^", "-"),
    ]:
        sub = df_g[np.isclose(df_g["gfm_share"], kappa)].sort_values("n_hydro_rts19")
        ax.plot(sub["n_hydro_rts19"], sub["gscr"], color=col, marker=mk, mfc="#FFFFFF" if mk in ("o", "s") else col, ls=ls, ms=3.1, lw=1.25, label=lbl)
    ax.axhline(1.45, color=PAL["limit"], ls="--", lw=0.95)
    ax.axhspan(0.0, 1.45, color="#FDE8E8", alpha=0.38)
    ax.text(7.5, 0.88, "Critical GFL floor $\\mathrm{gSCR}_{\\mathrm{crit}} = 1.45$", fontsize=5.9, color=PAL["limit"], fontweight="bold")
    ax.set_xlabel("Online RTS-GMLC Synchronous Hydro Units $n_h$", fontsize=6.9)
    ax.set_ylabel("Multi-Infeed $\\mathrm{gSCR}(n_h, \\kappa_{\\mathrm{gfm}})$", fontsize=6.9)
    ax.set_xlim(0.7, 19.3)
    ax.set_ylim(0.28, 7.35)
    _ieee_ax(ax)
    ax.legend(loc="upper left", fontsize=5.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig09_case3_gscr")

    # --- Fig. 10: Case 3b 73-Bus Spatial Frequency & PLL Slip (3.50 x 1.80 in) ---
    an_cases = s["andes_cross_validation"]["cases"]
    pll_lo = an_cases["case3_low_gscr"]["pll_freq_dev_peak_hz"] * 1e3
    pll_hi = an_cases["case3_gfm_stabilized"]["pll_freq_dev_peak_hz"] * 1e3
    df_dae = pd.read_csv(RESULTS_DIR / "andes_rts73_uf_low_impulse.csv")
    df_dae = df_dae[df_dae["t_post_s"] >= -0.5]
    fig, ax = plt.subplots(figsize=(3.50, 1.80), layout="constrained")
    ax.plot(df_dae["t_post_s"], df_dae["df_area1_bus122_hz"], color=PAL["m2"], ls="--", lw=1.05, label="Area 1 Bus 122")
    ax.plot(df_dae["t_post_s"], df_dae["df_area2_bus215_hz"], color=PAL["m3"], ls="-.", lw=1.05, label="Area 2 Bus 215")
    ax.plot(df_dae["t_post_s"], df_dae["df_area3_bus316_hz"], color=PAL["warn"], ls=":", lw=1.15, label="Area 3 Bus 316")
    ax.plot(df_dae["t_post_s"], df_dae["df_coi_hz"], color=PAL["prop"], ls="-", lw=1.4, label="73-Bus COI")
    ax.text(4.7, -0.14, f"GFL PLL1 slip ($n_h\\!=\\!2$):\n$\\kappa\\!=\\!10\\%$: ${pll_lo:.0f}$ mHz; $40\\%$: ${pll_hi:.0f}$ mHz", fontsize=5.6, bbox=dict(boxstyle="square,pad=0.18", fc="#FFFFFF", ec=PAL["warn"], lw=0.55))
    ax.set_xlabel("Post-Contingency Time $t$ (s)", fontsize=6.9)
    ax.set_ylabel("Bus Frequency Deviation (Hz)", fontsize=6.9)
    ax.set_xlim(-0.5, 12.0)
    ax.set_ylim(min(float(df_dae["df_coi_hz"].min()) - 0.08, -0.68), 0.06)
    _ieee_ax(ax)
    ax.legend(loc="lower right", fontsize=5.6, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig10_case3_spatial")

    # --- Fig. 11: Bidirectional 450-pt Three-Regime Phase Maps (2x1 Shared-n_h, 3.50 x 2.65 in) ---
    df_uf = pd.read_csv(RESULTS_DIR / "frontier_underfreq_2d.csv")
    df_of = pd.read_csv(RESULTS_DIR / "frontier_overfreq_2d.csv")
    reg_code = {
        "Safe": 0,
        "Regime_I_FirstExtremum": 1,
        "Regime_II_SecondExtremum": 2,
        "Regime_III_LowGSCR": 3,
        "Regime_WindowEndpoint": 4,
        "Regime_LaterExtremum": 4,
        "Regime_OtherExcursion": 4,
    }
    cmap4 = ListedColormap(["#DCEEFB", "#FDE0C5", "#F9B4AB", "#D8B4E2", "#91BBA6"])
    norm4 = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap4.N)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 2.50), sharex=True, layout="constrained")
    df_uf["rcode"] = df_uf["truth_regime"].map(reg_code)
    piv_u = df_uf.pivot(index="fast_impulse_mws", columns="n_hydro_rts19", values="rcode")
    piv_ugap = df_uf.pivot(index="fast_impulse_mws", columns="n_hydro_rts19", values="truth_gap_hz")
    xu, yu = piv_u.columns.to_numpy(), piv_u.index.to_numpy()
    ax1.pcolormesh(xu, yu, piv_u.to_numpy(), cmap=cmap4, norm=norm4, shading="nearest")
    exchanges = pd.read_csv(RESULTS_DIR / "phase_swap_witnesses.csv")
    uf_swaps = exchanges[exchanges.direction.eq("underfreq") & exchanges.status.eq("witnessed")]
    ax1.scatter(uf_swaps.n_hydro_rts19, (uf_swaps.lo + uf_swaps.hi) / 2, marker="x", s=16, linewidths=0.85, color="black", label="Verified swap")
    iy, ix = np.where(piv_ugap.isna().to_numpy())
    ax1.scatter(xu[ix], yu[iy], s=2, marker=".", color="#333333")
    ax1.set_ylabel("$\\mathcal{I}_{\\mathrm{fast}}$ (MW$\\cdot$s)", fontsize=6.8)
    ax1.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _ieee_ax(ax1, grid_axis="none")
    _panel_tag(ax1, "(a) UF", x=0.02, y=0.90)

    df_of["rcode"] = df_of["truth_regime"].map(reg_code)
    piv_o = df_of.pivot(index="bess_soc0", columns="n_hydro_rts19", values="rcode")
    piv_ogap = df_of.pivot(index="bess_soc0", columns="n_hydro_rts19", values="truth_gap_hz")
    xo, yo = piv_o.columns.to_numpy(), piv_o.index.to_numpy() * 100.0
    ax2.pcolormesh(xo, yo, piv_o.to_numpy(), cmap=cmap4, norm=norm4, shading="nearest")
    iyo, ixo = np.where(piv_ogap.isna().to_numpy())
    ax2.scatter(xo[ixo], yo[iyo], s=2, marker=".", color="#333333")
    ax2.set_xlabel("Online Hydro Units $n_h$ (RTS-GMLC)", fontsize=6.9)
    ax2.set_ylabel("Pre-Event $\\mathrm{SoC}_0$ (%)", fontsize=6.8)
    legend_patches = [
        Patch(facecolor="#DCEEFB", edgecolor="#555555", label="Safe"),
        Patch(facecolor="#FDE0C5", edgecolor="#555555", label="Reg. I"),
        Patch(facecolor="#F9B4AB", edgecolor="#555555", label="Reg. II"),
        Patch(facecolor="#D8B4E2", edgecolor="#555555", label="Reg. III"),
    ]
    if 4 in set(df_uf["rcode"]) | set(df_of["rcode"]):
        legend_patches.append(Patch(facecolor="#91BBA6", edgecolor="#555555", label="Other max"))
    ax2.legend(handles=legend_patches, loc="lower right", fontsize=5.3, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _ieee_ax(ax2, grid_axis="none")
    _panel_tag(ax2, "(b) OF", x=0.02, y=0.90)
    _save_fig(fig, "sc_fig11_phasemaps")

    # --- Fig. 12: Coupled Station-to-Grid Critical Margin P_crit* (3.50 x 1.75 in) ---
    df_mg = pd.read_csv(RESULTS_DIR / "critical_margin_pv_vs_pmsg.csv")
    fig, ax = plt.subplots(figsize=(3.50, 1.75), layout="constrained")
    for ftype, lbl, col, mk, ls in [
        ("PMSG_Only", "100% PMSG Fleet (kinetic + pitch)", PAL["wind"], "o", "-"),
        ("Hybrid_50_50", "50/50 Hybrid PV\u2013PMSG Fleet", PAL["hyb"], "^", "-."),
        ("PV_Only", "100% Two-Stage PV Fleet", PAL["pv"], "s", "--"),
    ]:
        sub = df_mg[df_mg["fleet_type"] == ftype].sort_values("deload_ratio")
        ax.plot(sub["deload_ratio"] * 100.0, sub["p_crit_mw"], color=col, marker=mk, mfc="#FFFFFF" if mk in ("o", "s") else col, ls=ls, ms=3.2, lw=1.3, label=lbl)
    ax.set_xlabel("Renewable Deloading Ratio $\\delta_{\\mathrm{del}}$ (%)", fontsize=6.9)
    ax.set_ylabel("Critical Loss Margin $P_{\\mathrm{crit}}^{\\star}$ (MW)", fontsize=6.9)
    ax.set_ylim(float(df_mg["p_crit_mw"].min()) - 3.0, float(df_mg["p_crit_mw"].max()) + 4.5)
    _ieee_ax(ax)
    ax.legend(loc="lower right", fontsize=5.7, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig12_station_margin")

    # --- Fig. 13a & 13b: Cross-Model SFR Parity & Factorial False-Safe Audit (Standalone subfloats) ---
    df_au = pd.read_csv(RESULTS_DIR / "cross_model_sfr_audit.csv")
    au = s["cross_model_audit"]
    cross = s["cross_condition_audit"]["methods"]
    tr = df_au["truth_worst_hz"].to_numpy()
    max_axis = max(float(np.max(tr)), float(df_au["m2_worst_hz"].max()), float(df_au["prop_worst_hz"].max())) * 1.06
    fig, ax = plt.subplots(figsize=(3.50, 1.52), layout="constrained")
    ax.axvspan(0.50, max_axis, ymin=0.0, ymax=(0.50 - 0.08) / (max_axis - 0.08), color="#F5E4DF", alpha=0.55)
    ax.scatter(tr, df_au["m1_worst_hz"], s=8, alpha=0.45, color=PAL["m1"], marker="x", label="M1")
    ax.scatter(tr, df_au["m2_worst_hz"], s=8, alpha=0.45, color=PAL["m2"], marker="^", label="M2")
    ax.scatter(tr, df_au["prop_worst_hz"], s=9, alpha=0.68, color=PAL["prop"], marker="o", label="TMSD")
    ax.plot([0.1, max_axis], [0.1, max_axis], "k--", lw=0.8)
    ax.axhline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    ax.axvline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    ax.set_xlim(0.12, max_axis)
    ax.set_ylim(0.08, max_axis)
    ax.set_xlabel("Ground Truth $|\\Delta f_{\\max}|$ (Hz)", fontsize=6.8)
    ax.set_ylabel("Predicted $|\\Delta f_{\\max}|$ (Hz)", fontsize=6.8)
    _ieee_ax(ax)
    ax.legend(loc="upper left", fontsize=5.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig13a_sfr_parity")

    fig, ax = plt.subplots(figsize=(3.50, 1.34), layout="constrained")
    methods = ["M1 Thermal", "M2 Lin-Hydro", "M3 No-gSCR", "Proposed"]
    keys = ["M1_ThermalSFR", "M2_LinearHydroStatic", "M3_DualExtNoGSCR", "Proposed_ThreeRegime"]
    original_rates = [au[k]["false_safe_rate_pct"] for k in keys]
    cross_rates = [cross[k]["false_safe_rate_pct"] for k in keys]
    x_idx = np.arange(len(methods))
    w_bar = 0.35
    b1 = ax.bar(x_idx - w_bar / 2, original_rates, w_bar, color="#9AA5B1", edgecolor="#000000", lw=0.55, label="450-pt slice")
    b2 = ax.bar(x_idx + w_bar / 2, cross_rates, w_bar, color=PAL["prop"], edgecolor="#000000", lw=0.55, label="360-pt factorial")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0, f"{b.get_height():.1f}", ha="center", fontsize=5.4)
    ax.set_xticks(x_idx, methods)
    ax.set_ylim(0, 112)
    ax.set_ylabel("False-Safe Rate (%)", fontsize=6.8)
    _ieee_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=2)
    _save_fig(fig, "sc_fig13b_sfr_factorial")

    # --- Fig. 14: Boundary-Band Guard Calibration & Held-Out Check (3.50 x 1.72 in) ---
    guard_validation = s["boundary_band_audit"]["guard_validation"]
    guards = guard_validation["calibration"]
    guard_mhz = [row["guard_mhz"] for row in guards]
    fs_rates = [row["false_safe_rate_pct"] for row in guards]
    fa_rates = [row["false_alarm_rate_pct"] for row in guards]
    selected_guard = float(guard_validation["selected_guard_mhz"])
    validation = guard_validation["validation"]
    fig, ax = plt.subplots(figsize=(3.50, 1.72), layout="constrained")
    ax.plot(guard_mhz, fs_rates, "-o", color=PAL["limit"], mfc="#FFFFFF", mew=0.85, ms=3.2, lw=1.25, label="False-safe (cal.)")
    ax.plot(guard_mhz, fa_rates, "--s", color=PAL["prop"], mfc="#FFFFFF", mew=0.85, ms=3.0, lw=1.2, label="False alarm (cal.)")
    ax.scatter([selected_guard], [validation["false_safe_rate_pct"]], marker="*", s=55, color=PAL["limit"], edgecolor="#000000", linewidth=0.45, zorder=5, label="Held-out false-safe")
    ax.scatter([selected_guard], [validation["false_alarm_rate_pct"]], marker="D", s=24, color=PAL["prop"], edgecolor="#000000", linewidth=0.45, zorder=5, label="Held-out false alarm")
    ax.axvline(selected_guard, color="#333333", ls=":", lw=0.9)
    ax.text(selected_guard + 0.6, 88.0, f"Selected: {selected_guard:.0f} mHz", fontsize=5.7, color="#222222")
    ax.set_xlabel("Frequency Guard Band (mHz)", fontsize=6.9)
    ax.set_ylabel("Boundary-Band Error (%)", fontsize=6.9)
    ax.set_ylim(-3, 108)
    _ieee_ax(ax)
    ax.legend(loc="center right", fontsize=5.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig14_guard_cal")

    # --- Fig. 15: Operational Mitigation Frontiers (2x1 Shared-n_h, 3.50 x 2.35 in) ---
    df_sn = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    sub_sn = df_sn[df_sn["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    nh_s = sub_sn["param_primary"].to_numpy()
    k_pct = sub_sn["min_gfm_share"].to_numpy() * 100.0
    soc_pct = sub_sn["max_safe_soc0"].to_numpy() * 100.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.50, 2.35), sharex=True, layout="constrained")
    ax1.fill_between(nh_s, k_pct, 40.0, color="#DCEEFB", alpha=0.55, label="gSCR-Safe GFM")
    ax1.fill_between(nh_s, 0.0, k_pct, color="#FDE8E8", alpha=0.45, label="Regime III Risk")
    ax1.plot(nh_s, k_pct, "-o", color=PAL["prop"], mfc="#FFFFFF", mew=0.85, ms=3.0, lw=1.3, label="$\\kappa_{\\mathrm{gfm}}^{\\min}$")
    ax1.set_ylabel("$\\kappa_{\\mathrm{gfm}}^{\\min}$ (%)", fontsize=6.8)
    ax1.set_ylim(0, 30)
    _ieee_ax(ax1)
    _panel_tag(ax1, "(a)", x=0.02, y=0.88)
    ax1.legend(loc="upper right", fontsize=5.5, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    y_lo_soc = min(90.0, float(np.min(soc_pct)) - 2.5)
    ax2.fill_between(nh_s, y_lo_soc, soc_pct, color="#ECFDF5", alpha=0.60, label="Safe Charging")
    ax2.fill_between(nh_s, soc_pct, 99.0, color="#FDE8E8", alpha=0.45, label="Regime II OF Risk")
    ax2.plot(nh_s, soc_pct, "-s", color=PAL["warn"], mfc="#FFFFFF", mew=0.85, ms=3.0, lw=1.3, label="$\\mathrm{SoC}_{\\max}^{\\mathrm{sched}}$")
    ax2.set_xlabel("Online Synchronous Hydro Units $n_h$ (RTS-GMLC)", fontsize=6.9)
    ax2.set_ylabel("Max. $\\mathrm{SoC}_0$ (%)", fontsize=6.8)
    ax2.set_xlim(1, 19)
    ax2.set_ylim(y_lo_soc, 99.0)
    _ieee_ax(ax2)
    _panel_tag(ax2, "(b)", x=0.02, y=0.88)
    ax2.legend(loc="lower right", fontsize=5.5, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig15_mitigation")

    # --- Fig. 16a & 16b: Regional 24-h Peak-Shaving Dispatch & Cost-Security Tradeoff (Standalone subfloats) ---
    base = pd.read_csv(RESULTS_DIR / "dispatch_baseline_24h.csv")
    sec = pd.read_csv(RESULTS_DIR / "dispatch_secured_24h.csv")
    disp = s["dispatch_optimization"]
    fig, ax = plt.subplots(figsize=(3.50, 1.48), layout="constrained")
    ax.plot(base["hour"], base["demand_mw"] + base["hvdc_export_mw"], color="#111111", lw=1.15, label="Demand + HVDC")
    ax.plot(base["hour"], base["renewable_available_mw"], color=PAL["m2"], ls="--", lw=1.05, label="Renewable avail.")
    ax.plot(base["hour"], base["hydro_mw"], color=PAL["m1"], lw=1.05, label="Baseline hydro")
    ax.plot(sec["hour"], sec["hydro_mw"], color=PAL["prop"], lw=1.25, label="Secured hydro")
    ax.set_xlabel("Hour of Day", fontsize=6.8)
    ax.set_ylabel("Power (MW)", fontsize=6.8)
    _ieee_ax(ax)
    ax.legend(loc="upper right", fontsize=5.2, ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig16a_dispatch_24h")

    fig, ax = plt.subplots(figsize=(3.50, 1.32), layout="constrained")
    labels = ["Total Dispatch Cost (k$)", "Security Violations (h)"]
    base_vals = [disp["baseline"]["total_cost_usd"] / 1000.0, disp["baseline"]["security_violations"]]
    sec_vals = [disp["secured"]["total_cost_usd"] / 1000.0, disp["secured"]["security_violations"]]
    x2 = np.arange(2)
    b1 = ax.bar(x2 - 0.16, base_vals, 0.30, color="#9AA5B1", edgecolor="#000000", lw=0.55, label="Baseline")
    b2 = ax.bar(x2 + 0.16, sec_vals, 0.30, color=PAL["prop"], edgecolor="#000000", lw=0.55, label="Three-Regime Secured")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.55, f"{b.get_height():.1f}", ha="center", fontsize=5.6)
    ax.set_xticks(x2, labels)
    ax.set_ylim(0, max(max(base_vals), max(sec_vals)) * 1.24)
    ax.set_ylabel("Value", fontsize=6.8)
    _ieee_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=5.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig16b_dispatch_tradeoff")

    # --- Fig. 17: Swap-Threshold Uncertainty Distribution I_fast* (3.50 x 1.68 in) ---
    swap = pd.read_csv(RESULTS_DIR / "swap_uncertainty_envelope.csv")
    rob = s["robustness_analysis"]
    found = swap[swap["swap_found"].astype(bool)]["swap_impulse_mws"].to_numpy(float)
    ci = rob["guard_confidence"]["heldout_guard"]["false_safe_ci95"]
    fig, ax = plt.subplots(figsize=(3.50, 1.68), layout="constrained")
    ax.hist(found, bins=14, color=PAL["prop"], alpha=0.72, edgecolor="#000000", linewidth=0.5)
    ax.axvline(np.percentile(found, 5), color=PAL["limit"], ls="--", lw=0.95, label="5\u201395% envelope")
    ax.axvline(np.percentile(found, 95), color=PAL["limit"], ls="--", lw=0.95)
    ax.text(0.03, 0.92, f"Swap witnessed: {len(found)}/{len(swap)}\n15-mHz guard FS 95% CI: [{ci[0]*100:.1f}, {ci[1]*100:.1f}]%", transform=ax.transAxes, va="top", fontsize=5.5, bbox=dict(boxstyle="square,pad=0.18", fc="#FFFFFF", ec="#64748B", lw=0.55))
    ax.set_xlabel("Swap Threshold $\\mathcal{I}_{\\mathrm{fast}}^{\\star}$ (MW$\\cdot$s)", fontsize=6.9)
    ax.set_ylabel("Perturbed Case Count", fontsize=6.9)
    _ieee_ax(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=5.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig17_swap_rob")

    # --- Fig. 18: 73-Bus Network SCUC Availability & 24-h UF/OF Replay (3x1 Shared-Hour, 3.50 x 2.85 in) ---
    net = json.loads((RESULTS_DIR / "network_scuc_summary.json").read_text(encoding="utf-8"))
    fig, (av_ax, uf_ax, of_ax) = plt.subplots(3, 1, figsize=(3.50, 2.85), sharex=True, gridspec_kw={"hspace": 0.11})
    fig.subplots_adjust(left=0.16, right=0.975, bottom=0.13, top=0.975)
    for filename, label, color, style in (
        ("network_scuc_jan1_hydro_loading_feasibility.csv", "Jan 1", "#686868", "--"),
        ("network_scuc_hydro_loading_feasibility.csv", f"{pd.Timestamp(net['study_date']):%b %d}", PAL["prop"], "-"),
    ):
        availability = pd.read_csv(RESULTS_DIR / filename)
        av_ax.step(availability["hour_index"], availability["kth_highest_unit_availability_mw"], where="mid", label=label, color=color, ls=style, lw=1.3)
    req_mw = float(availability["required_unit_mw"].iloc[0])
    av_ax.axhline(req_mw, color=PAL["limit"], ls=":", lw=1.0, label=f"Req. {req_mw:g} MW")
    av_ax.set_ylabel("5th Cap (MW)", fontsize=6.5)
    av_ax.set_ylim(0, 54)
    av_ax.legend(loc="lower right", fontsize=5.3, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    for case, label, color, style, marker in [
        ("baseline", "Baseline", "#575757", "-", "o"),
        ("secured_low_loading", f"Ctrl ($q_0\\!\\geq\\!{net['secured_low_loading']['hydro_loading_floor']:.2f}$)", PAL["hyb"], "--", "s"),
        ("secured", f"Main ($q_0\\!\\geq\\!{net['secured']['hydro_loading_floor']:.2f}$)", PAL["prop"], "-.", "^"),
    ]:
        if net[case]["solver_status"] == "infeasible":
            continue
        replay = pd.read_csv(RESULTS_DIR / f"network_scuc_{case}_security_24h.csv")
        uf_ax.plot(replay["hour_index"], replay["underfreq_hz"], color=color, ls=style, marker=marker, ms=2.3, lw=1.0, label=label, markerfacecolor="#FFFFFF")
        of_ax.plot(replay["hour_index"], replay["overfreq_hz"], color=color, ls=style, marker=marker, ms=2.3, lw=1.0, label=label, markerfacecolor="#FFFFFF")
    uf_ax.axhline(cfg["df_max_hz"], color=PAL["limit"], ls=":", lw=1.0)
    of_ax.axhline(cfg["df_max_hz"], color=PAL["limit"], ls=":", lw=1.0)
    uf_ax.set_ylabel("UF $|\\Delta f|$ (Hz)", fontsize=6.5)
    of_ax.set_ylabel("OF $|\\Delta f|$ (Hz)", fontsize=6.5)
    of_ax.set_xlabel("Hour from Window Start (h)", fontsize=6.8)
    uf_ax.legend(loc="upper right", fontsize=5.1, ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.5, handlelength=1.2)
    for idx_a, a in enumerate((av_ax, uf_ax, of_ax)):
        a.set_xticks([0, 6, 12, 18, 23])
        _ieee_ax(a, grid_axis="y")
        _panel_tag(a, f"({chr(97 + idx_a)})", x=0.018, y=0.88)
    _save_fig(fig, "sc_fig18_network_scuc")

    # --- Fig. 19: Matched First-Extremum vs. Full-Window Cuts & DAE Replays (3.50 x 2.85 in) ---
    cuts = pd.read_csv(RESULTS_DIR / "matched_scuc_cut_grid.csv")
    dae_m = pd.read_csv(RESULTS_DIR / "matched_scuc_dae_hourly.csv")
    fig, (cut_ax, loss_ax, block_ax) = plt.subplots(3, 1, figsize=(3.50, 2.85), layout="constrained")
    block_zoom = block_ax.inset_axes([0.46, 0.45, 0.51, 0.48])
    for arm, label, color, style in (("dual", "Full-window", PAL["prop"], "-"), ("first", "First-extremum", PAL["hyb"], "--")):
        subset = cuts[cuts["arm"].eq(arm) & cuts["admissible"]]
        cut_ax.plot(subset.hydro_online, subset.min_headroom_mw, color=color, ls=style, label=label, marker="o", mfc="#FFFFFF", ms=2.6, lw=1.25 if arm == "dual" else 1.15)
        for ax_d, direction in ((loss_ax, "uf"), (block_ax, "of")):
            group = dae_m[dae_m["case"].eq(arm) & dae_m.direction.eq(direction)]
            worst = group.loc[group.worst_abs_hz.idxmax()]
            trace = pd.read_csv(RESULTS_DIR / "matched_scuc_dae_traces" / worst.trace)
            if direction == "of" and arm == "first":
                ax_d.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls="--", dashes=(3.0, 2.8), lw=1.15, label=label, zorder=5)
                block_zoom.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls="--", dashes=(3.0, 2.8), lw=1.05, zorder=5)
                block_zoom.plot(worst.worst_time_s, worst.worst_abs_hz, marker="o", mfc="#FFFFFF", mew=0.9, ms=2.8, color=color, zorder=6)
            else:
                ax_d.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls=style, lw=1.45 if (direction == "of" and arm == "dual") else 1.2, label=label, zorder=4)
                if direction == "of":
                    block_zoom.plot(trace.t_post_s, trace.df_coi_hz, color=color, ls=style, lw=1.35, zorder=4)
                    block_zoom.plot(worst.worst_time_s, worst.worst_abs_hz, marker="o", ms=3.4, color=color, zorder=5)
    block_zoom.axhline(0.50, color=PAL["limit"], ls=":", lw=0.8)
    block_zoom.set(xlim=(0.35, 1.05), ylim=(0.48, 0.558), xticks=[0.4, 0.7, 1.0], yticks=[0.50, 0.54])
    block_zoom.tick_params(direction="in", labelsize=4.5, length=1.5)
    handles_c, labels_c = cut_ax.get_legend_handles_labels()
    cut_ax.set_xlabel("Online Hydro Units $n_h$", fontsize=6.6)
    cut_ax.set_ylabel("Reserve (MW)", fontsize=6.6)
    cut_ax.legend(handles_c[::-1], labels_c[::-1], loc="center", bbox_to_anchor=(0.62, 0.44), ncol=2, fontsize=5.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.6, handlelength=1.3)
    loss_ax.axhline(-0.50, color=PAL["limit"], ls=":", lw=0.95)
    block_ax.axhline(0.50, color=PAL["limit"], ls=":", lw=0.95)
    loss_ax.set(xlim=(0, 25), ylabel="UF $\\Delta f_{\\mathrm{COI}}$ (Hz)")
    loss_ax.tick_params(labelbottom=False)
    block_ax.set(xlim=(0, 25), ylim=(-0.02, 0.66), xlabel="Time $t$ (s)", ylabel="OF $\\Delta f_{\\mathrm{COI}}$ (Hz)")
    for idx_a, a in enumerate((cut_ax, loss_ax, block_ax)):
        _ieee_ax(a)
        _panel_tag(a, f"({chr(97 + idx_a)})", x=0.018, y=0.88)
    _save_fig(fig, "sc_fig19_matched_dae")

    # --- Fig. 20: Explicit Bus-315 Terminal-Aware OF Envelope, Schedule & DAE (3.50 x 2.90 in) ---
    samples = pd.read_csv(RESULTS_DIR / "terminal_of_envelope_samples.csv")
    envelope = pd.read_csv(RESULTS_DIR / "terminal_of_envelope.csv")
    schedule = pd.read_csv(RESULTS_DIR / "terminal_aware_scuc_security_24h.csv")
    dae_t = pd.read_csv(RESULTS_DIR / "paired_terminal_hourly.csv")
    fig, (env_ax, exp_ax, tr_ax) = plt.subplots(3, 1, figsize=(3.50, 2.90), layout="constrained")
    for n_u, group in samples[samples.status.eq("complete")].groupby("n_online"):
        if n_u < 3 or n_u > 8:
            continue
        group = group.sort_values("export_mw")
        env_ax.plot(group.export_mw, group.worst_abs_hz, marker="o", ms=2.2, lw=0.95, label=f"$n_h\\!={n_u}$")
        cap = envelope.loc[envelope.hydro_online.eq(n_u)].iloc[0]
        env_ax.plot(cap.max_hvdc_export_mw, cap.worst_at_cap_hz, marker="*", ms=4.5, color=PAL["prop"])
    env_ax.axhline(0.485, color=PAL["limit"], ls="--", lw=0.85)
    env_ax.axhline(0.50, color=PAL["limit"], ls=":", lw=0.85)
    env_ax.set(xlim=(10, 48), ylim=(0.10, 0.57), xlabel="Regional-Base HVDC Export (MW)", ylabel="Max OF (Hz)")
    env_ax.legend(fontsize=4.9, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", ncol=3, loc="lower right", columnspacing=0.5)

    exp_ax.step(schedule.hour_index, schedule.hvdc_export_mw, where="mid", color=PAL["prop"], lw=1.25, label="Scheduled")
    exp_ax.step(schedule.hour_index, schedule.terminal_of_export_cap_mw, where="mid", color=PAL["hyb"], ls="--", lw=1.05, label="Cap")
    early = dae_t.query("arm == 'early' and direction == 'of' and scale == 1")
    exp_ax.step(early.hour, early.export_mw, where="mid", color=PAL["limit"], lw=1.05, label="Early sink")
    exp_ax.set(ylim=(0, 50), xticks=[0, 6, 12, 18, 23], xlabel="Hour from Window Start (h)", ylabel="Export (MW)")
    exp_ax.legend(fontsize=5.2, ncol=3, loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    nominal = dae_t.query("direction == 'of' and scale == 1")
    for arm, label, color in (("cap", "Cap only", "hyb"), ("early_off", "Early off", "limit"), ("early", "Early sink", "prop")):
        group = nominal[nominal.arm.eq(arm)]
        worst = group.loc[group.worst_abs_hz.idxmax()]
        trace = pd.read_csv(RESULTS_DIR / "paired_terminal_traces" / worst.trace)
        tr_ax.plot(trace.t_post_s, trace.df_coi_hz, color=PAL[color], lw=1.15, label=label)
    tr_ax.axhline(0.50, color=PAL["limit"], ls=":", lw=0.95)
    tr_ax.set(xlim=(0, 25), ylim=(-0.05, 1.44), xlabel="Post-Event Time $t$ (s)", ylabel="$\\Delta f_{\\mathrm{COI}}$ (Hz)")
    tr_ax.legend(fontsize=5.2, ncol=3, loc="upper left", bbox_to_anchor=(0.12, 0.96), frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    for idx_a, a in enumerate((env_ax, exp_ax, tr_ax)):
        _ieee_ax(a)
        _panel_tag(a, f"({chr(97 + idx_a)})", x=0.018, y=0.88)
    _save_fig(fig, "sc_fig20_terminal_of")

    # --- Fig. 21: Bilinearly Interpolated 0.495-Hz Sustained Reserve Boundary (3.50 x 1.65 in) ---
    grid_cb = pd.read_csv(RESULTS_DIR / "continuous_boundary" / "surface.csv")
    fig, ax = plt.subplots(figsize=(3.50, 1.65), layout="constrained")
    for n_u, col, mk, ls in [(5, PAL["prop"], "o", "-"), (6, PAL["hyb"], "s", "--")]:
        g_sub = grid_cb[grid_cb.n == n_u].sort_values("q")
        ax.plot(g_sub.q, g_sub.required_mw, color=col, marker=mk, mfc="#FFFFFF", mew=0.85, ms=3.1, ls=ls, lw=1.3, label=f"$n_h = {n_u}$ units")
    ax.set_xlabel("Retained Hydro Loading $q_0$ (p.u.)", fontsize=6.9)
    ax.set_ylabel("Required Reserve $R$ (MW)", fontsize=6.9)
    _ieee_ax(ax)
    ax.legend(loc="upper left", fontsize=5.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig21_interp_bound")

    # --- Fig. 22a & 22b: Multi-Event Rotor Recharge & HVDC Runback Delay Boundaries (Standalone subfloats) ---
    cycles = pd.read_csv(RESULTS_DIR / "rotor_cycle" / "grid.csv").query("reserve==48 and offset==0").set_index("rate")
    x_ev = np.arange(1, 4)
    fig, ax = plt.subplots(figsize=(3.50, 1.40), layout="constrained")
    for rate, color, mk, ls, label in [
        (0, PAL["m1"], "v", "--", "No recharge"),
        (-8, "#9A4D08", "s", "-.", "Recharge only ($8$ MW)"),
        (8, PAL["prop"], "o", "-", "Pitch-coord. joint ($8$ MW)"),
    ]:
        ax.plot(x_ev, cycles.loc[rate, ["peak1", "peak2", "peak3"]].astype(float), marker=mk, mfc="#FFFFFF", mew=0.85, ms=3.2, ls=ls, lw=1.25, label=label, color=color)
    ax.axhline(0.495, color=PAL["limit"], ls=":", lw=0.9)
    ax.set(xlabel="Consecutive Generator-Loss Event Index", ylabel="Max UF $|\\Delta f|$ (Hz)", xticks=x_ev, ylim=(0.40, 0.92))
    _ieee_ax(ax)
    ax.legend(loc="upper left", fontsize=5.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig22a_rotor_cycle")

    boundary = RESULTS_DIR / "resource_boundary"
    lag = pd.read_csv(boundary / "verification.csv").query("up and reserve==9 and offset==0 and scale==1.02").sort_values("delay")
    probes = pd.read_csv(boundary / "probes.csv").query("reserve==9 and plateau==29")
    fig, ax = plt.subplots(figsize=(3.50, 1.36), layout="constrained")
    ax.plot(lag.delay * 1000.0, lag.peak, lw=1.25, color=PAL["prop"], label="Reduced model")
    ax.scatter(probes.delay * 1000.0, probes.peak, s=16, marker="s", facecolor="#FFFFFF", edgecolor="#B8292F", linewidth=0.95, zorder=5, label="73-Bus ANDES DAE")
    ax.axhline(0.495, ls="--", color=PAL["limit"], lw=0.85, label="$0.495$ Hz design limit")
    ax.set(xlabel="HVDC Runback Communication Delay $\\delta$ (ms)", ylabel="Max UF $|\\Delta f|$ (Hz)", xlim=(0, 200))
    _ieee_ax(ax)
    ax.legend(loc="upper left", fontsize=5.3, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    _save_fig(fig, "sc_fig22b_hvdc_delay")

    make_deep_3d_ieee_figures()
    make_framework_flowchart()


def make_aemo_empirical_figure() -> None:
    """Generate 3-panel open AEMO empirical telemetry figure (sc_fig04a_aemo_5min)."""
    df_a = pd.read_csv(RESULTS_DIR / "aemo_tas1_sa1_regimes.csv")
    tas = df_a[df_a["REGIONID"] == "TAS1"].copy()
    sa = df_a[df_a["REGIONID"] == "SA1"].copy()
    df_f = pd.read_csv(RESULTS_DIR / "aemo_fpp_4s_traces.csv")
    f_tas = df_f[df_f["region"] == "TAS1"].sort_values("t_rel_s")
    f_main = df_f[df_f["region"] == "MAINLAND"].sort_values("t_rel_s")

    fig = plt.figure(figsize=(3.50, 2.24))
    gs_aemo = fig.add_gridspec(2, 2, height_ratios=[1.16, 0.88], hspace=0.44, wspace=0.34)
    fig.subplots_adjust(left=0.135, right=0.975, bottom=0.145, top=0.965)
    ax_tas = fig.add_subplot(gs_aemo[0, 0])
    ax_sa = fig.add_subplot(gs_aemo[0, 1])
    ax_fpp = fig.add_subplot(gs_aemo[1, :])

    def _p_tag(ax_obj: plt.Axes, tag_txt: str, x_p: float = 0.04, y_p: float = 0.86) -> None:
        ax_obj.text(x_p, y_p, tag_txt, transform=ax_obj.transAxes, fontsize=6.4, fontweight="bold", color="#232931")

    # Panel (a): TAS1 Local Dispatchable Generation vs. Basslink HVDC Flow (r = +0.908)
    ax_tas.axhspan(0.0, 490.0, color="#F7ECE8", alpha=0.75, zorder=0)
    ax_tas.axhspan(-495.0, 0.0, color="#ECF2F5", alpha=0.75, zorder=0)
    tas_exp = tas[tas["BASSLINK_MW"] > 0.0]
    tas_imp = tas[tas["BASSLINK_MW"] <= 0.0]
    ax_tas.scatter(
        tas_imp["DISPATCHABLEGENERATION"],
        tas_imp["BASSLINK_MW"],
        s=4.5,
        alpha=0.34,
        color="#23576E",
        edgecolors="none",
        label="Import",
        zorder=3,
    )
    ax_tas.scatter(
        tas_exp["DISPATCHABLEGENERATION"],
        tas_exp["BASSLINK_MW"],
        s=5.5,
        alpha=0.52,
        color="#B8523E",
        edgecolors="none",
        label="Export",
        zorder=4,
    )
    ax_tas.axhline(0.0, color="#6E757C", lw=0.65, ls=":", zorder=2)
    ax_tas.axhline(325.0, color="#A64434", lw=0.75, ls="--", zorder=2)
    ax_tas.set_xlim(390.0, 1430.0)
    ax_tas.set_ylim(-495.0, 490.0)
    ax_tas.set_xticks([450, 900, 1350])
    ax_tas.set_yticks([-400, 0, 325])
    ax_tas.set_xlabel("TAS1 Dispatch. Gen. (MW)", fontsize=5.85, labelpad=1.2)
    ax_tas.set_ylabel("Basslink DC (MW)", fontsize=6.0, labelpad=1.0)
    ax_tas.tick_params(direction="in", top=True, right=True, labelsize=5.5, length=2.0, width=0.55)
    ax_tas.grid(True, linestyle=":", linewidth=0.38, alpha=0.38)
    _p_tag(ax_tas, "(a)", x_p=0.04, y_p=0.87)
    ax_tas.legend(
        loc="upper left",
        bbox_to_anchor=(0.02, 0.78),
        fontsize=4.55,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D2D7DC",
        handletextpad=0.25,
        borderpad=0.20,
        markerscale=1.35,
    )

    # Panel (b): SA1 7-Day Diurnal Net-Demand Envelope & 84.5-MW Midday Solar Trough
    sa["dt"] = pd.to_datetime(sa["SETTLEMENTDATE"])
    sa["hod"] = sa["dt"].dt.hour + sa["dt"].dt.minute / 60.0
    sa["date_key"] = sa["dt"].dt.date
    q_sa = sa.groupby("hod")["TOTALDEMAND"].quantile([0.0, 0.25, 0.50, 0.75, 1.0]).unstack()
    hod_x = q_sa.index.to_numpy()
    min_row = sa.loc[sa["TOTALDEMAND"].idxmin()]
    sa_min_day = sa[sa["date_key"] == min_row["date_key"]].sort_values("hod")

    ax_sa.axhspan(0.0, 400.0, color="#EEF5F1", alpha=0.78, zorder=0)
    ax_sa.fill_between(hod_x, q_sa[0.0], q_sa[1.0], color="#C9DFD6", alpha=0.52, linewidth=0.0, zorder=1)
    ax_sa.fill_between(hod_x, q_sa[0.25], q_sa[0.75], color="#84B4A2", alpha=0.45, linewidth=0.0, label="IQR / range", zorder=2)
    ax_sa.plot(hod_x, q_sa[0.50], color="#23576E", lw=1.15, label="7-d median", zorder=4)
    ax_sa.plot(sa_min_day["hod"], sa_min_day["TOTALDEMAND"], color="#B8523E", lw=0.95, ls="--", label="Min-trough day", zorder=5)
    ax_sa.scatter([float(min_row["hod"])], [float(min_row["TOTALDEMAND"])], s=16, facecolor="#FFFFFF", edgecolor="#B8523E", linewidth=0.95, zorder=6)
    ax_sa.axhline(400.0, color="#488B76", lw=0.70, ls=":", zorder=3)
    ax_sa.set_xlim(0.0, 24.0)
    ax_sa.set_ylim(0.0, 2760.0)
    ax_sa.set_xticks([0, 6, 12, 18, 24])
    ax_sa.set_yticks([85, 1200, 2300])
    ax_sa.set_xlabel("Hour of Day (h)", fontsize=5.85, labelpad=1.2)
    ax_sa.set_ylabel("SA1 Net Load (MW)", fontsize=6.0, labelpad=1.0)
    ax_sa.tick_params(direction="in", top=True, right=True, labelsize=5.5, length=2.0, width=0.55)
    ax_sa.grid(True, linestyle=":", linewidth=0.38, alpha=0.38)
    _p_tag(ax_sa, "(b)", x_p=0.04, y_p=0.86)
    ax_sa.legend(
        loc="upper left",
        bbox_to_anchor=(0.20, 0.98),
        fontsize=4.45,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D2D7DC",
        handlelength=1.05,
        handletextpad=0.28,
        borderpad=0.18,
    )

    # Panel (c): 4-s High-Resolution FPP Frequency Volatility (Async. TAS1 Island vs. Mainland NEM)
    ax_fpp.axhline(0.0, color="#9299A0", lw=0.55, ls=":")
    ax_fpp.plot(f_main["t_rel_s"] / 60.0, f_main["df_hz"] * 1e3, color="#6E757C", lw=0.95, ls="--", label="Mainland NEM")
    ax_fpp.plot(f_tas["t_rel_s"] / 60.0, f_tas["df_hz"] * 1e3, color="#23576E", lw=1.15, label="Async. TAS1 Island")
    ax_fpp.set_xlim(0.0, 5.0)
    ax_fpp.set_ylim(-37.0, 54.0)
    ax_fpp.set_xticks([0, 1, 2, 3, 4, 5])
    ax_fpp.set_yticks([-30, 0, 30])
    ax_fpp.set_xlabel("Telemetry Window $t$ (min)", fontsize=5.95, labelpad=1.2)
    ax_fpp.set_ylabel("$\\Delta f$ (mHz)", fontsize=6.0, labelpad=1.0)
    ax_fpp.tick_params(direction="in", top=True, right=True, labelsize=5.5, length=2.0, width=0.55)
    ax_fpp.grid(True, linestyle=":", linewidth=0.38, alpha=0.38)
    _p_tag(ax_fpp, "(c)", x_p=0.018, y_p=0.82)
    ax_fpp.legend(
        loc="upper right",
        bbox_to_anchor=(0.995, 0.98),
        fontsize=4.70,
        ncol=2,
        columnspacing=0.6,
        handlelength=1.25,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#D2D7DC",
        borderpad=0.18,
    )
    _save_fig(fig, "sc_fig04a_aemo_5min")


def make_framework_flowchart() -> None:
    """Generate restrained IEEE/Elsevier flowchart: monochrome backbone + petrol-teal borders strictly on proposed innovations."""
    _configure_ieee_rc()
    fig, ax = plt.subplots(figsize=(6.60, 3.78))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.006, top=0.992)
    ax.set_xlim(0.0, 120.0)
    ax.set_ylim(0.2, 68.9)
    ax.set_aspect("equal")
    ax.axis("off")

    blk = "#232931"       # Dignified monochrome charcoal backbone
    nov = "#23576E"       # Single restrained mineral petrol-teal strictly for proposed innovations
    wht = "#FFFFFF"

    def _rect(
        x0: float,
        y0: float,
        w: float,
        h: float,
        txt: str = "",
        novel: bool = False,
        lw: float | None = None,
        fs: float = 7.1,
        bold: bool = False,
        ls: str = "-",
        pill: bool = False,
        z: int = 4,
    ) -> None:
        ec_use = nov if novel else blk
        lw_use = lw if lw is not None else (1.30 if novel else 0.80)
        if pill:
            patch = FancyBboxPatch(
                (x0, y0),
                w,
                h,
                boxstyle=f"round,pad=0.0,rounding_size={min(0.48 * h, 1.95)}",
                fc=wht,
                ec=ec_use,
                lw=lw_use,
                linestyle=ls,
                zorder=z,
            )
        else:
            patch = Rectangle((x0, y0), w, h, fc=wht, ec=ec_use, lw=lw_use, linestyle=ls, zorder=z)
        ax.add_patch(patch)
        if txt:
            ax.text(
                x0 + 0.5 * w,
                y0 + 0.5 * h,
                txt,
                ha="center",
                va="center",
                fontsize=fs,
                fontweight="bold" if bold else "normal",
                color=nov if (novel and bold) else blk,
                linespacing=1.12,
                zorder=z + 2,
            )

    def _diam(xc: float, yc: float, w: float, h: float, txt: str, novel: bool = False, fs: float = 6.85) -> None:
        pts = [[xc - 0.5 * w, yc], [xc, yc + 0.5 * h], [xc + 0.5 * w, yc], [xc, yc - 0.5 * h]]
        ax.add_patch(
            Polygon(pts, closed=True, fc=wht, ec=nov if novel else blk, lw=1.28 if novel else 0.80, zorder=4)
        )
        ax.text(xc, yc, txt, ha="center", va="center", fontsize=fs, color=blk, linespacing=1.04, zorder=6)

    def _op_circ(xc: float, yc: float, sym: str, novel: bool = False, r: float = 1.48, fs: float = 7.4) -> None:
        ec_use = nov if novel else blk
        ax.add_patch(Circle((xc, yc), r, fc=wht, ec=ec_use, lw=1.28 if novel else 0.82, zorder=5))
        ax.text(xc, yc, sym, ha="center", va="center", fontsize=fs, fontweight="bold", color=ec_use, zorder=7)

    def _ortho_wire(
        pts: list[tuple[float, float]],
        col: str = blk,
        lw: float = 0.82,
        arrow: bool = True,
        dashed: bool = False,
        hlen: float = 1.52,
        hwid: float = 1.12,
    ) -> None:
        p = [np.array(pt, dtype=float) for pt in pts]
        if arrow:
            tip = p[-1].copy()
            vec = p[-1] - p[-2]
            seg_len = float(np.hypot(vec[0], vec[1]))
            u = vec / max(seg_len, 1e-9)
            n = np.array([-u[1], u[0]])
            actual_hlen = min(hlen, 0.72 * seg_len)
            base = tip - u * actual_hlen
            p[-1] = tip - u * (0.76 * actual_hlen)
            tri = np.array([tip, base + 0.5 * hwid * n, base - 0.5 * hwid * n])
            ax.add_patch(Polygon(tri, closed=True, fc=col, ec="none", zorder=8))

        if not dashed:
            ax.plot(
                [pt[0] for pt in p],
                [pt[1] for pt in p],
                color=col,
                lw=lw,
                solid_joinstyle="miter",
                solid_capstyle="butt",
                zorder=6,
            )
            return

        m = len(p) - 1
        seg_dashes: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for k in range(m):
            a, b = p[k], p[k + 1]
            v = b - a
            L = float(np.hypot(v[0], v[1]))
            u = v / max(L, 1e-9)
            if L <= 1.75:
                seg_dashes.append([(a, b)])
            elif L <= 3.40:
                g = 0.82
                d = 0.5 * (L - g)
                seg_dashes.append([(a, a + u * d), (b - u * d, b)])
            else:
                d0, g0 = 2.05, 1.20
                ng = max(1, int(round((L - d0) / (d0 + g0))))
                g = g0
                d = (L - ng * g) / (ng + 1)
                if d < 1.05 and ng > 1:
                    ng -= 1
                    d = (L - ng * g) / (ng + 1)
                cur = []
                for j in range(ng + 1):
                    s0 = j * (d + g)
                    cur.append((a + u * s0, a + u * (s0 + d)))
                seg_dashes.append(cur)

        chains: list[list[np.ndarray]] = []
        cur_chain: list[np.ndarray] = [seg_dashes[0][0][0], seg_dashes[0][0][1]]
        for k in range(m):
            dashes_k = seg_dashes[k]
            if len(dashes_k) == 1:
                if k + 1 < m:
                    cur_chain.append(seg_dashes[k + 1][0][1])
                else:
                    chains.append(cur_chain)
            else:
                chains.append(cur_chain)
                for mid_a, mid_b in dashes_k[1:-1]:
                    chains.append([mid_a, mid_b])
                last_a, last_b = dashes_k[-1]
                if k + 1 < m:
                    cur_chain = [last_a, last_b, seg_dashes[k + 1][0][1]]
                else:
                    chains.append([last_a, last_b])

        for ch in chains:
            ax.plot(
                [pt[0] for pt in ch],
                [pt[1] for pt in ch],
                color=col,
                lw=lw,
                solid_joinstyle="miter",
                solid_capstyle="butt",
                zorder=6,
            )

    def _arr(x0: float, y0: float, x1: float, y1: float, col: str = blk, lw: float = 0.82, ls: str = "-") -> None:
        _ortho_wire([(x0, y0), (x1, y1)], col=col, lw=lw, arrow=True, dashed=(ls == "--"))

    # =========================================================================
    # THREE MONOCHROME DASHED STAGE CONTAINERS (PURE WHITE, ZERO COLOR FILLS)
    # =========================================================================
    for sx0, sw, stitle in [
        (0.3, 38.6, "I. Parallel Manifold & gSCR Cuts"),
        (43.2, 37.2, "II. Network DC-SCUC & DAE Loops"),
        (82.0, 37.7, "III. Deliverability & Wear Switching"),
    ]:
        sxc = sx0 + 0.5 * sw
        sx1 = sx0 + sw
        _ortho_wire(
            [(sxc, 66.7), (sx1, 66.7), (sx1, 0.9), (sx0, 0.9), (sx0, 66.7), (sxc, 66.7)],
            col="#5C646D",
            lw=0.76,
            arrow=False,
            dashed=True,
        )
        ax.text(
            sxc,
            66.7,
            stitle,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=blk,
            bbox=dict(boxstyle="square,pad=0.18", fc=wht, ec="none"),
            zorder=7,
        )

    # =========================================================================
    # STAGE I: 3-Way Parallel Spatial / UF / OF Decomposition & Inner Bisections
    # =========================================================================
    _rect(0.8, 27.3, 8.0, 12.2, "Input\n$Y_{\\mathrm{bus}},\\,n_h$\n$q_0\\!\\geq\\!q_{\\min}^{\\mathrm{ret}}$", pill=True, lw=0.90, fs=7.0, bold=True)
    ax.plot(9.7, 33.4, "o", color=blk, ms=2.5, zorder=7)
    _ortho_wire([(9.7, 33.4), (9.7, 55.8), (10.9, 55.8)], lw=0.82, arrow=True)
    _ortho_wire([(8.8, 33.4), (10.9, 33.4)], lw=0.82, arrow=True)
    _ortho_wire([(9.7, 33.4), (9.7, 11.0), (10.9, 11.0)], lw=0.82, arrow=True)

    # 1) Top parallel branch: Kron-gSCR
    _rect(10.9, 51.9, 11.7, 7.8, "Kron $B_{\\mathrm{red}}$\nProp. 3", fs=7.2)
    _arr(22.6, 55.8, 24.0, 55.8)
    _diam(29.7, 55.8, 11.4, 8.8, "$\\mathrm{gSCR}\\!\\geq$\n$\\mathrm{gSCR}_{\\mathrm{crit}}$?", fs=6.85)
    _ortho_wire([(29.7, 60.2), (29.7, 62.4), (16.75, 62.4), (16.75, 59.7)], lw=0.76, dashed=True, arrow=True)
    ax.text(23.2, 62.75, "N: lift $\\kappa_{\\mathrm{gfm}}^{\\min}(n_h)$", ha="center", va="bottom", fontsize=6.75, color=blk)
    _ortho_wire([(35.4, 55.8), (37.2, 55.8), (37.2, 34.85)], lw=0.82, arrow=True)
    ax.text(36.2, 56.35, "Y", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)

    # 2) Middle parallel branch: UF Dual-Nadir ODE
    _rect(10.9, 29.5, 11.7, 7.8, "UF $[0,T]$ ODE\n$G_f^{-}$, Thm. 1", novel=True, fs=7.1)
    _arr(22.6, 33.4, 24.0, 33.4)
    _diam(29.7, 33.4, 11.4, 8.8, "$|\\Delta f^{-}|\\!\\leq$\n$\\Delta f_{\\max}$?", fs=6.85)
    _ortho_wire([(29.7, 37.8), (29.7, 40.0), (16.75, 40.0), (16.75, 37.3)], lw=0.76, dashed=True, arrow=True)
    ax.text(23.2, 40.35, "N: bisect $P_{\\mathrm{crit}}^{\\star}(n_h,\\delta_{\\mathrm{del}})$", ha="center", va="bottom", fontsize=6.75, color=blk)
    _arr(35.4, 33.4, 35.75, 33.4)
    ax.text(35.4, 34.4, "Y", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)

    # 3) Bottom parallel branch: OF Dual-Peak ODE
    _rect(10.9, 7.1, 11.7, 7.8, "OF $[0,T]$ ODE\n$G_f^{+}$, Thm. 1", novel=True, fs=7.1)
    _arr(22.6, 11.0, 24.0, 11.0)
    _diam(29.7, 11.0, 11.4, 8.8, "$|\\Delta f^{+}|\\!\\leq$\n$\\Delta f_{\\max}$?", fs=6.85)
    _ortho_wire([(29.7, 15.4), (29.7, 17.6), (16.75, 17.6), (16.75, 14.9)], lw=0.76, dashed=True, arrow=True)
    ax.text(23.2, 17.95, "N: cap $\\mathrm{SoC}_{\\max}^{\\mathrm{sched}},\\,P_{\\mathrm{hvdc}}^{\\max}$", ha="center", va="bottom", fontsize=6.7, color=blk)
    _ortho_wire([(35.4, 11.0), (37.2, 11.0), (37.2, 31.95)], lw=0.82, arrow=True)
    ax.text(36.2, 11.55, "Y", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)

    # Unified 3-Regime Manifold Intersection (\bigcap F_safe) -> TMSD Cuts
    _op_circ(37.2, 33.4, "$\\cap$", novel=True, r=1.45, fs=8.5)
    ax.text(36.6, 27.2, "$\\mathcal{F}_{\\mathrm{safe}}$, Thm. 2", ha="right", va="center", fontsize=6.8, color=nov, fontweight="bold")

    _ortho_wire([(38.65, 33.4), (41.05, 33.4), (41.05, 56.8), (45.2, 56.8)], col=nov, lw=1.05, arrow=True)
    ax.text(
        41.05,
        45.4,
        "TMSD\nCuts",
        ha="center",
        va="center",
        fontsize=6.7,
        fontweight="bold",
        color=blk,
        bbox=dict(boxstyle="square,pad=0.14", fc=wht, ec=nov, lw=1.05),
        zorder=8,
    )

    # =========================================================================
    # STAGE II: Network DC-SCUC, Asymmetric DAE Split & Regime-Dependent Loops
    # =========================================================================
    _rect(45.2, 52.9, 16.0, 7.8, "$N\\!-\\!1$ Network\nDC-SCUC MILP", fs=7.25, bold=True)
    _arr(53.2, 52.9, 53.2, 47.9)
    ax.text(53.9, 50.4, "$x^{(k)},\\,b(t)$", ha="left", va="center", fontsize=6.85, color=blk)

    _rect(45.2, 40.1, 16.0, 7.8, "Full-Network DAE\nExport Bus, $b(t),\\,\\xi$", fs=7.0)

    # Branch II-A (Right): OF Scheduled-Offset Check & Pre-CV Early Sink
    _arr(61.2, 44.0, 64.0, 44.0)
    _diam(71.5, 44.0, 15.0, 8.8, "OF $|\\Delta f^{+}|\\!\\leq$\n$\\Delta f_{\\max}$?", fs=6.85)
    _ortho_wire([(71.5, 48.4), (71.5, 52.9)], lw=0.76, dashed=True, arrow=True)
    ax.text(72.3, 50.6, "N", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)
    _rect(63.6, 52.9, 16.0, 7.8, "Pre-CV Early Sink\n$u_{\\mathrm{early}}(t),\\,\\mathcal{I}_{\\mathrm{early}}$", novel=True, fs=7.05)
    _ortho_wire([(63.6, 56.8), (62.4, 56.8), (62.4, 45.8), (61.2, 45.8)], lw=0.76, dashed=True, arrow=True)

    # Branch II-B (Down): Stressed UF Check & Renewable-Rich vs Scarce-Renewable Split
    _arr(53.2, 40.1, 53.2, 35.4)
    _diam(53.2, 31.0, 15.0, 8.8, "Stress UF\n$|\\Delta f^{-}|\\!\\leq\\!F$?", fs=6.85)

    # Conjunctive Gate (\wedge) joining UF=Y and OF=Y
    _op_circ(71.5, 31.0, "$\\wedge$", novel=False, r=1.42, fs=8.2)
    _arr(60.7, 31.0, 70.08, 31.0)
    ax.text(65.2, 31.6, "Y", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    _arr(71.5, 39.6, 71.5, 32.42)
    ax.text(72.3, 36.0, "Y", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)

    # If UF fails (N): check renewable reserve availability P_ren >= R_req?
    _arr(53.2, 26.6, 53.2, 22.8)
    ax.text(54.0, 24.7, "N", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)
    _diam(53.2, 18.5, 14.6, 8.6, "$P_{\\mathrm{ren}}\\geq$\n$R_{\\mathrm{req}}$?", fs=7.0)

    # Bilinear Reserve R(n_h,q_0) & Washout Saddle Tuning tau_w* with Joint Gain g* > 0
    _arr(53.2, 14.2, 53.2, 10.4)
    ax.text(54.0, 12.3, "Y", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)
    _rect(45.0, 2.4, 16.6, 8.0, "$n_h\\!\\geq\\!n_h^{\\min},\\;R(n_h,q_0)$\nSaddle Washout $\\tau_w^{\\star}$", novel=True, fs=6.95)
    _ortho_wire([(45.0, 6.4), (43.9, 6.4), (43.9, 58.6), (45.2, 58.6)], lw=0.76, dashed=True, arrow=True)

    # Scarce-Renewable Causal Delayed HVDC Runback + Thermal Pool
    _arr(60.5, 18.5, 63.3, 18.5)
    ax.text(61.85, 19.15, "N", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    _rect(63.3, 14.5, 16.4, 8.0, "Low-Inertia Pool\nHVDC $e^{-s\\delta}$ + Th. $R_{\\mathrm{th}}$", novel=True, fs=6.95)

    # Bridge II -> III
    _ortho_wire([(72.92, 31.0), (81.2, 31.0)], lw=0.82, arrow=False)
    ax.plot(81.2, 31.0, "o", color=blk, ms=2.5, zorder=7)
    _ortho_wire([(79.7, 18.5), (81.2, 18.5), (81.2, 62.8), (94.8, 62.8), (94.8, 60.7)], lw=0.82, arrow=True)

    # =========================================================================
    # STAGE III: Multi-Fault Train, Kinetic/Latency/Wear Loops & Economic Switching
    # =========================================================================
    _rect(85.2, 52.9, 19.2, 7.8, "Multi-Fault DAE Train\n$T_{\\mathrm{cyc}},\\,\\delta,\\,b\\in\\mathcal{B}$", fs=7.15, bold=True)
    _arr(94.8, 52.9, 94.8, 49.0)

    # Gate 1: Pitch-Coordinated Rotor Kinetic-Debt Recovery (Props. 4-5)
    _diam(94.8, 44.5, 17.8, 9.0, "Props. 4\u20135:\n$\\delta,\\,D_{\\mathrm{end}}\\!\\leq\\!\\epsilon$?", fs=6.85)
    _ortho_wire([(103.7, 44.5), (106.0, 44.5)], lw=0.76, dashed=True, arrow=True)
    ax.text(104.8, 45.15, "N", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    _rect(106.0, 40.6, 13.0, 7.8, "Pitch Hold\n$U_{\\mathrm{rec}}\\!\\uparrow$, Prop. 5", novel=True, fs=6.85)
    _ortho_wire([(112.5, 48.4), (112.5, 56.8), (104.4, 56.8)], lw=0.76, dashed=True, arrow=True)

    # Gate 2: Four-Point Rainflow BESS Wear Budget
    _arr(94.8, 40.0, 94.8, 36.4)
    ax.text(95.6, 38.2, "Y", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)
    _diam(94.8, 31.9, 17.8, 9.0, "Rainflow Wear\n$L_{d,b}\\leq B_d$?", fs=6.85)
    _ortho_wire([(85.9, 31.9), (84.1, 31.9), (84.1, 56.8), (85.2, 56.8)], lw=0.76, dashed=True, arrow=True)
    ax.text(85.1, 32.6, "N", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    ax.text(
        84.1,
        50.4,
        "$P_{\\mathrm{plat}}\\!\\uparrow$",
        ha="center",
        va="center",
        fontsize=6.6,
        color=blk,
        bbox=dict(boxstyle="square,pad=0.11", fc=wht, ec=blk, lw=0.65),
        zorder=8,
    )

    # Gate 3: Stress-Priced Wear-Aware Resource Switching Criterion V_j^1 < V_j^0
    _arr(94.8, 27.4, 94.8, 23.8)
    ax.text(95.6, 25.6, "Y", ha="left", va="center", fontsize=6.85, fontweight="bold", color=blk)
    _diam(94.8, 19.3, 17.8, 9.0, "Cost Switch\n$V_j^1 < V_j^0$?", novel=True, fs=6.9)

    # Binary Fork: Activate (a_j* = 1) vs Retire (a_j* = 0) -> Merge to Output (x*, a*)
    _ortho_wire([(85.9, 19.3), (84.5, 19.3), (84.5, 14.4)], lw=0.82, arrow=True)
    ax.text(85.1, 19.9, "Y", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    _rect(83.4, 9.5, 16.4, 4.9, "Activate $a_j^{\\star}\\!=\\!1$", fs=7.05)

    _ortho_wire([(103.7, 19.3), (110.0, 19.3), (110.0, 14.4)], lw=0.82, arrow=True)
    ax.text(106.8, 19.9, "N", ha="center", va="bottom", fontsize=6.85, fontweight="bold", color=blk)
    _rect(101.8, 9.5, 16.4, 4.9, "Retire $a_j^{\\star}\\!=\\!0$", fs=7.05)

    _ortho_wire([(91.6, 9.5), (91.6, 8.0), (110.0, 8.0), (110.0, 9.5)], lw=0.82, arrow=False)
    _ortho_wire([(100.8, 8.0), (100.8, 6.1)], lw=0.82, arrow=True)
    _rect(89.8, 1.5, 22.0, 4.6, "Output $(x^{\\star},\\,a^{\\star})$", pill=True, lw=0.90, fs=7.3, bold=True)

    _save_fig(fig, "sc_fig06c_framework_flowchart")


def _save_fig_3d(fig: plt.Figure, stem: str) -> None:
    """Export 3D figures with tight bounding box including z-axis labels and legends."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    extra = []
    for ax_i in fig.axes:
        if hasattr(ax_i, "zaxis"):
            extra.append(ax_i.zaxis.label)
            extra.append(ax_i.xaxis.label)
            extra.append(ax_i.yaxis.label)
        if ax_i.get_legend() is not None:
            extra.append(ax_i.get_legend())
    fig.savefig(
        FIG_DIR / f"{stem}.pdf",
        format="pdf",
        dpi=300,
        bbox_inches="tight",
        bbox_extra_artists=extra,
        pad_inches=0.035,
        metadata=pdf_copyright_metadata(),
    )
    fig.savefig(
        FIG_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight", bbox_extra_artists=extra, pad_inches=0.035
    )
    plt.close(fig)


def _ieee_ax3d(
    ax: plt.Axes,
    elev: float = 24.0,
    azim: float = 40.0,
    box_aspect: tuple[float, float, float] = (1.14, 1.12, 0.78),
    zoom: float = 0.94,
) -> None:
    """Apply fresh, airy top-journal orthographic 3D axis formatting."""
    ax.set_position([0.07, 0.05, 0.84, 0.88])
    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(box_aspect, zoom=zoom)
    ax.zaxis.label.set_clip_on(False)
    ax.xaxis.label.set_clip_on(False)
    ax.yaxis.label.set_clip_on(False)
    pane_fills = [
        (0.986, 0.985, 0.980, 0.48),
        (0.982, 0.981, 0.975, 0.52),
        (0.970, 0.971, 0.964, 0.60),
    ]
    for axis_obj, p_fc in zip((ax.xaxis, ax.yaxis, ax.zaxis), pane_fills):
        axis_obj.pane.set_facecolor(p_fc)
        axis_obj.pane.set_edgecolor("#D5DAE0")
        axis_obj.pane.set_linewidth(0.50)
        axis_obj.line.set_color("#525A62")
        axis_obj.line.set_linewidth(0.65)
        axis_obj._axinfo["grid"].update({"color": "#D4DAE0", "linewidth": 0.40, "linestyle": "--"})
    ax.tick_params(axis="x", which="major", labelsize=5.9, colors="#2F363D", pad=-2.0, length=2.0, width=0.55)
    ax.tick_params(axis="y", which="major", labelsize=5.9, colors="#2F363D", pad=-2.0, length=2.0, width=0.55)
    ax.tick_params(axis="z", which="major", labelsize=5.9, colors="#2F363D", pad=-1.0, length=2.0, width=0.55)


def _style_3d_legend(leg) -> None:
    """Style 3D legend with clean, light translucent border."""
    if leg is not None:
        frame = leg.get_frame()
        frame.set_linewidth(0.55)
        frame.set_edgecolor("#D2D7DC")
        frame.set_facecolor("#FFFFFF")
        frame.set_alpha(0.93)


def make_deep_3d_ieee_figures() -> None:
    """Generate 10 authentic data-grounded 3D manifolds, phase-space portraits, and deliverability surfaces in editorial mineral-botanical style."""
    import sys
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from scipy.interpolate import RegularGridInterpolator
    if str(CAPSULE_DIR) not in sys.path:
        sys.path.insert(0, str(CAPSULE_DIR))
    from src.hydro_ibr_grid import rotor_cycle_model as rc

    # Editorial mineral & botanical print colormaps (low-saturation high-clarity print style)
    cmap_mint_sky = LinearSegmentedColormap.from_list(
        "mineral_ivory_petrol", ["#F7F5EC", "#CDE1D6", "#87B6AA", "#488292", "#23576E"], N=256
    )
    cmap_sky_azure = LinearSegmentedColormap.from_list(
        "mineral_alabaster_petrol", ["#F6F6F1", "#C8DCE2", "#88B3C3", "#4A8195", "#23576E"], N=256
    )
    cmap_teal_coral = LinearSegmentedColormap.from_list(
        "mineral_sage_terracotta", ["#2B6A70", "#6FA392", "#DCE5C6", "#F1E0B4", "#D89A58", "#B8523E"], N=256
    )
    cmap_peach_coral = LinearSegmentedColormap.from_list(
        "mineral_ochre_terracotta", ["#F7EFD8", "#EBD096", "#DDA059", "#CA7149", "#B24838"], N=256
    )

    c_sky_fill = "#568C9F"
    c_sky_edge = (0.14, 0.34, 0.43, 0.34)
    c_sky_line = "#23576E"
    c_coral_fill = "#CA6D59"
    c_coral_edge = (0.68, 0.28, 0.22, 0.34)
    c_coral_line = "#B8523E"
    c_mint_plane = "#52937D"
    c_mint_edge = "#387560"
    c_amber_line = "#C68B2C"
    c_violet_line = "#7A5978"

    # =========================================================================
    # 1) Fig. 6a: 3D UF Intersecting Dual-Extremum & Constraint-Swapping Manifold
    # =========================================================================
    uf_all = pd.read_csv(RESULTS_DIR / "frontier_underfreq_2d.csv")
    # Theorem 2(1) dual-nadir persistence domain: I_fast > S_b * p_wash^max * t_1 (>= 18.9 MW*s)
    uf = uf_all[uf_all["fast_impulse_mws"] >= 18.5].copy()
    nh_u = np.sort(uf["n_hydro_rts19"].unique()).astype(float)
    imp_u = np.sort(uf["fast_impulse_mws"].unique()).astype(float)
    z1_piv = uf.pivot(index="n_hydro_rts19", columns="fast_impulse_mws", values="truth_ext1_hz").abs().to_numpy()
    uf_post = np.where(
        uf["truth_dominant"] != "first_extremum",
        uf["truth_worst_hz"].to_numpy(),
        uf["truth_ext2_hz"].abs().fillna(uf["truth_end_hz"].abs()).to_numpy(),
    )
    uf = uf.assign(post1_abs_hz=uf_post)
    z2_piv = uf.pivot(index="n_hydro_rts19", columns="fast_impulse_mws", values="post1_abs_hz").to_numpy()

    f_z1 = RegularGridInterpolator((nh_u, imp_u), z1_piv, method="linear")
    f_z2 = RegularGridInterpolator((nh_u, imp_u), z2_piv, method="linear")
    nh_fine = np.linspace(nh_u.min(), nh_u.max(), 76)
    imp_fine = np.linspace(imp_u.min(), imp_u.max(), 76)
    NH_F, IMP_F = np.meshgrid(nh_fine, imp_fine, indexing="ij")
    pts_f = np.column_stack([NH_F.ravel(), IMP_F.ravel()])
    Z1_F = f_z1(pts_f).reshape(NH_F.shape)
    Z2_F = f_z2(pts_f).reshape(NH_F.shape)
    Z_MAX_F = np.maximum(Z1_F, Z2_F)

    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        NH_F, IMP_F, Z1_F, rstride=3, cstride=3, color=c_sky_fill, alpha=0.52, edgecolor=c_sky_edge, linewidth=0.22, antialiased=True, shade=False
    )
    ax.plot_surface(
        NH_F, IMP_F, Z2_F, rstride=3, cstride=3, color=c_coral_fill, alpha=0.54, edgecolor=c_coral_edge, linewidth=0.22, antialiased=True, shade=False
    )
    ax.plot_surface(
        np.array([[1.0, 1.0], [19.0, 19.0]]),
        np.array([[imp_u.min(), 135.0], [imp_u.min(), 135.0]]),
        np.full((2, 2), 0.50),
        color=c_mint_plane,
        alpha=0.14,
        edgecolor=c_mint_edge,
        linewidth=0.60,
        shade=False,
    )
    # Exact verified continuous 3D intersection seam G_f^- = Z1 - Z2 = 0
    seam_nh, seam_imp, seam_z = [], [], []
    diff_f = Z1_F - Z2_F
    for i_r in range(len(nh_fine)):
        row_d = diff_f[i_r, :]
        cross_idx = np.where(np.diff(np.sign(row_d)) != 0)[0]
        if len(cross_idx) > 0:
            j = int(cross_idx[-1])
            w_interp = abs(row_d[j]) / max(abs(row_d[j]) + abs(row_d[j + 1]), 1e-9)
            imp_c = imp_fine[j] * (1.0 - w_interp) + imp_fine[j + 1] * w_interp
            z_c = Z1_F[i_r, j] * (1.0 - w_interp) + Z1_F[i_r, j + 1] * w_interp
            seam_nh.append(nh_fine[i_r])
            seam_imp.append(imp_c)
            seam_z.append(z_c)
    z_floor_uf = 0.25
    # Mineral-botanical 4-regime phase-map partition on floor
    reg_uf_fc = np.empty(NH_F.shape + (4,), dtype=float)
    for i_r in range(NH_F.shape[0]):
        for j_c in range(NH_F.shape[1]):
            if NH_F[i_r, j_c] < 8.5:
                reg_uf_fc[i_r, j_c] = (0.90, 0.88, 0.92, 0.76)  # Regime III (muted plum mist)
            elif Z_MAX_F[i_r, j_c] <= 0.50:
                reg_uf_fc[i_r, j_c] = (0.86, 0.93, 0.90, 0.78)  # Safe manifold (botanical celadon)
            elif Z1_F[i_r, j_c] >= Z2_F[i_r, j_c]:
                reg_uf_fc[i_r, j_c] = (0.96, 0.92, 0.81, 0.78)  # Regime I (warm parchment ochre)
            else:
                reg_uf_fc[i_r, j_c] = (0.95, 0.87, 0.85, 0.80)  # Regime II (sienna blush)
    ax.plot_surface(
        NH_F,
        IMP_F,
        np.full_like(NH_F, z_floor_uf + 0.002),
        rstride=2,
        cstride=2,
        facecolors=reg_uf_fc,
        edgecolor="none",
        shade=False,
        antialiased=True,
    )
    if seam_nh:
        ax.plot(seam_nh, seam_imp, seam_z, color="#232931", lw=2.1, zorder=18)
        ax.plot(seam_nh, seam_imp, seam_z, color="#E6B655", lw=1.05, zorder=19)
        ax.plot(seam_nh, seam_imp, np.full_like(seam_z, z_floor_uf + 0.004), color="#3A424A", ls="-.", lw=1.0, zorder=9)
    w_csv = RESULTS_DIR / "phase_swap_witnesses.csv"
    if w_csv.exists():
        w_df = pd.read_csv(w_csv)
        w_uf = w_df[w_df["direction"].eq("underfreq") & w_df["status"].eq("witnessed")]
        if len(w_uf) > 0:
            ax.scatter(
                w_uf["n_hydro_rts19"],
                0.5 * (w_uf["lo"] + w_uf["hi"]),
                np.full(len(w_uf), z_floor_uf + 0.006),
                marker="x",
                s=15,
                color="#3A424A",
                linewidth=0.8,
                zorder=12,
            )
    ax.plot([8.5, 8.5], [imp_u.min(), 135.0], [z_floor_uf + 0.004, z_floor_uf + 0.004], color=c_violet_line, ls="--", lw=1.0)
    ax.contour(NH_F, IMP_F, np.where(NH_F >= 8.5, Z_MAX_F, np.nan), levels=[0.50], zdir="z", offset=z_floor_uf + 0.004, colors=[c_mint_edge], linewidths=[1.35])

    ax.set_xlim(1, 19)
    ax.set_ylim(imp_u.min(), 135)
    ax.set_zlim(z_floor_uf, 0.85)
    ax.set_xticks([1, 7, 13, 19])
    ax.set_yticks([25, 60, 95, 125])
    ax.set_zticks([0.3, 0.5, 0.7])
    ax.set_xlabel("Online Hydro $n_h$", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Impulse $\\mathcal{I}_{\\mathrm{fast}}$ (MW$\\cdot$s)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("UF $|\\Delta f|$ (Hz)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=24.0, azim=40.0, box_aspect=(1.12, 1.12, 0.78), zoom=0.93)
    leg_uf = [
        Patch(facecolor=c_sky_fill, edgecolor=c_sky_line, alpha=0.68, label="1st nadir $|\\Delta f_{\\mathrm{ext},1}^{-}|$"),
        Patch(facecolor=c_coral_fill, edgecolor=c_coral_line, alpha=0.68, label="2nd nadir $|\\Delta f_{\\mathrm{ext},2}^{-}|$"),
        Line2D([0], [0], color="#232931", lw=1.6, label="Swap seam $G_f^{-}\\!=\\!0$"),
    ]
    leg = ax.legend(handles=leg_uf, loc="upper right", bbox_to_anchor=(1.02, 1.03), fontsize=5.25, frameon=True, fancybox=False, handlelength=1.25)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig06a_3d_uf_manifold")

    # =========================================================================
    # 2) Fig. 6b: 3D OF Water-Hammer vs. High-SoC CC-CV Cliff Manifold
    # =========================================================================
    of = pd.read_csv(RESULTS_DIR / "frontier_overfreq_2d.csv")
    nh_o = np.sort(of["n_hydro_rts19"].unique()).astype(float)
    soc_o = np.sort(of["bess_soc0"].unique()).astype(float) * 100.0
    z1_of = of.pivot(index="n_hydro_rts19", columns="bess_soc0", values="truth_ext1_hz").abs().to_numpy()
    zw_of = of.pivot(index="n_hydro_rts19", columns="bess_soc0", values="truth_worst_hz").to_numpy()
    f_o1 = RegularGridInterpolator((nh_o, soc_o), z1_of, method="linear")
    f_ow = RegularGridInterpolator((nh_o, soc_o), zw_of, method="linear")
    nh_of_f = np.linspace(nh_o.min(), nh_o.max(), 72)
    soc_of_f = np.linspace(soc_o.min(), soc_o.max(), 72)
    NH_OF, SOC_OF = np.meshgrid(nh_of_f, soc_of_f, indexing="ij")
    pts_of = np.column_stack([NH_OF.ravel(), SOC_OF.ravel()])
    Z1_OF = f_o1(pts_of).reshape(NH_OF.shape)
    ZW_OF = f_ow(pts_of).reshape(NH_OF.shape)

    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        NH_OF, SOC_OF, Z1_OF, rstride=3, cstride=3, color=c_sky_fill, alpha=0.50, edgecolor=c_sky_edge, linewidth=0.20, antialiased=True, shade=False
    )
    ZW_CLIFF = np.where(ZW_OF > Z1_OF + 0.008, ZW_OF, np.nan)
    ax.plot_surface(
        NH_OF, SOC_OF, ZW_CLIFF, rstride=2, cstride=2, cmap=cmap_peach_coral, vmin=0.48, vmax=2.50, alpha=0.86, edgecolor=(0.68, 0.28, 0.22, 0.28), linewidth=0.20, antialiased=True, shade=False
    )
    ax.plot_surface(
        np.array([[1.0, 1.0], [19.0, 19.0]]),
        np.array([[88.0, 98.15], [88.0, 98.15]]),
        np.full((2, 2), 0.50),
        color=c_mint_plane,
        alpha=0.14,
        edgecolor=c_mint_edge,
        linewidth=0.60,
        shade=False,
    )
    z_floor_of = 0.25
    reg_of_fc = np.empty(NH_OF.shape + (4,), dtype=float)
    for i_r in range(NH_OF.shape[0]):
        for j_c in range(NH_OF.shape[1]):
            if NH_OF[i_r, j_c] < 8.5:
                reg_of_fc[i_r, j_c] = (0.90, 0.88, 0.92, 0.76)  # Regime III
            elif ZW_OF[i_r, j_c] <= 0.50:
                reg_of_fc[i_r, j_c] = (0.86, 0.93, 0.90, 0.78)  # Safe
            elif Z1_OF[i_r, j_c] >= ZW_OF[i_r, j_c] - 0.008:
                reg_of_fc[i_r, j_c] = (0.96, 0.92, 0.81, 0.78)  # Regime I
            else:
                reg_of_fc[i_r, j_c] = (0.95, 0.87, 0.85, 0.80)  # Regime II / later peak
    ax.plot_surface(
        NH_OF,
        SOC_OF,
        np.full_like(NH_OF, z_floor_of + 0.01),
        rstride=2,
        cstride=2,
        facecolors=reg_of_fc,
        edgecolor="none",
        shade=False,
        antialiased=True,
    )
    df_sn_of = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    sub_sn_of = df_sn_of[df_sn_of["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    ax.plot(
        sub_sn_of["param_primary"].to_numpy(),
        sub_sn_of["max_safe_soc0"].to_numpy() * 100.0,
        np.full(len(sub_sn_of), z_floor_of + 0.022),
        color=c_amber_line,
        lw=1.55,
        zorder=11,
    )
    ax.plot([8.5, 8.5], [88.0, 98.15], [z_floor_of + 0.02, z_floor_of + 0.02], color=c_violet_line, ls="--", lw=1.0)
    ax.contour(NH_OF, SOC_OF, np.where(NH_OF >= 8.5, ZW_OF, np.nan), levels=[0.50], zdir="z", offset=z_floor_of + 0.02, colors=[c_mint_edge], linewidths=[1.35])

    ax.set_xlim(1, 19)
    ax.set_ylim(88.0, 98.2)
    ax.set_zlim(z_floor_of, 2.75)
    ax.set_xticks([1, 7, 13, 19])
    ax.set_yticks([89, 92, 95, 98])
    ax.set_zticks([0.5, 1.5, 2.5])
    ax.set_xlabel("Online Hydro $n_h$", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Pre-Event $\\mathrm{SoC}_0$ (%)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("OF $|\\Delta f|$ (Hz)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=23.0, azim=-48.0, box_aspect=(1.12, 1.12, 0.78), zoom=0.93)
    leg_of = [
        Patch(facecolor=c_sky_fill, edgecolor=c_sky_line, alpha=0.68, label="1st peak $\\Delta f_{\\mathrm{ext},1}^{+}$"),
        Patch(facecolor=c_coral_fill, edgecolor=c_coral_line, alpha=0.84, label="CC\u2013CV runaway cliff"),
        Line2D([0], [0], color=c_amber_line, lw=1.55, label="Cut $\\mathrm{SoC}_{\\max}^{\\mathrm{sched}}(n_h)$"),
    ]
    leg = ax.legend(handles=leg_of, loc="upper left", bbox_to_anchor=(-0.02, 1.03), fontsize=5.25, frameon=True, fancybox=False, handlelength=1.25)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig06b_3d_of_manifold")

    # =========================================================================
    # 3) Fig. 9a: Single-Event 3D Hybrid Phase-Space Portrait (df, dP_hydro, E_used)
    # =========================================================================
    df_c1 = pd.read_csv(RESULTS_DIR / "case1_underfreq_dual_nadir.csv")
    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    # Vertical safety boundary wall df = -0.50 Hz (muted terracotta wash)
    ax.plot_surface(
        np.full((2, 2), -0.50),
        np.array([[-4.0, 10.5], [-4.0, 10.5]]),
        np.array([[0.0, 0.0], [82.0, 82.0]]),
        color="#E6A89C",
        alpha=0.20,
        edgecolor=c_coral_line,
        linewidth=0.55,
        shade=False,
    )
    # Horizontal depletion ceiling wall E_used = 18 MW*s (warm mineral ochre wash)
    ax.plot_surface(
        np.array([[-0.56, -0.15], [-0.56, -0.15]]),
        np.array([[-1.0, -1.0], [9.8, 9.8]]),
        np.full((2, 2), 18.0),
        color="#EED79C",
        alpha=0.26,
        edgecolor=c_amber_line,
        linewidth=0.55,
        shade=False,
    )
    for key, lbl, col, ls in [
        ("LowImp_18MWs", "$\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 18$ MW$\\cdot$s", c_coral_line, "-"),
        ("MidImp_42MWs", "$\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 42$ MW$\\cdot$s", c_violet_line, "-."),
        ("HighImp_120MWs", "$\\mathcal{I}_{\\mathrm{fast}}\\! =\\! 120$ MW$\\cdot$s", c_sky_line, "--"),
    ]:
        sub = df_c1[df_c1["case_label"] == key].sort_values("t_s")
        xf = sub["df_hz"].to_numpy()
        yh = sub["p_hydro_pu"].to_numpy() * 300.0
        ze = sub["e_imp_used_mws"].to_numpy()
        ax.plot(xf, yh, ze, color=col, ls=ls, lw=1.55, label=lbl, zorder=10)
        ax.plot(xf, yh, np.zeros_like(ze), color=col, ls=":", lw=0.70, alpha=0.45)
        if key == "LowImp_18MWs":
            i_min = int(np.argmin(xf))
            i_exh = int(np.argmin(np.abs(sub["t_s"].to_numpy() - 1.06)))
            ax.scatter([xf[i_exh]], [yh[i_exh]], [ze[i_exh]], marker="*", s=50, color="#E0A83B", edgecolor="#232931", linewidth=0.5, zorder=15)
            ax.scatter([xf[i_min]], [yh[i_min]], [ze[i_min]], marker="o", s=26, color=c_coral_line, edgecolor="#FFFFFF", linewidth=0.65, zorder=15)
    ax.set_xlim(-0.56, 0.02)
    ax.set_ylim(-4.0, 10.5)
    ax.set_zlim(0.0, 82.0)
    ax.set_xticks([-0.5, -0.25, 0.0])
    ax.set_yticks([-3, 2, 7])
    ax.set_zticks([0, 18, 50, 80])
    ax.set_xlabel("$\\Delta f(t)$ (Hz)", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("$\\Delta P_{\\mathrm{hydro}}$ (MW)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("$E_{\\mathrm{used}}$ (MW$\\cdot$s)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=22.0, azim=-56.0, box_aspect=(1.12, 1.10, 0.78), zoom=0.92)
    leg = ax.legend(loc="upper right", bbox_to_anchor=(1.03, 1.03), fontsize=5.25, frameon=True, fancybox=False, handlelength=1.35)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig09a_3d_uf_phase")

    # =========================================================================
    # 4) Fig. 9b: Consecutive 3-Fault 3D Rotor Kinetic-Debt Phase Portrait
    # =========================================================================
    w0 = rc.simulate((5, 48, 1.25, 0, 15, 0), True, 1.02)
    w8 = rc.simulate((5, 48, 1.25, 8, 15, 0), True, 1.02)
    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        np.full((2, 2), -0.495),
        np.array([[-9.0, 28.0], [-9.0, 28.0]]),
        np.array([[0.0, 0.0], [78.0, 78.0]]),
        color="#E6A89C",
        alpha=0.20,
        edgecolor=c_coral_line,
        linewidth=0.55,
        shade=False,
    )
    ax.plot(w0["hz"], w0["impulse"], w0["debt"], color=c_coral_line, ls="--", lw=1.30, alpha=0.92, label="No recharge, $U_{\\mathrm{rec}}\\! =\\! 0$")
    ax.plot(w8["hz"], w8["impulse"], w8["debt"], color=c_sky_line, ls="-", lw=1.45, label="Pitch-coord., $U_{\\mathrm{rec}}\\! =\\! 8$ MW")
    ax.plot(w8["hz"], w8["impulse"], np.zeros_like(w8["debt"]), color=c_sky_line, ls=":", lw=0.65, alpha=0.42)
    for k_ev, (t_lo, t_hi) in enumerate(((0.0, 45.0), (45.0, 90.0), (90.0, 135.0)), start=1):
        seg0 = w0[(w0["t"] >= t_lo) & (w0["t"] < t_hi)]
        idx0 = seg0["hz"].idxmin()
        ax.scatter([w0.loc[idx0, "hz"]], [w0.loc[idx0, "impulse"]], [w0.loc[idx0, "debt"]], marker="^", s=26, color=c_coral_line, edgecolor="#FFFFFF", linewidth=0.55, zorder=15)
    ax.set_xlim(-0.88, 0.04)
    ax.set_ylim(-9.5, 28.0)
    ax.set_zlim(0.0, 78.0)
    ax.set_xticks([-0.8, -0.5, -0.2, 0.0])
    ax.set_yticks([-8, 5, 20])
    ax.set_zticks([0, 25, 50, 75])
    ax.set_xlabel("$\\Delta f(t)$ (Hz)", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("$P_{\\mathrm{rot}}(t)$ (MW)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("Debt $D(t)$ (MW$\\cdot$s)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=23.0, azim=-54.0, box_aspect=(1.12, 1.10, 0.78), zoom=0.92)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.03), fontsize=5.25, frameon=True, fancybox=False, handlelength=1.35)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig09b_3d_debt_cycle")

    # =========================================================================
    # 5) Fig. 10: 3D Kron-Reduced 73-Bus Multi-Infeed gSCR(n_h, kappa_gfm) Surface
    # =========================================================================
    df_g = pd.read_csv(RESULTS_DIR / "case3_rts73_gscr_grid.csv")
    df_sn = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    sub_sn = df_sn[df_sn["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    nh_g = np.sort(df_g["n_hydro_rts19"].unique()).astype(float)
    kg_g = np.sort(df_g["gfm_share"].unique()).astype(float) * 100.0
    zg_piv = df_g.pivot(index="n_hydro_rts19", columns="gfm_share", values="gscr").to_numpy()
    f_gg = RegularGridInterpolator((nh_g, kg_g), zg_piv, method="linear")
    nh_gf = np.linspace(1.0, 19.0, 56)
    kg_gf = np.linspace(0.0, 50.0, 56)
    NH_G, KG_G = np.meshgrid(nh_gf, kg_gf, indexing="ij")
    ZG_F = f_gg(np.column_stack([NH_G.ravel(), KG_G.ravel()])).reshape(NH_G.shape)

    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        NH_G, KG_G, ZG_F, rstride=2, cstride=2, cmap=cmap_mint_sky, vmin=0.4, vmax=9.5, alpha=0.88, edgecolor=(0.14, 0.34, 0.43, 0.24), linewidth=0.20, antialiased=True, shade=False
    )
    ax.plot_surface(
        np.array([[1.0, 1.0], [19.0, 19.0]]),
        np.array([[0.0, 50.0], [0.0, 50.0]]),
        np.full((2, 2), 1.45),
        color="#E6A89C",
        alpha=0.22,
        edgecolor=c_coral_line,
        linewidth=0.60,
        shade=False,
    )
    k_cut = sub_sn["min_gfm_share"].to_numpy() * 100.0
    nh_cut = sub_sn["param_primary"].to_numpy()
    ax.plot(nh_cut, k_cut, np.full_like(nh_cut, 1.48), color=c_coral_line, lw=1.95, zorder=15, label="Cut $\\kappa_{\\mathrm{gfm}}^{\\min}(n_h)$")
    ax.plot(nh_cut, k_cut, np.zeros_like(nh_cut), color=c_coral_line, ls="--", lw=1.05, zorder=6)
    ax.set_xlim(1, 19)
    ax.set_ylim(0, 50)
    ax.set_zlim(0.0, 9.9)
    ax.set_xticks([1, 7, 13, 19])
    ax.set_yticks([10, 25, 45])
    ax.set_zticks([1.45, 5.0, 9.0])
    ax.set_xlabel("Online Hydro $n_h$", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("GFM Share $\\kappa_{\\mathrm{gfm}}$ (%)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("Multi-Infeed $\\mathrm{gSCR}$", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=23.0, azim=-130.0, box_aspect=(1.12, 1.10, 0.78), zoom=0.93)
    leg_g = [
        Patch(facecolor="#E6A89C", edgecolor=c_coral_line, alpha=0.50, label="$\\mathrm{gSCR}_{\\mathrm{crit}}\\!=\\!1.45$"),
        Line2D([0], [0], color=c_coral_line, lw=1.8, label="MILP cut $\\kappa_{\\mathrm{gfm}}^{\\min}(n_h)$"),
    ]
    leg = ax.legend(handles=leg_g, loc="upper left", bbox_to_anchor=(-0.02, 1.03), fontsize=5.25, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig10_3d_gscr_surface")

    # =========================================================================
    # 6) Fig. 13b: 3D Fleet-Averaged SFR (M2) False-Safe Underestimation Surface
    # =========================================================================
    nh_u_all = np.sort(uf_all["n_hydro_rts19"].unique()).astype(float)
    imp_u_all = np.sort(uf_all["fast_impulse_mws"].unique()).astype(float)
    uf_err = uf_all.assign(
        m2_err_mhz=(uf_all["truth_worst_hz"] - uf_all["m2_worst_hz"]) * 1e3,
        m2_false_safe=(uf_all["m2_safe"].astype(bool) & (~uf_all["truth_safe"].astype(bool))).astype(float),
    )
    err_piv = uf_err.pivot(index="n_hydro_rts19", columns="fast_impulse_mws", values="m2_err_mhz").to_numpy()
    fs_piv = uf_err.pivot(index="n_hydro_rts19", columns="fast_impulse_mws", values="m2_false_safe").to_numpy()
    NH_E, IMP_E = np.meshgrid(nh_u_all, imp_u_all, indexing="ij")
    err_norm = np.clip(err_piv / max(float(err_piv.max()), 1.0), 0.0, 1.0)
    fcolors = np.empty(NH_E.shape + (4,), dtype=float)
    for i_r in range(NH_E.shape[0]):
        for j_c in range(NH_E.shape[1]):
            w_h = 0.25 + 0.75 * err_norm[i_r, j_c]
            if fs_piv[i_r, j_c] > 0.5:
                # Warm sienna-blush to terracotta ridge
                fcolors[i_r, j_c] = (0.93 - 0.19 * w_h, 0.64 - 0.31 * w_h, 0.56 - 0.31 * w_h, 0.84)
            else:
                # Mineral slate-mist to petrol-teal slope
                fcolors[i_r, j_c] = (0.79 - 0.45 * w_h, 0.87 - 0.25 * w_h, 0.90 - 0.21 * w_h, 0.82)

    fig = plt.figure(figsize=(3.05, 2.38))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        NH_E, IMP_E, err_piv, facecolors=fcolors, edgecolor=(0.24, 0.30, 0.35, 0.26), linewidth=0.26, antialiased=True, shade=False
    )
    fs_pts = uf_err[uf_err["m2_false_safe"] > 0.5]
    ax.scatter(
        fs_pts["n_hydro_rts19"],
        fs_pts["fast_impulse_mws"],
        np.zeros(len(fs_pts)),
        marker="o",
        s=9,
        facecolor="#E6A89C",
        edgecolor=c_coral_line,
        linewidth=0.50,
        alpha=0.80,
    )
    ax.set_xlim(1, 19)
    ax.set_ylim(10, 135)
    ax.set_zlim(0.0, 255.0)
    ax.set_xticks([1, 7, 13, 19])
    ax.set_yticks([20, 60, 100, 128])
    ax.set_zticks([0, 100, 200])
    ax.set_xlabel("Online Hydro $n_h$", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Impulse $\\mathcal{I}_{\\mathrm{fast}}$ (MW$\\cdot$s)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("M2 Error $\\Delta|\\Delta f|$ (mHz)", fontsize=6.3, color="#232931", labelpad=-2.5)
    _ieee_ax3d(ax, elev=24.0, azim=40.0, box_aspect=(1.12, 1.12, 0.78), zoom=0.93)
    leg_e = [
        Patch(facecolor=c_coral_fill, edgecolor=c_coral_line, alpha=0.85, label="M2 false-safe"),
        Patch(facecolor="#88B3C3", edgecolor=c_sky_line, alpha=0.85, label="Consistent sign"),
    ]
    leg = ax.legend(handles=leg_e, loc="upper right", bbox_to_anchor=(1.02, 1.03), fontsize=5.25, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig13b_3d_sfr_error")

    # =========================================================================
    # 7a) Fig. 19a: 3D Continuous Bilinear Sustained-Reserve Surface R(n_h, q_0)
    # =========================================================================
    surf_cb = pd.read_csv(RESULTS_DIR / "continuous_boundary" / "surface.csv")
    n_cb = np.sort(surf_cb["n"].unique()).astype(float)
    q_cb = np.sort(surf_cb["q"].unique()).astype(float)
    r_piv = surf_cb.pivot(index="n", columns="q", values="required_mw").to_numpy()
    N_CB, Q_CB = np.meshgrid(n_cb, q_cb, indexing="ij")

    fig = plt.figure(figsize=(3.05, 2.34))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        N_CB, Q_CB, r_piv, rstride=1, cstride=2, cmap=cmap_sky_azure, vmin=45.3, vmax=50.0, alpha=0.86, edgecolor=(0.14, 0.34, 0.43, 0.26), linewidth=0.25, antialiased=True, shade=False
    )
    # Bold executable integer-commitment fibers at n_h = 5 and n_h = 6
    s5 = surf_cb[np.isclose(surf_cb["n"], 5.0)].sort_values("q")
    s6 = surf_cb[np.isclose(surf_cb["n"], 6.0)].sort_values("q")
    ax.plot(s5["n"], s5["q"], s5["required_mw"], color=c_coral_line, lw=1.85, zorder=14, label="Executable fiber $n_h\\!=\\!5$")
    ax.plot(s6["n"], s6["q"], s6["required_mw"], color="#488B76", lw=1.85, ls="--", zorder=14, label="Executable fiber $n_h\\!=\\!6$")
    for n_k, col_k in ((5.0, c_coral_line), (6.0, "#488B76")):
        sub_k = surf_cb[np.isclose(surf_cb["n"], n_k) & surf_cb["q"].isin([0.75, 0.80, 0.85])]
        ax.scatter(sub_k["n"], sub_k["q"], sub_k["required_mw"], s=24, facecolor="#FFFFFF", edgecolor=col_k, linewidth=1.05, zorder=16)
    ax.contour(N_CB, Q_CB, r_piv, levels=[46.5, 47.5, 48.5, 49.3], zdir="z", offset=45.2, colors=[c_sky_fill], linewidths=0.90)
    ax.set_xlim(5.0, 6.0)
    ax.set_ylim(0.75, 0.85)
    ax.set_zlim(45.2, 50.0)
    ax.set_xticks([5.0, 5.5, 6.0])
    ax.set_yticks([0.77, 0.81, 0.85])
    ax.set_zticks([46, 48, 50])
    ax.set_xlabel("Commitment $n_h$", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Retained Loading $q_0$ (p.u.)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("Reserve $R$ (MW)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=24.0, azim=-48.0, box_aspect=(1.08, 1.10, 0.76), zoom=0.93)
    leg = ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 1.04), fontsize=5.2, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig19a_3d_reserve_surface")

    # =========================================================================
    # 7b) Fig. 19b: 3D Multi-Event Rotor Kinetic-Debt Clearance Surface (Prop. 5)
    # =========================================================================
    t_cycs = np.array([36.0, 38.0, 40.0, 41.0, 42.0, 44.0, 46.0, 50.0])
    u_recs = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0])
    log_debt = np.zeros((len(t_cycs), len(u_recs)))
    old_period = rc.PERIOD
    try:
        for i_t, tc in enumerate(t_cycs):
            rc.PERIOD = float(tc)
            for j_u, ur in enumerate(u_recs):
                w_sim = rc.simulate((5, 48, 1.25, float(ur), 15, 0), True, 1.02)
                d_end = max(float(w_sim["debt"].iloc[-1]), 1e-5)
                log_debt[i_t, j_u] = np.log10(d_end)
    finally:
        rc.PERIOD = old_period

    TC_M, UR_M = np.meshgrid(t_cycs, u_recs, indexing="ij")
    fig = plt.figure(figsize=(3.05, 2.34))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        TC_M, UR_M, log_debt, rstride=1, cstride=1, cmap=cmap_teal_coral, vmin=-4.5, vmax=1.8, alpha=0.86, edgecolor=(0.24, 0.30, 0.35, 0.25), linewidth=0.25, antialiased=True, shade=False
    )
    # Admissibility threshold plane D_end = 0.01 MW*s (log10 = -2.0)
    ax.plot_surface(
        np.array([[36.0, 36.0], [50.0, 50.0]]),
        np.array([[2.0, 16.0], [2.0, 16.0]]),
        np.full((2, 2), -2.0),
        color=c_mint_plane,
        alpha=0.16,
        edgecolor=c_mint_edge,
        linewidth=0.60,
        shade=False,
    )
    ax.contour(TC_M, UR_M, log_debt, levels=[-2.0], zdir="z", offset=-5.0, colors=[c_mint_edge], linewidths=[1.50])
    ax.set_xlim(36, 50)
    ax.set_ylim(2, 16)
    ax.set_zlim(-5.0, 2.0)
    ax.set_xticks([36, 40, 45, 50])
    ax.set_yticks([3, 9, 14])
    ax.set_zticks([-4, -2, 0, 2])
    ax.set_zticklabels(["$10^{-4}$", "$10^{-2}$", "$10^{0}$", "$10^{2}$"])
    ax.set_xlabel("Event Spacing $T_{\\mathrm{cyc}}$ (s)", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Recharge $U_{\\mathrm{rec}}$ (MW)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("End Debt $D_{\\mathrm{end}}$ (MW$\\cdot$s)", fontsize=6.3, color="#232931", labelpad=-1.8)
    _ieee_ax3d(ax, elev=24.0, azim=42.0, box_aspect=(1.12, 1.10, 0.77), zoom=0.92)
    leg_d = [
        Patch(facecolor=c_mint_plane, edgecolor=c_mint_edge, alpha=0.35, label="Clearance limit $D_{\\mathrm{end}}\\!=\\!10^{-2}$"),
        Patch(facecolor=c_coral_fill, edgecolor=c_coral_line, alpha=0.84, label="$T_{\\mathrm{cyc}}\\leq 40$ s infeasible cliff"),
    ]
    leg = ax.legend(handles=leg_d, loc="upper right", bbox_to_anchor=(1.03, 1.04), fontsize=5.2, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig19b_3d_recovery_surface")

    # =========================================================================
    # 8) NEW Fig. 11: 73-Bus Spatial ESCR_m Spectrum, Terminal Mode Shift & Weak-Grid Dynamics
    # =========================================================================
    from src.hydro_ibr_grid.network_gscr import compute_multi_infeed_gscr
    from src.hydro_ibr_grid.hygov_dual_extremum import HydroDispatchState, simulate_bidirectional_contingency
    from src.hydro_ibr_grid.analytical_bounds import evaluate_analytical_extrema, load_grid_params
    from src.types import ReserveBudget
    from dataclasses import replace as dc_replace

    rep_full = compute_multi_infeed_gscr(19, 0.30)
    rep_weak = compute_multi_infeed_gscr(2, 0.10)
    rep_gfm = compute_multi_infeed_gscr(2, 0.40)
    hub_buses = sorted(rep_weak.bus_escr_map.keys())
    hub_labels = [f"{b}" for b in hub_buses]
    x_hub = np.arange(len(hub_buses))
    escr_full = np.array([rep_full.bus_escr_map[b] for b in hub_buses])
    escr_weak = np.array([rep_weak.bus_escr_map[b] for b in hub_buses])
    escr_gfm = np.array([rep_gfm.bus_escr_map[b] for b in hub_buses])

    fig = plt.figure(figsize=(3.50, 3.32))
    gs_sp = fig.add_gridspec(3, 2, height_ratios=[1.06, 0.94, 1.06], hspace=0.50, wspace=0.36)
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.10, top=0.975)
    ax_escr = fig.add_subplot(gs_sp[0, :])
    ax_map = fig.add_subplot(gs_sp[1, :])
    ax_vmin = fig.add_subplot(gs_sp[2, 0])
    ax_pll = fig.add_subplot(gs_sp[2, 1])

    # Shade Area 1 (1xx), Area 2 (2xx), Area 3 (3xx) collector zones
    a1_end = sum(1 for b in hub_buses if b < 200) - 0.5
    a2_end = sum(1 for b in hub_buses if b < 300) - 0.5
    ax_escr.axvspan(-0.5, a1_end, color="#ECF2F5", alpha=0.60)
    ax_escr.axvspan(a1_end, a2_end, color="#F6F6F2", alpha=0.65)
    ax_escr.axvspan(a2_end, len(hub_buses) - 0.5, color="#F7ECE8", alpha=0.60)
    ax_escr.axhline(1.45, color="#A64434", ls="--", lw=0.95)
    ax_escr.plot(x_hub, escr_full, "-^", color="#6E757C", mfc="#FFFFFF", mew=0.75, ms=2.5, lw=0.95, label="$n_h\\!=\\!19, 30\\%$ GFM")
    ax_escr.plot(x_hub, escr_gfm, "-s", color="#23576E", mfc="#FFFFFF", mew=0.8, ms=2.6, lw=1.10, label="$n_h\\!=\\!2, 40\\%$ GFM")
    ax_escr.plot(x_hub, escr_weak, "-o", color="#B8523E", mfc="#FFFFFF", mew=0.85, ms=2.7, lw=1.15, label="$n_h\\!=\\!2, 10\\%$ GFM")
    i_wk = int(np.argmin(escr_weak))
    ax_escr.scatter([x_hub[i_wk]], [escr_weak[i_wk]], marker="*", s=40, color="#B8523E", edgecolor="#232931", linewidth=0.4, zorder=8)
    ax_escr.text(0.5 * (-0.5 + a1_end), 12.1, "Area 1", ha="center", fontsize=5.1, fontweight="bold", color="#2F363D")
    ax_escr.text(0.5 * (a1_end + a2_end), 12.1, "Area 2", ha="center", fontsize=5.1, fontweight="bold", color="#2F363D")
    ax_escr.text(0.5 * (a2_end + len(hub_buses) - 0.5), 12.1, "Area 3", ha="center", fontsize=5.1, fontweight="bold", color="#A64434")
    ax_escr.set_xlim(-0.5, len(hub_buses) - 0.5)
    ax_escr.set_ylim(0.5, 13.6)
    ax_escr.set_xticks(x_hub)
    ax_escr.set_xticklabels(hub_labels, rotation=42, fontsize=4.8)
    ax_escr.set_xlabel("Collector Hub Bus ID", fontsize=6.1, labelpad=1.0)
    ax_escr.set_ylabel("Site $\\mathrm{ESCR}_m$", fontsize=6.3)
    _ieee_ax(ax_escr)
    _panel_tag(ax_escr, "(a)", x=0.015, y=0.86)
    ax_escr.legend(loc="upper right", bbox_to_anchor=(0.995, 0.87), fontsize=4.7, ncol=3, columnspacing=0.45, handlelength=1.15, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC")

    # Panel (b): Authentic 73-Bus ANDES Spatial OF Terminal Mode Shift (Global PQ vs Area-3 vs Bus-315)
    mw_dae = pd.read_csv(RESULTS_DIR / "matched_scuc_multiwindow_dae_hourly.csv")
    of_mw = mw_dae[mw_dae["direction"] == "of"]
    paired_of = of_mw.groupby(["window_start", "case", "hour_index"]).filter(
        lambda g: set(g["mapping"]) == {"global_pq", "area3_localized", "hvdc_terminal"}
    )
    top_term = paired_of[paired_of["mapping"] == "hvdc_terminal"].sort_values("worst_abs_hz", ascending=False).iloc[0]
    grp_3 = of_mw[
        (of_mw["window_start"] == top_term["window_start"])
        & (of_mw["case"] == top_term["case"])
        & (of_mw["hour_index"] == top_term["hour_index"])
    ].set_index("mapping")
    for mp_key, mp_lbl, mp_col, mp_ls in [
        ("global_pq", "Global PQ", "#488B76", "--"),
        ("area3_localized", "Area-3", "#C68B2C", "-."),
        ("hvdc_terminal", "Bus-315 HVDC", "#B8523E", "-"),
    ]:
        tr_df = pd.read_csv(RESULTS_DIR / "matched_scuc_dae_traces" / grp_3.loc[mp_key, "trace"])
        tr_df = tr_df[(tr_df["t_post_s"] >= 0.0) & (tr_df["t_post_s"] <= 6.0)]
        ax_map.plot(tr_df["t_post_s"], tr_df["df_coi_hz"], color=mp_col, ls=mp_ls, lw=1.15, label=mp_lbl)
    ax_map.axhline(0.50, color="#A64434", ls=":", lw=0.9)
    ax_map.set_xlim(0.0, 6.0)
    ax_map.set_ylim(0.0, 0.58)
    ax_map.set_xlabel("Time $t$ (s)", fontsize=6.1, labelpad=1.0)
    ax_map.set_ylabel("OF $\\Delta f_{\\mathrm{COI}}$ (Hz)", fontsize=6.3)
    _ieee_ax(ax_map)
    _panel_tag(ax_map, "(b)", x=0.015, y=0.86)
    ax_map.legend(loc="upper right", fontsize=4.8, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC")

    # Panel (c) & (d): Separated Weak-Grid V_min(t) Sag Lift & Sub-Second PLL1 Slip Suppression (10% vs 40% GFM)
    c3_low = pd.read_csv(RESULTS_DIR / "andes_rts73_case3_low_gscr.csv")
    c3_gfm = pd.read_csv(RESULTS_DIR / "andes_rts73_case3_gfm_stabilized.csv")
    c3_low_v = c3_low[(c3_low["t_post_s"] >= -0.1) & (c3_low["t_post_s"] <= 2.4)]
    c3_gfm_v = c3_gfm[(c3_gfm["t_post_s"] >= -0.1) & (c3_gfm["t_post_s"] <= 2.4)]
    ax_vmin.plot(c3_low_v["t_post_s"], c3_low_v["v_min_73bus_pu"], color="#B8523E", ls="-", lw=1.15, label="$10\\%$ GFM")
    ax_vmin.plot(c3_gfm_v["t_post_s"], c3_gfm_v["v_min_73bus_pu"], color="#23576E", ls="--", lw=1.15, label="$40\\%$ GFM")
    iv_lo = c3_low_v["v_min_73bus_pu"].idxmin()
    iv_hi = c3_gfm_v["v_min_73bus_pu"].idxmin()
    ax_vmin.scatter([c3_low_v.loc[iv_lo, "t_post_s"]], [c3_low_v.loc[iv_lo, "v_min_73bus_pu"]], s=18, facecolor="#FFFFFF", edgecolor="#B8523E", linewidth=0.95, zorder=6)
    ax_vmin.scatter([c3_gfm_v.loc[iv_hi, "t_post_s"]], [c3_gfm_v.loc[iv_hi, "v_min_73bus_pu"]], s=18, facecolor="#FFFFFF", edgecolor="#23576E", linewidth=0.95, zorder=6)
    ax_vmin.set_xlim(-0.1, 2.4)
    ax_vmin.set_ylim(0.842, 1.015)
    ax_vmin.set_xticks([0.0, 0.8, 1.6, 2.4])
    ax_vmin.set_yticks([0.86, 0.92, 0.98])
    ax_vmin.set_xlabel("Time $t$ (s)", fontsize=6.0, labelpad=1.2)
    ax_vmin.set_ylabel("$V_{\\min}$ (p.u.)", fontsize=6.1)
    _ieee_ax(ax_vmin)
    _panel_tag(ax_vmin, "(c)", x=0.04, y=0.84)
    ax_vmin.legend(loc="lower right", fontsize=4.65, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", handlelength=1.15)

    c3_low_p = c3_low[(c3_low["t_post_s"] >= -0.05) & (c3_low["t_post_s"] <= 0.85)]
    c3_gfm_p = c3_gfm[(c3_gfm["t_post_s"] >= -0.05) & (c3_gfm["t_post_s"] <= 0.85)]
    ax_pll.plot(c3_low_p["t_post_s"], np.abs(c3_low_p["pll_slip_hz"]) * 1e3, color="#B8523E", ls="-", lw=1.15, label="$10\\%$ GFM")
    ax_pll.plot(c3_gfm_p["t_post_s"], np.abs(c3_gfm_p["pll_slip_hz"]) * 1e3, color="#23576E", ls="--", lw=1.15, label="$40\\%$ GFM")
    ip_lo = c3_low_p["pll_slip_hz"].abs().idxmax()
    ip_hi = c3_gfm_p["pll_slip_hz"].abs().idxmax()
    ax_pll.scatter([c3_low_p.loc[ip_lo, "t_post_s"]], [abs(c3_low_p.loc[ip_lo, "pll_slip_hz"]) * 1e3], s=18, facecolor="#FFFFFF", edgecolor="#B8523E", linewidth=0.95, zorder=6)
    ax_pll.scatter([c3_gfm_p.loc[ip_hi, "t_post_s"]], [abs(c3_gfm_p.loc[ip_hi, "pll_slip_hz"]) * 1e3], s=18, facecolor="#FFFFFF", edgecolor="#23576E", linewidth=0.95, zorder=6)
    ax_pll.set_xlim(-0.05, 0.85)
    ax_pll.set_ylim(0.0, 1080.0)
    ax_pll.set_xticks([0.0, 0.4, 0.8])
    ax_pll.set_yticks([0, 450, 900])
    ax_pll.set_xlabel("Time $t$ (s)", fontsize=6.0, labelpad=1.2)
    ax_pll.set_ylabel("PLL1 Slip (mHz)", fontsize=6.1)
    _ieee_ax(ax_pll)
    _panel_tag(ax_pll, "(d)", x=0.22, y=0.84)
    ax_pll.legend(loc="upper right", fontsize=4.65, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", handlelength=1.15)
    _save_fig(fig, "sc_fig11_spatial_escr_dynamics")

    # =========================================================================
    # 9) NEW Fig. 14a/b/c: 3D Scheduled BESS Offset Cliff, 3D Washout Saddle, & Trimmed Terminal Replays
    # =========================================================================
    p_grid = load_grid_params()
    b_vals = np.linspace(-2.0, 4.5, 14)
    soc_vals = np.linspace(0.915, 0.970, 14)
    Z_OFF = np.zeros((len(b_vals), len(soc_vals)))
    Z_EAR = np.zeros((len(b_vals), len(soc_vals)))
    hy_of4 = HydroDispatchState(4, 19, 0.76, 1.0, 2.0)
    bud_of4 = ReserveBudget(20.0, 60.0, 10.0)
    for i_b, b_mw in enumerate(b_vals):
        for j_s, s0 in enumerate(soc_vals):
            r_off = simulate_bidirectional_contingency(
                hy_of4, bud_of4, float(s0), +0.15, horizon_s=25.0, anticipatory_sink=False, bess_base_net_charge_mw=float(b_mw)
            )
            r_ear = simulate_bidirectional_contingency(
                hy_of4, bud_of4, float(s0), +0.15, horizon_s=25.0, anticipatory_sink=True, bess_base_net_charge_mw=float(b_mw)
            )
            Z_OFF[i_b, j_s] = float(r_off.worst_abs_hz)
            Z_EAR[i_b, j_s] = float(r_ear.worst_abs_hz)

    B_M, S_M = np.meshgrid(b_vals, soc_vals * 100.0, indexing="ij")
    fig = plt.figure(figsize=(3.05, 2.34))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        B_M, S_M, Z_OFF, rstride=1, cstride=1, cmap=cmap_peach_coral, vmin=0.35, vmax=max(1.25, float(Z_OFF.max())), alpha=0.84, edgecolor=(0.68, 0.28, 0.22, 0.28), linewidth=0.23, antialiased=True, shade=False
    )
    ax.plot_surface(
        B_M, S_M, Z_EAR, rstride=1, cstride=1, color=c_sky_fill, alpha=0.58, edgecolor=c_sky_edge, linewidth=0.22, antialiased=True, shade=False
    )
    ax.plot_surface(
        np.array([[-2.0, -2.0], [4.5, 4.5]]),
        np.array([[91.5, 97.0], [91.5, 97.0]]),
        np.full((2, 2), 0.50),
        color=c_mint_plane,
        alpha=0.14,
        edgecolor=c_mint_edge,
        linewidth=0.60,
        shade=False,
    )
    # Highlight b = 0 slice (traditional zero-offset assumption) vs b = +4.43 MW scheduled charging cliff
    idx_b0 = int(np.argmin(np.abs(b_vals - 0.0)))
    ax.plot(np.zeros_like(soc_vals), soc_vals * 100.0, Z_OFF[idx_b0, :], color="#232931", ls="--", lw=1.35, zorder=15)
    ax.scatter([4.43], [97.0], [1.2027], marker="^", s=32, color=c_coral_line, edgecolor="#FFFFFF", linewidth=0.6, zorder=18)
    ax.scatter([4.43], [97.0], [0.3547], marker="o", s=26, color=c_sky_line, edgecolor="#FFFFFF", linewidth=0.65, zorder=18)
    ax.set_xlim(-2.0, 4.5)
    ax.set_ylim(91.5, 97.0)
    ax.set_zlim(0.22, max(1.30, float(Z_OFF.max()) * 1.05))
    ax.set_xticks([-2, 0, 2, 4])
    ax.set_yticks([92.0, 94.5, 97.0])
    ax.set_zticks([0.3, 0.5, 0.9, 1.3])
    ax.set_xlabel("Sched. Charge $b$ (MW)", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Pre-Event $\\mathrm{SoC}_0$ (%)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("OF $|\\Delta f_{\\max}|$ (Hz)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=23.0, azim=-52.0, box_aspect=(1.12, 1.10, 0.78), zoom=0.92)
    leg_off = [
        Patch(facecolor=c_coral_fill, edgecolor=c_coral_line, alpha=0.84, label="Without early sink"),
        Patch(facecolor=c_sky_fill, edgecolor=c_sky_line, alpha=0.68, label="$60$-MW$\\cdot$s early sink"),
        Line2D([0], [0], color="#232931", ls="--", lw=1.3, label="Zero-offset slice $b\\!=\\!0$"),
    ]
    leg = ax.legend(handles=leg_off, loc="upper left", bbox_to_anchor=(-0.02, 1.04), fontsize=5.2, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig14a_3d_offset_cliff")

    # 9b) Fig. 14b: 3D Washout Timing x Sustained Reserve Saddle Manifold |Delta f_max^-(tau_w, R)|
    from src.hydro_ibr_grid.analytical_bounds import lookup_station_reserve_budget

    def _uf_budget(mw: float, params):
        ratio = float(np.clip(mw / params.s_base_mw, 0.0, 0.25))
        return lookup_station_reserve_budget(ratio, 0.0, params.s_base_mw, 10.0)

    taus = np.linspace(0.50, 3.00, 21)
    res_vals = np.array([46.0, 47.0, 48.0, 49.0, 50.0, 51.0])
    hy_uf5 = HydroDispatchState(5, 19, 0.75, 1.0, 2.0)
    Z_TAU = np.zeros((len(taus), len(res_vals)))
    for j_r, r_mw in enumerate(res_vals):
        bud_r = _uf_budget(float(r_mw), p_grid)
        for i_t, tw in enumerate(taus):
            p_tw = dc_replace(p_grid, tau_washout_s=float(tw))
            w_max = 0.0
            for sc_v in (0.98, 1.00, 1.02):
                for b_v in (0.0, 0.5 / 0.95):
                    ev = evaluate_analytical_extrema(
                        hy_uf5, bud_r, 0.55, -0.215 * sc_v, params=p_tw, bess_base_net_charge_mw=b_v
                    )
                    w_max = max(w_max, float(ev.worst_abs_hz))
            Z_TAU[i_t, j_r] = w_max

    TAU_M, RES_M = np.meshgrid(taus, res_vals, indexing="ij")
    fig = plt.figure(figsize=(3.05, 2.34))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        TAU_M, RES_M, Z_TAU, rstride=1, cstride=1, cmap=cmap_teal_coral, vmin=0.455, vmax=0.535, alpha=0.86, edgecolor=(0.24, 0.30, 0.35, 0.25), linewidth=0.24, antialiased=True, shade=False
    )
    ax.plot_surface(
        np.array([[0.50, 0.50], [3.00, 3.00]]),
        np.array([[46.0, 51.0], [46.0, 51.0]]),
        np.full((2, 2), 0.495),
        color=c_mint_plane,
        alpha=0.15,
        edgecolor=c_mint_edge,
        linewidth=0.60,
        shade=False,
    )
    j_48 = int(np.where(np.isclose(res_vals, 48.0))[0][0])
    ax.plot(taus, np.full_like(taus, 48.0), Z_TAU[:, j_48], color=c_sky_line, lw=1.90, zorder=15, label="$R\\!=\\!48$ MW saddle fiber")
    i_125 = int(np.argmin(np.abs(taus - 1.25)))
    ax.scatter([1.25], [48.0], [Z_TAU[i_125, j_48]], marker="*", s=52, color="#E0A83B", edgecolor="#232931", linewidth=0.5, zorder=19)
    ax.scatter([3.00], [48.0], [Z_TAU[-1, j_48]], marker="X", s=30, color=c_coral_line, edgecolor="#FFFFFF", linewidth=0.55, zorder=19)
    ax.contour(TAU_M, RES_M, Z_TAU, levels=[0.495], zdir="z", offset=0.445, colors=[c_mint_edge], linewidths=[1.45])
    ax.set_xlim(0.5, 3.0)
    ax.set_ylim(46.0, 51.0)
    ax.set_zlim(0.445, 0.545)
    ax.set_xticks([0.5, 1.25, 2.0, 2.9])
    ax.set_yticks([46.5, 48.0, 50.0])
    ax.set_zticks([0.46, 0.495, 0.53])
    ax.set_xlabel("Washout $\\tau_w$ (s)", fontsize=6.4, color="#232931", labelpad=-3.5)
    ax.set_ylabel("Reserve $R$ (MW)", fontsize=6.3, color="#232931", labelpad=-3.2)
    ax.set_zlabel("UF $|\\Delta f_{\\max}|$ (Hz)", fontsize=6.4, color="#232931", labelpad=-2.8)
    _ieee_ax3d(ax, elev=28.0, azim=-55.0, box_aspect=(1.12, 1.10, 0.78), zoom=0.92)
    leg_tw = [
        Line2D([0], [0], color=c_sky_line, lw=1.8, label="$R\\!=\\!48$ MW trajectory fiber"),
        Line2D([0], [0], marker="*", color="none", mfc="#E0A83B", mec="#232931", ms=6.2, label="Saddle $\\tau_w^{\\star}\\!=\\!1.25$ s"),
        Line2D([0], [0], color=c_mint_edge, lw=1.4, label="$0.495$ Hz design bound"),
    ]
    leg = ax.legend(handles=leg_tw, loc="upper left", bbox_to_anchor=(-0.02, 1.04), fontsize=5.2, frameon=True, fancybox=False)
    _style_3d_legend(leg)
    _save_fig_3d(fig, "sc_fig14b_3d_washout_saddle")

    # 9c) Fig. 14c: Trimmed 2-Panel Bus-315 Export Envelope & ANDES Scheduled-Offset Replays
    samples_t = pd.read_csv(RESULTS_DIR / "terminal_of_envelope_samples.csv")
    envelope_t = pd.read_csv(RESULTS_DIR / "terminal_of_envelope.csv")
    dae_t = pd.read_csv(RESULTS_DIR / "paired_terminal_hourly.csv")
    fig, (env_ax2, tr_ax2) = plt.subplots(1, 2, figsize=(3.50, 1.56), layout="constrained")
    nh_cols = {3: "#7A5978", 4: "#C68B2C", 5: "#488B76", 8: "#23576E"}
    for n_u in (3, 4, 5, 8):
        c_nh = nh_cols[n_u]
        grp_t = samples_t[(samples_t["status"] == "complete") & (samples_t["n_online"] == n_u)].sort_values("export_mw")
        env_ax2.plot(grp_t["export_mw"], grp_t["worst_abs_hz"], marker="o", ms=1.8, lw=0.95, color=c_nh, label=f"$n_h\\!={n_u}$")
        cap_t = envelope_t.loc[envelope_t["hydro_online"].eq(n_u)].iloc[0]
        env_ax2.plot(
            cap_t["max_hvdc_export_mw"],
            cap_t["worst_at_cap_hz"],
            marker="*",
            ms=5.4,
            mfc=c_nh,
            mec="#232931",
            mew=0.42,
            zorder=7,
        )
    env_ax2.axhline(0.485, color=PAL["limit"], ls="--", lw=0.8)
    env_ax2.set(xlim=(12, 47.5), ylim=(0.12, 0.575), xlabel="HVDC Export (MW)", ylabel="Max OF (Hz)")
    env_ax2.legend(fontsize=4.6, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", ncol=2, loc="lower right", columnspacing=0.35, handlelength=1.0)
    _ieee_ax(env_ax2)
    _panel_tag(env_ax2, "(i)", x=0.04, y=0.86)

    nom_t = dae_t.query("direction == 'of' and scale == 1")
    tr_zoom = tr_ax2.inset_axes([0.22, 0.40, 0.47, 0.36])
    for arm_t, lbl_t, col_hex, ls_t in (
        ("cap", "Export cap, $b\\!>\\!0$", "#C68B2C", "-"),
        ("early_off", "Early off", "#B8523E", "--"),
        ("early", "Early sink", "#23576E", "-"),
    ):
        grp_a = nom_t[nom_t["arm"].eq(arm_t)]
        wst_a = grp_a.loc[grp_a["worst_abs_hz"].idxmax()]
        tr_a = pd.read_csv(RESULTS_DIR / "paired_terminal_traces" / wst_a["trace"])
        tr_ax2.plot(tr_a["t_post_s"], tr_a["df_coi_hz"], color=col_hex, ls=ls_t, lw=1.05, label=lbl_t)
        tr_zoom.plot(tr_a["t_post_s"], tr_a["df_coi_hz"], color=col_hex, ls=ls_t, lw=0.95)
    tr_ax2.axhline(0.50, color=PAL["limit"], ls=":", lw=0.85)
    tr_zoom.axhline(0.50, color=PAL["limit"], ls=":", lw=0.75)
    tr_zoom.set(xlim=(0.0, 2.2), ylim=(0.05, 0.60), xticks=[0.0, 1.0, 2.0], yticks=[0.30, 0.50])
    tr_zoom.tick_params(direction="in", labelsize=4.1, length=1.4)
    tr_ax2.set(xlim=(0, 25), ylim=(-0.04, 1.48), xlabel="Post-Block $t$ (s)", ylabel="$\\Delta f_{\\mathrm{COI}}$ (Hz)")
    tr_ax2.legend(fontsize=4.2, loc="upper left", bbox_to_anchor=(0.14, 0.99), ncol=2, columnspacing=0.35, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", handlelength=0.95, borderpad=0.18)
    _ieee_ax(tr_ax2)
    _panel_tag(tr_ax2, "(ii)", x=0.03, y=0.87)
    _save_fig(fig, "sc_fig14c_terminal_replays")

    # =========================================================================
    # 10) NEW Fig. 15c: Multi-Resource Dynamic Power Relay Stack & Wear-Latency Frontier
    # =========================================================================
    rb_dir = RESULTS_DIR / "resource_boundary"
    o9_tr = pd.read_csv(rb_dir / "opt9u0.csv")
    s9_tr = pd.read_csv(RESULTS_DIR / "coordination" / "stage9_0.csv")
    wear_df = pd.read_csv(rb_dir / "wear.csv")
    lag9 = pd.read_csv(rb_dir / "verification.csv").query("up and reserve==9 and offset==0 and scale==1.02").sort_values("delay")
    lag11 = pd.read_csv(rb_dir / "verification.csv").query("up and reserve==11 and offset==0 and scale==1.02").sort_values("delay")
    pr9 = pd.read_csv(rb_dir / "probes.csv").query("reserve==9 and plateau==29")

    fig = plt.figure(figsize=(3.50, 2.55))
    gs_mr = fig.add_gridspec(2, 2, height_ratios=[1.06, 1.0], width_ratios=[1.0, 1.12], hspace=0.40, wspace=0.34)
    fig.subplots_adjust(left=0.145, right=0.975, bottom=0.135, top=0.97)
    ax_rel = fig.add_subplot(gs_mr[0, :])
    ax_wr = fig.add_subplot(gs_mr[1, 0])
    ax_dl = fig.add_subplot(gs_mr[1, 1])

    # Top full-width panel: Three-fault (0-135 s) multi-resource active-power relay stack vs true staged open-loop sum
    t_mr = o9_tr["t"].to_numpy()
    p_dc = np.maximum(o9_tr["runback"].to_numpy(), 0.0)
    p_bat = np.maximum(o9_tr["battery"].to_numpy(), 0.0)
    p_sus = np.maximum(o9_tr["sustained"].to_numpy(), 0.0)
    ax_rel.stackplot(
        t_mr,
        p_sus,
        p_bat,
        p_dc,
        colors=["#EAD29C", "#8EC0AF", "#2B647A"],
        alpha=0.84,
        labels=["$9$-MW sustained", "BESS discharge", "Causal HVDC"],
    )
    ax_rel.plot(t_mr, np.minimum(o9_tr["battery"].to_numpy(), 0.0), color="#488B76", ls=":", lw=0.85)
    p_stage_tot = np.maximum(s9_tr["sustained"].to_numpy(), 0.0) + np.maximum(s9_tr["battery"].to_numpy(), 0.0) + np.maximum(s9_tr["runback"].to_numpy(), 0.0)
    ax_rel.plot(s9_tr["t"], p_stage_tot, color="#B8523E", ls="--", lw=0.95, label="Staged open-loop")
    ax_rel.set_xlim(0.0, 135.0)
    ax_rel.set_ylim(-6.0, 96.0)
    ax_rel.set_xticks([0, 25, 45, 70, 90, 115, 135])
    ax_rel.set_yticks([0, 35, 70])
    ax_rel.set_xlabel("Three-Contingency Train Time $t$ (s)", fontsize=6.0, labelpad=1.0)
    ax_rel.set_ylabel("Support (MW)", fontsize=6.2)
    _ieee_ax(ax_rel)
    _panel_tag(ax_rel, "(i)", x=0.015, y=0.84)
    ax_rel.legend(loc="upper right", bbox_to_anchor=(0.995, 0.99), fontsize=4.5, ncol=2, columnspacing=0.5, handlelength=1.1, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", borderpad=0.18)

    # Bottom-left: Rainflow wear index L_UF vs HVDC plateau (distinct nested markers & B_UF = 3.79 switch labeled)
    w_uf = wear_df[wear_df["up"].astype(bool) & wear_df["ok"].astype(bool)].copy()
    w_uf["L_idx"] = w_uf["wear_mwh"] / 20.0 + w_uf["depth2"]
    w_best = w_uf.groupby(["reserve", "plateau"], as_index=False)["L_idx"].min()
    sub_w11 = w_best[w_best["reserve"] == 11].sort_values("plateau")
    sub_w9 = w_best[w_best["reserve"] == 9].sort_values("plateau")
    ax_wr.plot(sub_w11["plateau"], sub_w11["L_idx"] * 1e2, marker="s", mfc="#FFFFFF", mew=0.95, ms=4.2, lw=1.15, ls="--", color="#488B76", label="$R\\!=\\!11$ MW", zorder=4)
    ax_wr.plot(sub_w9["plateau"], sub_w9["L_idx"] * 1e2, marker="o", mfc="#23576E", mec="#FFFFFF", mew=0.55, ms=3.0, lw=1.1, color="#23576E", label="$R\\!=\\!9$ MW", zorder=5)
    ax_wr.axhspan(0.0, 3.70, color="#F5E4DF", alpha=0.70)
    ax_wr.axhline(3.7906, color="#C68B2C", ls="--", lw=0.85, label="$B_{\\mathrm{UF}}\\!=\\!3.79$")
    ax_wr.axhline(3.70, color="#A64434", ls=":", lw=0.85)
    ax_wr.text(27.0, 3.672, "Infeasible $\\leq\\!3.70$", fontsize=4.35, color="#A64434", fontweight="bold")
    ax_wr.set_xlim(26.3, 33.7)
    ax_wr.set_ylim(3.66, 3.895)
    ax_wr.set_xticks([27, 29, 31, 33])
    ax_wr.set_yticks([3.70, 3.79, 3.86])
    ax_wr.set_xlabel("DC Plateau (MW)", fontsize=5.9, labelpad=1.0)
    ax_wr.set_ylabel("Wear $10^2 L_{\\mathrm{UF}}$", fontsize=6.0)
    _ieee_ax(ax_wr)
    _panel_tag(ax_wr, "(ii)", x=0.04, y=0.87)
    ax_wr.legend(loc="upper right", fontsize=4.25, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", handlelength=1.0, borderpad=0.18, labelspacing=0.22)

    # Bottom-right: Coupled Reserve (9 vs 11 MW) & HVDC Latency Breakdown with 125-ms Reduced-vs-DAE Counterexample Zone
    ax_dl.axvspan(108.0, 142.0, color="#F6EEDB", alpha=0.72)
    ax_dl.plot(lag9["delay"] * 1e3, lag9["peak"], color="#23576E", lw=1.15, label="Red. $9$ MW")
    if len(lag11) > 0:
        ax_dl.plot(lag11["delay"] * 1e3, lag11["peak"], color="#488B76", ls="--", lw=1.0, label="Red. $11$ MW")
    ax_dl.scatter(pr9["delay"] * 1e3, pr9["peak"], s=17, marker="s", facecolor="#FFFFFF", edgecolor="#B8523E", linewidth=0.95, zorder=6, label="ANDES $9$ MW")
    ax_dl.axhline(0.495, ls=":", color="#A64434", lw=0.9)
    ax_dl.text(125.0, 0.365, "$125$ ms\nDAE breach", ha="center", fontsize=4.35, color="#9A6519", fontweight="bold")
    ax_dl.set_xlim(0.0, 180.0)
    ax_dl.set_ylim(0.34, 0.59)
    ax_dl.set_xticks([0, 50, 100, 150])
    ax_dl.set_xlabel("HVDC Delay $\\delta$ (ms)", fontsize=5.9, labelpad=1.0)
    ax_dl.set_ylabel("UF $|\\Delta f_{\\max}|$ (Hz)", fontsize=6.0)
    _ieee_ax(ax_dl)
    _panel_tag(ax_dl, "(iii)", x=0.04, y=0.85)
    ax_dl.legend(loc="upper left", bbox_to_anchor=(0.17, 0.98), fontsize=4.35, frameon=True, facecolor="#FFFFFF", edgecolor="#D2D7DC", handlelength=0.95)
    _save_fig(fig, "sc_fig15c_multiresource_relay_wear")


def main() -> None:
    verify_copyright_lock(CAPSULE_DIR, quiet=False)
    make_single_column_ieee_figures()
    generate_latex_tables_and_macros()
    pdf_count = len(list(FIG_DIR.glob("sc_fig*.pdf")))
    tex_count = len(list(TAB_DIR.glob("*.tex")))
    print(f"[TMSD] Reproduced {pdf_count} publication figure panels in: {FIG_DIR}")
    print(f"[TMSD] Reproduced {tex_count} LaTeX tables and metric macros in: {TAB_DIR}")


if __name__ == "__main__":
    main()
