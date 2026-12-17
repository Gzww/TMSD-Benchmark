# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
import functools
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from src.hydro_ibr_grid.analytical_bounds import load_grid_params

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hydro_ibr_grid._data_store import load_rts_gmlc  # noqa: E402


@dataclass(frozen=True)
class RTSGSCRReport:
    """Multi-infeed Generalized Short-Circuit Ratio (gSCR) audit on 73-bus RTS-GMLC."""

    n_hydro_online: int
    gfm_share: float
    gscr: float
    min_single_bus_scr: float
    weakest_bus_id: int
    n_gfl_buses: int
    is_gscr_safe: bool
    bus_escr_map: dict[int, float]


@functools.lru_cache(maxsize=1)
def _cached_rts_tables() -> tuple[np.ndarray, tuple[int, ...], pd.DataFrame, pd.DataFrame]:
    rts = load_rts_gmlc()
    bus_df = rts["bus"].sort_values("Bus ID").reset_index(drop=True)
    branch_df = rts["branch"].copy()
    gen_df = rts["gen"].copy()

    bus_ids = [int(b) for b in bus_df["Bus ID"].tolist()]
    idx_map = {b: i for i, b in enumerate(bus_ids)}
    n_bus = len(bus_ids)
    y_bus = np.zeros((n_bus, n_bus), dtype=complex)

    for _, row in branch_df.iterrows():
        i = idx_map[int(row["From Bus"])]
        j = idx_map[int(row["To Bus"])]
        r = float(row["R"])
        x = float(row["X"])
        b_sh = float(row["B"])
        tap = float(row["Tr Ratio"])
        if tap <= 0.0:
            tap = 1.0
        z = complex(r, x)
        if abs(z) < 1e-8:
            z = complex(0.0, 1e-4)
        y_series = 1.0 / z
        y_sh = 0.5j * b_sh

        y_bus[i, i] += (y_series + y_sh) / (tap * tap)
        y_bus[j, j] += y_series + y_sh
        y_bus[i, j] -= y_series / tap
        y_bus[j, i] -= y_series / tap

    # Include fixed bus shunts (100-MVA system base)
    for i, row in bus_df.iterrows():
        g_pu = float(row["MW Shunt G"]) / 100.0
        b_pu = float(row["MVAR Shunt B"]) / 100.0
        y_bus[i, i] += complex(g_pu, b_pu)

    return y_bus, tuple(bus_ids), gen_df, bus_df


def build_rts_gmlc_admittance() -> tuple[np.ndarray, list[int], pd.DataFrame]:
    """Construct the exact 73x73 complex AC bus admittance matrix Y_bus of GridMod/RTS-GMLC (100-MVA base)."""
    y_bus, bus_ids, gen_df, _ = _cached_rts_tables()
    return y_bus.copy(), list(bus_ids), gen_df.copy()


def compute_multi_infeed_gscr(
    n_hydro_online: int,
    gfm_share: float = 0.30,
    ibr_loading_factor: float = 0.55,
    gscr_crit: float | None = None,
    area_filter: int | None = None,
    params=None,
) -> RTSGSCRReport:
    """
    Compute Dong-Xin multi-infeed Generalized Short-Circuit Ratio (gSCR) across utility WIND/PV
    collector stations on the 73-bus RTS-GMLC network via Schur-complement Kron reduction.

    Physical model:
      - 73 HV transmission buses interconnected by 120 AC branches (100-MVA base), using exact
        inductive branch susceptances B_ij = -Im(Y_bus[i, j]) > 0.
      - Synchronous backbone during midday peak shaving: `n_hydro_online` of the 19 RTS-GMLC HYDRO units
        (authentic Unit X = 0.28 p.u. + Transformer X = 0.10 p.u. on 53-MVA base), 1 run-of-river hydro unit
        (53 MVA, x_tot = 0.38 p.u.), and 3 synchronous condensers (120 MVA effective transient rating each,
        x'_d + x_tr = 0.32 p.u.).
      - Each utility WIND/PV bus k connects its MV collector bus (index 73 + m) to HV bus k through
        station step-up & collector reactance x_col = 0.16 p.u. (on station MVA rating).
      - Fraction `kappa_gfm` of each station operates in voltage-source GFM mode (internal virtual reactance
        x_vsg = 0.22 p.u. at the MV collector bus), while `(1 - kappa_gfm) * ibr_loading_factor` operates
        as active GFL power injection requiring PLL synchronizing strength.
    """
    params = params or load_grid_params()
    crit = float(gscr_crit) if gscr_crit is not None else params.gscr_crit

    y_bus, bus_ids_tup, gen_df, _ = _cached_rts_tables()
    bus_ids = list(bus_ids_tup)
    idx_map = {b: i for i, b in enumerate(bus_ids)}
    n_hv = len(bus_ids)

    # Susceptance network Laplacian B_hv from exact off-diagonal branch susceptances B_ij = Im(Y_bus[i, j])
    b_hv = np.zeros((n_hv, n_hv), dtype=float)
    for i in range(n_hv):
        for j in range(n_hv):
            if i != j:
                # Off-diagonal Y_bus[i, j] = -1 / (R + jX) = (-R + jX) / (R^2 + X^2), so Im(Y_bus[i, j]) >= 0
                bij = max(float(np.imag(y_bus[i, j])), 0.0)
                if bij > 0.0:
                    b_hv[i, j] = -bij
                    b_hv[i, i] += bij

    # Select online HYDRO units deterministically distributed across Areas 1, 2, 3 (round-robin across hydro buses)
    hydro_units = gen_df[gen_df["Unit Type"] == "HYDRO"].sort_values(["Bus ID", "GEN UID"]).reset_index(drop=True)
    n_tot_h = len(hydro_units)
    n_on = int(np.clip(n_hydro_online, 0, n_tot_h))

    by_bus_groups = [grp.index.tolist() for _, grp in hydro_units.groupby("Bus ID", sort=True)]
    interleaved_order: list[int] = []
    max_len = max(len(g) for g in by_bus_groups)
    for r in range(max_len):
        for g in by_bus_groups:
            if r < len(g):
                interleaved_order.append(g[r])

    for u_idx in interleaved_order[:n_on]:
        urow = hydro_units.iloc[u_idx]
        b_idx = idx_map[int(urow["Bus ID"])]
        s_mva = max(float(urow["Base MVA"]), float(urow["PMax MW"]))
        x_tot = max(float(urow["Unit X p.u."]) + float(urow["Transformer X p.u."]), 0.25)
        b_hv[b_idx, b_idx] += (s_mva / 100.0) / x_tot

    # Run-of-river hydro (53 MVA, x_tot = 0.38 p.u.) + 3 synchronous condensers (120 MVA, x_tot = 0.32 p.u. each)
    for _, rrow in gen_df[gen_df["Unit Type"] == "ROR"].iterrows():
        b_idx = idx_map[int(rrow["Bus ID"])]
        b_hv[b_idx, b_idx] += (53.0 / 100.0) / 0.38

    for _, scrow in gen_df[gen_df["Unit Type"] == "SYNC_COND"].iterrows():
        b_idx = idx_map[int(scrow["Bus ID"])]
        b_hv[b_idx, b_idx] += (120.0 / 100.0) / 0.32

    # Utility-scale WIND + PV collector stations (18 HV buses across RTS-GMLC, optionally filtered by area 1..3)
    ibr_df = gen_df[gen_df["Unit Type"].isin(["WIND", "PV"])].copy()
    if area_filter is not None:
        ibr_df = ibr_df[(ibr_df["Bus ID"].astype(int) // 100) == int(area_filter)]
        if ibr_df.empty:
            raise ValueError(f"No utility WIND/PV stations found in area_filter={area_filter}")

    ibr_by_bus = ibr_df.groupby("Bus ID")["PMax MW"].sum().sort_index()
    ibr_hv_buses = [int(b) for b in ibr_by_bus.index.tolist()]
    s_ibr_pu = np.asarray([float(ibr_by_bus[b]) / 100.0 for b in ibr_hv_buses], dtype=float)
    n_ibr = len(ibr_hv_buses)

    kappa = float(np.clip(gfm_share, 0.0, 0.95))
    load_fac = float(np.clip(ibr_loading_factor, 0.10, 1.0))

    # Build extended (n_hv + n_ibr) susceptance matrix [B_HH, B_HC; B_CH, B_CC]
    x_col_station_pu = 0.16
    b_col = s_ibr_pu / x_col_station_pu
    b_gfm = (kappa * s_ibr_pu) / params.x_gfm_vsg_pu

    b_hh = b_hv.copy()
    b_hc = np.zeros((n_hv, n_ibr), dtype=float)
    for m, hv_bus in enumerate(ibr_hv_buses):
        hv_i = idx_map[hv_bus]
        b_hh[hv_i, hv_i] += b_col[m]
        b_hc[hv_i, m] = -b_col[m]

    b_cc = np.diag(b_col + b_gfm)
    # Kron reduction of HV transmission nodes onto MV renewable collector buses:
    # B_red = B_CC - B_CH @ B_HH^{-1} @ B_HC  (strictly SPD since B_HH is grounded SPD)
    b_hh_inv_hc = np.linalg.solve(b_hh, b_hc)
    b_red = b_cc - b_hc.T @ b_hh_inv_hc
    b_red = 0.5 * (b_red + b_red.T)

    p_gfl_pu = np.maximum((1.0 - kappa) * load_fac * s_ibr_pu, 1e-4)
    inv_sqrt_p = np.diag(1.0 / np.sqrt(p_gfl_pu))
    w_sym = inv_sqrt_p @ b_red @ inv_sqrt_p
    eigvals = np.linalg.eigvalsh(0.5 * (w_sym + w_sym.T))
    gscr_val = float(max(eigvals[0], 1e-4))

    # Per-bus Equivalent Short-Circuit Ratio ESCR_k = [sum_j |Z_red_kj| P_gfl_j]^{-1}
    z_red = np.linalg.inv(b_red)
    escr_vec = 1.0 / np.maximum(np.abs(z_red) @ p_gfl_pu, 1e-6)
    single_scr_vec = np.diag(b_red) / p_gfl_pu
    weak_idx = int(np.argmin(escr_vec))
    escr_map = {ibr_hv_buses[m]: round(float(escr_vec[m]), 4) for m in range(n_ibr)}

    return RTSGSCRReport(
        n_hydro_online=n_on,
        gfm_share=kappa,
        gscr=round(gscr_val, 4),
        min_single_bus_scr=round(float(np.min(single_scr_vec)), 4),
        weakest_bus_id=ibr_hv_buses[weak_idx],
        n_gfl_buses=n_ibr,
        is_gscr_safe=bool(gscr_val >= crit),
        bus_escr_map=escr_map,
    )
