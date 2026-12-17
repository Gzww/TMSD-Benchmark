# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from src.hydro_ibr_grid.andes_rts_runner import (
    build_rts73_andes_system,
    run_andes_rts_contingency,
)
from src.hydro_ibr_grid.hygov_dual_extremum import HydroDispatchState
from src.hydro_ibr_grid.network_gscr import compute_multi_infeed_gscr
from src.types import ReserveBudget

CAPSULE_DIR = Path(__file__).resolve().parents[2]
from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()


def build_stability_screen_jobs() -> list[dict[str, Any]]:
    """Build the 3 x 3 operating-point grid straddling the adopted gSCR threshold."""
    jobs: list[dict[str, Any]] = []
    for n_hydro in (1, 2, 3, 5):
        for gfm_share in (0.09, 0.10, 0.11, 0.30, 0.50):
            report = compute_multi_infeed_gscr(n_hydro_online=n_hydro, gfm_share=gfm_share)
            jobs.append(
                {
                    "n_hydro_rts19": n_hydro,
                    "gfm_share": gfm_share,
                    "gscr": report.gscr,
                    "is_gscr_safe": report.is_gscr_safe,
                }
            )
    return jobs


def run_andes_eigenvalue_screen(job: dict[str, Any]) -> dict[str, Any]:
    """Run ANDES small-signal eigenvalue screening for one operating point."""
    t0 = time.perf_counter()
    ss = build_rts73_andes_system(
        n_hydro_online=int(job["n_hydro_rts19"]),
        n_hydro_total_ref=19,
        q0_pu=0.86,
        tw_rated_s=2.0,
        gfm_share=float(job["gfm_share"]),
        bess_soc0=0.55,
        bess_energy_mwh=50.0,
    )
    ss.TDS.init()
    ss.TDS.itm_step()
    a_state = ss.EIG.calc_As(dense=True)
    eigenvalues, _ = ss.EIG.calc_eig(a_state)
    freq_hz = np.abs(eigenvalues.imag) / (2.0 * np.pi)
    damping_pct = -eigenvalues.real / np.maximum(np.abs(eigenvalues), 1e-12) * 100.0
    mode_mask = (freq_hz >= 0.1) & (freq_hz <= 5.0)
    unstable_mask = eigenvalues.real > 1e-6
    return {
        **job,
        "n_modes_0p1_5hz": int(np.sum(mode_mask)),
        "unstable_mode_count": int(np.sum(unstable_mask)),
        "unstable_mode_count_0p1_5hz": int(np.sum(unstable_mask & mode_mask)),
        "worst_real_part": float(np.max(eigenvalues.real[mode_mask])) if np.any(mode_mask) else 0.0,
        "min_damping_pct": float(np.min(damping_pct[mode_mask])) if np.any(mode_mask) else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_andes_stability_tds_case(
    job: dict[str, Any],
    area3_localized: bool,
) -> dict[str, Any]:
    """Run one 12-s nonlinear stability stress case at a global or Area-3 location."""
    location = "area3" if area3_localized else "global"
    scenario = f"stability_n{int(job['n_hydro_rts19'])}_k{float(job['gfm_share']):.2f}_{location}"
    trace = run_andes_rts_contingency(
        scenario_name=scenario,
        hydro=HydroDispatchState(
            n_online=int(job["n_hydro_rts19"]),
            n_total=19,
            q0_per_unit_pu=0.86,
            tw_rated_s=2.0,
        ),
        ibr_budget=ReserveBudget(sustained_mw=25.0, fast_impulse_mws=110.0, energy_mwh=50.0),
        bess_soc0=0.55,
        delta_p_dist_pu=-0.10,
        gfm_share=float(job["gfm_share"]),
        post_horizon_s=12.0,
        area3_localized=area3_localized,
    )
    return {
        **job,
        "scenario_name": scenario,
        "area3_localized": area3_localized,
        "tds_busted": trace.tds_busted,
        "tds_error_msg": trace.tds_error_msg or "none",
        "max_rotor_angle_spread_deg": trace.max_rotor_angle_spread_deg,
        "v_min_73bus_pu": trace.v_min_73bus_pu,
        "pll_freq_dev_peak_hz": trace.pll_freq_dev_peak_hz,
        "first_extremum_hz": trace.first_extremum_hz,
        "second_extremum_hz": trace.second_extremum_hz,
        "elapsed_s": trace.elapsed_s,
        "csv_path": trace.csv_path,
    }


def _group_stability_rows(df: pd.DataFrame, group_cols: list[str]) -> dict[str, dict[str, float | int]]:
    out: dict[str, dict[str, float | int]] = {}
    for key, sub in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        label = "|".join(str(value) for value in key)
        out[label] = {
            "n_cases": int(len(sub)),
            "busted_cases": int(sub["tds_busted"].astype(bool).sum()),
            "max_rotor_angle_spread_deg": round(float(sub["max_rotor_angle_spread_deg"].max()), 3),
            "min_voltage_pu": round(float(sub["v_min_73bus_pu"].min()), 4),
            "max_pll_slip_hz": round(float(sub["pll_freq_dev_peak_hz"].max()), 5),
        }
    return out


def summarize_stability_screen(
    eigen_df: pd.DataFrame,
    tds_df: pd.DataFrame,
) -> dict[str, Any]:
    """Summarize eigenvalue and nonlinear stress screening around gSCR = 1.45."""
    if len(eigen_df) == 0 or len(tds_df) == 0:
        raise ValueError("Eigenvalue and time-domain screens must both be non-empty")
    spearman = eigen_df["gscr"].corr(eigen_df["min_damping_pct"], method="spearman")
    eigen_group: dict[str, dict[str, float | int]] = {}
    for safe, sub in eigen_df.groupby("is_gscr_safe"):
        eigen_group["safe" if bool(safe) else "unsafe"] = {
            "n_cases": int(len(sub)),
            "unstable_cases": int((sub["unstable_mode_count"] > 0).sum()),
            "min_damping_pct": round(float(sub["min_damping_pct"].min()), 4),
            "max_worst_real_part": round(float(sub["worst_real_part"].max()), 6),
        }
    return {
        "eigenvalue": {
            "n_cases": int(len(eigen_df)),
            "unstable_cases": int((eigen_df["unstable_mode_count"] > 0).sum()),
            "gscr_damping_spearman": None if pd.isna(spearman) else round(float(spearman), 4),
            "by_gscr_screen": eigen_group,
        },
        "time_domain": {
            "n_cases": int(len(tds_df)),
            "busted_cases": int(tds_df["tds_busted"].astype(bool).sum()),
            "max_rotor_angle_spread_deg": round(float(tds_df["max_rotor_angle_spread_deg"].max()), 3),
            "by_gscr_screen": _group_stability_rows(tds_df, ["is_gscr_safe"]),
            "by_location": _group_stability_rows(tds_df, ["area3_localized"]),
        },
        "scope": (
            "Screening/correlation study around the adopted gSCR threshold. The ANDES reduced network "
            "uses six hydro slots and six converter slots, so it is not a topology-matched calibration "
            "of gSCR=1.45."
        ),
    }


def fit_dynamic_stress_surrogate(
    csv_path: Path | None = None,
) -> dict[str, Any]:
    """Fit a conservative linear Area-3 stress surrogate to the ANDES TDS screen."""
    path = csv_path or (RESULTS_DIR / "stability_tds_screen.csv")
    df = pd.read_csv(path)
    area3 = df[df["area3_localized"].astype(bool)].copy()
    if area3.empty:
        raise ValueError("No Area-3 TDS cases available for surrogate fitting")
    n_hydro = area3["n_hydro_rts19"].to_numpy(float)
    gfm_share = area3["gfm_share"].to_numpy(float)
    features = np.column_stack([np.ones(len(area3)), n_hydro, n_hydro**2, gfm_share])
    targets = {
        "v_min_pu": area3["v_min_73bus_pu"].to_numpy(float),
        "pll_slip_hz": area3["pll_freq_dev_peak_hz"].to_numpy(float),
        "rotor_angle_spread_deg": area3["max_rotor_angle_spread_deg"].to_numpy(float),
    }
    coefficients: dict[str, np.ndarray] = {}
    r2: dict[str, float] = {}
    max_residual: dict[str, float] = {}
    for name, target in targets.items():
        coef, _, _, _ = np.linalg.lstsq(features, target, rcond=None)
        pred = features @ coef
        ss_res = float(np.sum((target - pred) ** 2))
        ss_tot = float(np.sum((target - np.mean(target)) ** 2))
        coefficients[name] = coef
        r2[name] = 1.0 - ss_res / max(ss_tot, 1e-12)
        max_residual[name] = float(np.max(np.abs(target - pred)))
    return {
        "coefficients": coefficients,
        "r2": r2,
        "max_residual": max_residual,
        "n_hydro_range": [float(area3["n_hydro_rts19"].min()), float(area3["n_hydro_rts19"].max())],
        "gfm_share_range": [float(area3["gfm_share"].min()), float(area3["gfm_share"].max())],
        "n_cases": int(len(area3)),
    }


def predict_dynamic_stress(
    model: dict[str, Any],
    n_hydro: int,
    gfm_share: float,
) -> dict[str, float]:
    """Predict Area-3 stress, clipping extrapolation to the screened operating range."""
    n_clip = float(np.clip(n_hydro, model["n_hydro_range"][0], model["n_hydro_range"][1]))
    g_clip = float(np.clip(gfm_share, model["gfm_share_range"][0], model["gfm_share_range"][1]))
    x = np.array([1.0, n_clip, n_clip**2, g_clip])
    center = {name: float(x @ coef) for name, coef in model["coefficients"].items()}
    residual = model.get("max_residual", {})
    return {
        **center,
        "v_min_lower_pu": center["v_min_pu"] - float(residual.get("v_min_pu", 0.0)),
        "pll_slip_upper_hz": center["pll_slip_hz"] + float(residual.get("pll_slip_hz", 0.0)),
        "rotor_angle_upper_deg": center["rotor_angle_spread_deg"] + float(residual.get("rotor_angle_spread_deg", 0.0)),
        "extrapolated": bool(n_hydro < model["n_hydro_range"][0] or n_hydro > model["n_hydro_range"][1] or gfm_share < model["gfm_share_range"][0] or gfm_share > model["gfm_share_range"][1]),
    }


def dynamic_stress_safe(
    metrics: dict[str, float],
    v_min_threshold: float = 0.85,
    pll_slip_threshold_hz: float = 1.0,
    rotor_angle_threshold_deg: float = 120.0,
) -> bool:
    """Apply explicit ANDES-screened dynamic stress limits."""
    return bool(
        metrics.get("v_min_lower_pu", metrics["v_min_pu"]) >= v_min_threshold
        and metrics.get("pll_slip_upper_hz", metrics["pll_slip_hz"]) <= pll_slip_threshold_hz
        and metrics.get("rotor_angle_upper_deg", metrics["rotor_angle_spread_deg"]) <= rotor_angle_threshold_deg
    )


def load_or_run_stability_screen(force_rerun: bool = False) -> dict[str, Any]:
    """Load cached stability-screen artifacts, or execute the full eigenvalue + TDS grid."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    eig_path = RESULTS_DIR / "stability_eigenvalue_screen.csv"
    tds_path = RESULTS_DIR / "stability_tds_screen.csv"
    summary_path = RESULTS_DIR / "stability_screen_summary.json"
    if not force_rerun and eig_path.exists() and tds_path.exists() and summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    jobs = build_stability_screen_jobs()
    eig_rows = [run_andes_eigenvalue_screen(job) for job in jobs]
    tds_rows = [
        run_andes_stability_tds_case(job, area3_localized=area3)
        for job in jobs
        for area3 in (False, True)
    ]
    eigen_df = pd.DataFrame(eig_rows)
    tds_df = pd.DataFrame(tds_rows)
    eigen_df.to_csv(eig_path, index=False)
    tds_df.to_csv(tds_path, index=False)
    summary = summarize_stability_screen(eigen_df, tds_df)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
