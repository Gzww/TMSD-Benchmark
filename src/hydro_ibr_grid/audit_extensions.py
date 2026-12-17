# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

import os
import platform
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
import scipy

from src.hydro_ibr_grid import network_gscr
from src.hydro_ibr_grid.analytical_bounds import (
    evaluate_analytical_extrema,
    load_grid_params,
)
from src.hydro_ibr_grid.hygov_dual_extremum import HydroDispatchState, frequency_violation_regime
from src.types import ReserveBudget


def _reserve_levels(direction: str) -> dict[str, float]:
    if direction == "underfreq":
        return {"low": 18.0, "nominal": 60.0, "high": 120.0}
    if direction == "overfreq":
        return {"low": 0.720, "nominal": 0.940, "high": 0.980}
    raise ValueError(f"Invalid direction {direction!r}")


def _direction_defaults(direction: str) -> dict[str, float]:
    if direction == "underfreq":
        return {
            "base_dist_pu": -0.215,
            "q0_pu": 0.86,
            "sustained_mw": 42.0,
            "energy_mwh": 50.0,
        }
    if direction == "overfreq":
        return {
            "base_dist_pu": 0.153,
            "q0_pu": 0.86,
            "sustained_mw": 20.0,
            "energy_mwh": 10.0,
        }
    raise ValueError(f"Invalid direction {direction!r}")


def build_cross_condition_jobs() -> list[dict[str, Any]]:
    """Build the factorial GFM-share/disturbance/reserve audit grid."""
    jobs: list[dict[str, Any]] = []
    for direction in ("underfreq", "overfreq"):
        defaults = _direction_defaults(direction)
        levels = _reserve_levels(direction)
        for n_hydro in (2, 5, 8, 12, 19):
            for gfm_share in (0.0, 0.10, 0.30, 0.50):
                for disturbance_scale in (0.5, 1.0, 1.5):
                    for reserve_level, reserve_value in levels.items():
                        jobs.append(
                            {
                                "direction": direction,
                                "n_hydro_rts19": n_hydro,
                                "gfm_share": gfm_share,
                                "disturbance_scale": disturbance_scale,
                                "reserve_level": reserve_level,
                                "dist_pu": defaults["base_dist_pu"] * disturbance_scale,
                                "fast_impulse_mws": reserve_value if direction == "underfreq" else 55.0,
                                "bess_soc0": 0.55 if direction == "underfreq" else reserve_value,
                                "q0_pu": defaults["q0_pu"],
                                "sustained_mw": defaults["sustained_mw"],
                                "energy_mwh": defaults["energy_mwh"],
                            }
                        )
    return jobs


def build_boundary_conditions() -> list[dict[str, Any]]:
    """Build operating conditions for targeted critical-disturbance boundary refinement."""
    jobs: list[dict[str, Any]] = []
    for direction in ("underfreq", "overfreq"):
        defaults = _direction_defaults(direction)
        levels = _reserve_levels(direction)
        for audit_split, n_levels in (("calibration", (3, 8, 19)), ("validation", (1, 2, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 17, 18))):
            for n_hydro in n_levels:
                for reserve_level, reserve_value in levels.items():
                    jobs.append(
                        {
                            "direction": direction,
                            "n_hydro_rts19": n_hydro,
                            "gfm_share": 0.30,
                            "reserve_level": reserve_level,
                            "audit_split": audit_split,
                            "fast_impulse_mws": reserve_value if direction == "underfreq" else 55.0,
                            "bess_soc0": 0.55 if direction == "underfreq" else reserve_value,
                            "q0_pu": defaults["q0_pu"],
                            "sustained_mw": defaults["sustained_mw"],
                            "energy_mwh": defaults["energy_mwh"],
                        }
                    )
    return jobs


def _classify_three_regime(
    worst_abs_hz: float,
    dominant_event: str,
    gscr: float,
    params: Any,
) -> tuple[bool, str, bool]:
    frequency_safe = bool(worst_abs_hz <= params.df_max_hz)
    if gscr < params.gscr_crit:
        return False, "Regime_III_LowGSCR", frequency_safe
    if frequency_safe:
        return True, "Safe", True
    regime = frequency_violation_regime(dominant_event)
    return False, regime, False


def evaluate_three_regime_point(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    delta_p_dist_pu: float,
    gfm_share: float,
) -> dict[str, Any]:
    """Evaluate the complete reduced three-regime point pipeline, including gSCR."""
    params = load_grid_params()
    gscr_report = network_gscr.compute_multi_infeed_gscr(
        n_hydro_online=hydro.n_online,
        gfm_share=gfm_share,
        gscr_crit=params.gscr_crit,
        params=params,
    )
    prediction = evaluate_analytical_extrema(
        hydro=hydro,
        ibr_budget=ibr_budget,
        bess_soc=bess_soc,
        delta_p_dist_pu=delta_p_dist_pu,
        params=params,
    )
    is_safe, regime, frequency_safe = _classify_three_regime(
        prediction.worst_abs_hz,
        prediction.dominant_event,
        gscr_report.gscr,
        params,
    )
    return {
        "gscr": gscr_report.gscr,
        "is_gscr_safe": gscr_report.is_gscr_safe,
        "ext1_hz": prediction.events.first_hz,
        "ext2_hz": prediction.events.second_hz,
        "worst_abs_hz": prediction.worst_abs_hz,
        "dominance_gap_hz": prediction.events.gap_hz,
        "dominant_event": prediction.dominant_event,
        "frequency_safe": frequency_safe,
        "is_safe": is_safe,
        "regime": regime,
        "tw_eff_s": prediction.tw_eff_s,
        "h_sys_s": prediction.h_sys_s,
    }


def _as_bool(series: pd.Series) -> np.ndarray:
    return series.astype(str).str.lower().isin(["true", "1"]).to_numpy(dtype=bool)


def compute_safety_metrics(
    df: pd.DataFrame,
    truth_safe_col: str = "truth_safe",
    pred_safe_col: str = "prop_safe",
    truth_worst_col: str = "truth_worst_hz",
    pred_worst_col: str = "prop_worst_hz",
) -> dict[str, float | int]:
    """Compute confusion, excursion-error, and signed-bias metrics for one predictor."""
    if len(df) == 0:
        return {
            "n_total": 0,
            "n_unsafe_truth": 0,
            "n_safe_truth": 0,
            "false_safe_count": 0,
            "false_safe_rate_pct": 0.0,
            "false_alarm_count": 0,
            "false_alarm_rate_pct": 0.0,
            "classification_acc_pct": 0.0,
            "mae_worst_hz": 0.0,
            "rmse_worst_hz": 0.0,
            "signed_bias_hz": 0.0,
            "max_abs_error_hz": 0.0,
        }

    truth_safe = _as_bool(df[truth_safe_col])
    pred_safe = _as_bool(df[pred_safe_col])
    truth_worst = df[truth_worst_col].to_numpy(dtype=float)
    pred_worst = df[pred_worst_col].to_numpy(dtype=float)
    unsafe = ~truth_safe
    safe = truth_safe
    false_safe = int(np.sum(pred_safe & unsafe))
    false_alarm = int(np.sum((~pred_safe) & safe))
    errors = pred_worst - truth_worst

    return {
        "n_total": int(len(df)),
        "n_unsafe_truth": int(np.sum(unsafe)),
        "n_safe_truth": int(np.sum(safe)),
        "false_safe_count": false_safe,
        "false_safe_rate_pct": round(100.0 * false_safe / max(int(np.sum(unsafe)), 1), 2),
        "false_alarm_count": false_alarm,
        "false_alarm_rate_pct": round(100.0 * false_alarm / max(int(np.sum(safe)), 1), 2),
        "classification_acc_pct": round(100.0 * float(np.mean(pred_safe == truth_safe)), 2),
        "mae_worst_hz": round(float(np.mean(np.abs(errors))), 6),
        "rmse_worst_hz": round(float(np.sqrt(np.mean(errors**2))), 6),
        "signed_bias_hz": round(float(np.mean(errors)), 6),
        "max_abs_error_hz": round(float(np.max(np.abs(errors))), 6),
    }


def summarize_boundary_band(
    df: pd.DataFrame,
    band_hz: float = 0.02,
    limit_hz: float = 0.50,
) -> dict[str, dict[str, float | int]]:
    """Audit predictions only for nonlinear truths within ``band_hz`` of the frequency limit."""
    if band_hz < 0.0:
        raise ValueError("band_hz must be non-negative")
    near = df[np.abs(df["truth_worst_hz"].to_numpy(dtype=float) - limit_hz) <= band_hz]
    out: dict[str, dict[str, float | int]] = {}
    for direction in sorted(near["direction"].unique()):
        out[str(direction)] = compute_safety_metrics(near[near["direction"] == direction])
    return out


def summarize_guard_bands(
    df: pd.DataFrame,
    guards_hz: tuple[float, ...] = (0.0, 0.005, 0.010, 0.015, 0.020),
    limit_hz: float = 0.50,
) -> list[dict[str, float | int]]:
    """Quantify the false-safe/false-alarm tradeoff of an explicit frequency guard band."""
    truth_safe = _as_bool(df["truth_safe"])
    base_safe = _as_bool(df["prop_safe"])
    pred_worst = df["prop_worst_hz"].to_numpy(dtype=float)
    unsafe = ~truth_safe
    safe = truth_safe
    rows: list[dict[str, float | int]] = []
    for guard in guards_hz:
        if guard < 0.0:
            raise ValueError("guard bands must be non-negative")
        guarded_safe = base_safe & (pred_worst <= limit_hz - guard + 1e-12)
        false_safe = int(np.sum(guarded_safe & unsafe))
        false_alarm = int(np.sum((~guarded_safe) & safe))
        rows.append(
            {
                "guard_mhz": round(float(guard) * 1e3, 1),
                "n_total": int(len(df)),
                "n_unsafe_truth": int(np.sum(unsafe)),
                "n_safe_truth": int(np.sum(safe)),
                "false_safe_count": false_safe,
                "false_safe_rate_pct": round(100.0 * false_safe / max(int(np.sum(unsafe)), 1), 2),
                "false_alarm_count": false_alarm,
                "false_alarm_rate_pct": round(100.0 * false_alarm / max(int(np.sum(safe)), 1), 2),
                "classification_acc_pct": round(100.0 * float(np.mean(guarded_safe == truth_safe)), 2),
            }
        )
    return rows


def select_guard_and_validate(
    df: pd.DataFrame,
    guards_hz: tuple[float, ...] = (0.0, 0.005, 0.010, 0.015, 0.020),
    limit_hz: float = 0.50,
    split_col: str = "audit_split",
    calibration_label: str = "calibration",
    validation_label: str = "validation",
) -> dict[str, Any]:
    """Select the smallest zero-false-safe guard on calibration data and evaluate held-out data."""
    calibration = df[df[split_col] == calibration_label]
    validation = df[df[split_col] == validation_label]
    if calibration.empty or validation.empty:
        raise ValueError("Both calibration and validation splits must be non-empty")
    calibration_curve = summarize_guard_bands(calibration, guards_hz=guards_hz, limit_hz=limit_hz)
    eligible = [row for row in calibration_curve if row["false_safe_count"] == 0]
    selected = min(eligible, key=lambda row: float(row["guard_mhz"])) if eligible else calibration_curve[-1]
    selected_guard_hz = float(selected["guard_mhz"]) / 1e3
    validation_metrics = summarize_guard_bands(
        validation,
        guards_hz=(selected_guard_hz,),
        limit_hz=limit_hz,
    )[0]
    return {
        "calibration": calibration_curve,
        "selected_guard_mhz": float(selected["guard_mhz"]),
        "validation": validation_metrics,
    }


def _evaluate_with_components(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    delta_p_dist_pu: float,
    gfm_share: float,
) -> tuple[dict[str, Any], dict[str, float]]:
    t0 = time.perf_counter()
    params = load_grid_params()
    t1 = time.perf_counter()
    gscr_report = network_gscr.compute_multi_infeed_gscr(
        n_hydro_online=hydro.n_online,
        gfm_share=gfm_share,
        gscr_crit=params.gscr_crit,
        params=params,
    )
    t2 = time.perf_counter()
    prediction = evaluate_analytical_extrema(
        hydro=hydro,
        ibr_budget=ibr_budget,
        bess_soc=bess_soc,
        delta_p_dist_pu=delta_p_dist_pu,
        params=params,
    )
    t3 = time.perf_counter()
    is_safe, regime, frequency_safe = _classify_three_regime(
        prediction.worst_abs_hz,
        prediction.dominant_event,
        gscr_report.gscr,
        params,
    )
    t4 = time.perf_counter()
    result = {
        "gscr": gscr_report.gscr,
        "is_gscr_safe": gscr_report.is_gscr_safe,
        "ext1_hz": prediction.events.first_hz,
        "ext2_hz": prediction.events.second_hz,
        "worst_abs_hz": prediction.worst_abs_hz,
        "dominance_gap_hz": prediction.events.gap_hz,
        "dominant_event": prediction.dominant_event,
        "frequency_safe": frequency_safe,
        "is_safe": is_safe,
        "regime": regime,
        "tw_eff_s": prediction.tw_eff_s,
        "h_sys_s": prediction.h_sys_s,
    }
    components = {
        "config": (t1 - t0) * 1e3,
        "gscr": (t2 - t1) * 1e3,
        "analytical": (t3 - t2) * 1e3,
        "classification": (t4 - t3) * 1e3,
        "total": (t4 - t0) * 1e3,
    }
    return result, components


def benchmark_evaluation_pipeline(
    repetitions: int = 200,
    warmup: int = 20,
) -> dict[str, Any]:
    """Measure cold start, warm latency distribution, components, and process memory."""
    if repetitions <= 0 or warmup < 0:
        raise ValueError("repetitions must be positive and warmup non-negative")

    hydro = HydroDispatchState(n_online=5, n_total=19, q0_per_unit_pu=0.85, tw_rated_s=2.0)
    budget = ReserveBudget(sustained_mw=15.0, fast_impulse_mws=45.0, energy_mwh=50.0)
    process = psutil.Process()
    rss_before_mb = process.memory_info().rss / (1024.0**2)

    network_gscr._cached_rts_tables.cache_clear()
    cold_start_ms = 0.0
    for i in range(warmup + 1):
        _, components = _evaluate_with_components(hydro, budget, 0.55, -0.13, 0.30)
        if i == 0:
            cold_start_ms = components["total"]
    rss_after_cold_mb = process.memory_info().rss / (1024.0**2)

    totals: list[float] = []
    component_samples: dict[str, list[float]] = {
        "config": [],
        "gscr": [],
        "analytical": [],
        "classification": [],
        "total": [],
    }
    for _ in range(repetitions):
        _, components = _evaluate_with_components(hydro, budget, 0.55, -0.13, 0.30)
        for key, value in components.items():
            component_samples[key].append(float(value))
        totals.append(float(components["total"]))

    total_arr = np.asarray(totals, dtype=float)
    rss_after_warm_mb = process.memory_info().rss / (1024.0**2)
    return {
        "repetitions": int(repetitions),
        "warmup": int(warmup),
        "cold_start_ms": round(cold_start_ms, 3),
        "warm_mean_ms": round(float(np.mean(total_arr)), 3),
        "warm_median_ms": round(float(np.median(total_arr)), 3),
        "warm_p95_ms": round(float(np.percentile(total_arr, 95)), 3),
        "warm_max_ms": round(float(np.max(total_arr)), 3),
        "warm_std_ms": round(float(np.std(total_arr)), 3),
        "component_median_ms": {
            key: round(float(np.median(values)), 3) for key, values in component_samples.items()
        },
        "memory": {
            "rss_before_mb": round(rss_before_mb, 2),
            "rss_after_cold_mb": round(rss_after_cold_mb, 2),
            "rss_after_warm_mb": round(rss_after_warm_mb, 2),
            "rss_delta_cold_mb": round(rss_after_cold_mb - rss_before_mb, 2),
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": int(os.cpu_count() or 1),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
    }
