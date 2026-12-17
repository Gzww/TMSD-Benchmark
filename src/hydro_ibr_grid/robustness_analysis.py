# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta

from src.hydro_ibr_grid.audit_extensions import summarize_guard_bands
from src.hydro_ibr_grid.hygov_dual_extremum import (
    DirectionalEvents,
    HydroDispatchState,
    simulate_bidirectional_contingency,
)
from src.types import ReserveBudget

CAPSULE_DIR = Path(__file__).resolve().parents[2]
from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()


def clopper_pearson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Return the exact two-sided Clopper-Pearson interval for a binomial proportion."""
    if n <= 0 or not 0 <= k <= n:
        raise ValueError("Require n > 0 and 0 <= k <= n")
    lower = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    upper = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lower, upper


def compute_guard_cost_tradeoff(
    df: pd.DataFrame,
    guards_hz: tuple[float, ...] = (0.0, 0.005, 0.010, 0.015, 0.020, 0.025, 0.030),
    false_alarm_to_false_safe_cost: tuple[float, ...] = (0.01, 0.03, 0.10, 0.30, 1.0),
) -> list[dict[str, float | int]]:
    """Evaluate expected screening cost for alternative guard bands and penalty ratios."""
    rows: list[dict[str, float | int]] = []
    for guard in guards_hz:
        metrics = summarize_guard_bands(df, guards_hz=(guard,), limit_hz=0.50)[0]
        row: dict[str, float | int] = {
            "guard_mhz": metrics["guard_mhz"],
            "n_total": metrics["n_total"],
            "n_unsafe_truth": metrics["n_unsafe_truth"],
            "n_safe_truth": metrics["n_safe_truth"],
            "false_safe_count": metrics["false_safe_count"],
            "false_safe_rate_pct": metrics["false_safe_rate_pct"],
            "false_alarm_count": metrics["false_alarm_count"],
            "false_alarm_rate_pct": metrics["false_alarm_rate_pct"],
        }
        for ratio in false_alarm_to_false_safe_cost:
            row[f"expected_cost_ratio_{ratio:.2f}"] = round(
                float(metrics["false_safe_count"]) + float(ratio) * float(metrics["false_alarm_count"]), 3
            )
        rows.append(row)
    return rows


def build_swap_uncertainty_jobs() -> list[dict[str, Any]]:
    """Build the physical-parameter grid for robust constraint-swap characterization."""
    jobs: list[dict[str, Any]] = []
    for q0 in (0.75, 0.85, 0.95):
        for tw in (0.8, 1.2, 2.0, 3.0, 3.6):
            for velm in (0.12, 0.16, 0.24):
                for damping in (1.08, 1.35, 1.62):
                    jobs.append(
                        {
                            "direction": "underfreq",
                            "n_hydro_rts19": 7,
                            "q0_per_unit_pu": q0,
                            "tw_rated_s": tw,
                            "dg_max_override": velm,
                            "d_load_override": damping,
                            "dist_pu": -0.136,
                            "sustained_mw": 19.2,
                            "energy_mwh": 50.0,
                        }
                    )
    return jobs


def find_swap_threshold(
    job: dict[str, Any], iterations: int = 12, bracket: tuple[float, float] = (5.0, 640.0),
) -> dict[str, Any]:
    """Bracket a second-to-first exchange using observed turning points on both sides."""
    hydro = HydroDispatchState(
        n_online=int(job["n_hydro_rts19"]), n_total=19,
        q0_per_unit_pu=float(job["q0_per_unit_pu"]), tw_rated_s=float(job["tw_rated_s"]),
    )
    start, stop = map(float, bracket)
    if not 0 < start < stop or iterations < 1:
        raise ValueError("Expect a positive, increasing impulse range and at least one refinement")

    def observe(impulse: float) -> DirectionalEvents:
        result = simulate_bidirectional_contingency(
            hydro, ReserveBudget(float(job["sustained_mw"]), impulse, float(job["energy_mwh"])),
            bess_soc=float(job.get("bess_soc", 0.55)), delta_p_dist_pu=float(job["dist_pu"]),
            dg_max_override=job.get("dg_max_override"), d_load_override=job.get("d_load_override"),
        )
        return result.events

    # Search adjoining probe points so an undefined gap cannot supply a bracket endpoint.
    probes = np.geomspace(start, stop, 8)
    samples = [observe(float(x)) for x in probes]
    gaps = [e.gap_hz for e in samples]
    row = {
        **job, "search_min_mws": start, "search_max_mws": stop, "swap_found": False,
        "swap_impulse_mws": np.nan, "right_censored": False, "left_censored": False,
        "lower_bound_mws": np.nan, "upper_bound_mws": np.nan,
        "swap_status": "no_witnessed_crossing",
    }

    def witness(lo: float, hi: float, left: DirectionalEvents, right: DirectionalEvents) -> dict:
        return {
            "bracket_lo_mws": lo, "bracket_hi_mws": hi, "gap_lo_hz": left.gap_hz,
            "gap_hi_hz": right.gap_hz, "t1_lo_s": left.first_time_s, "t1_hi_s": right.first_time_s,
            "t2_lo_s": left.second_time_s, "t2_hi_s": right.second_time_s,
            "winner_lo": left.worst_kind, "winner_hi": right.worst_kind,
        }

    for i in range(len(probes) - 1):
        if gaps[i] is None or gaps[i + 1] is None or not gaps[i] < 0 < gaps[i + 1]:
            continue
        lo, hi = float(probes[i]), float(probes[i + 1])
        left, right = samples[i], samples[i + 1]
        for _ in range(iterations):
            mid = 0.5 * (lo + hi)
            point = observe(mid)
            if point.gap_hz is None:
                row["swap_status"] = "branch_disappeared"
                break
            if point.gap_hz < 0:
                lo, left = mid, point
            else:
                hi, right = mid, point
        else:
            row.update(witness(lo, hi, left, right))
            continuous = (
                max(abs(left.gap_hz), abs(right.gap_hz)) <= 0.001
                and abs(left.first_time_s - right.first_time_s) <= 0.15
                and abs(left.second_time_s - right.second_time_s) <= 0.15
            )
            if not continuous:
                row["swap_status"] = "discontinuous_pair"
            elif left.worst_kind != "second_extremum" or right.worst_kind != "first_extremum":
                row["swap_status"] = "nonbinding_pair"
            elif right.gap_hz > 0:
                row.update(swap_status="witnessed", swap_impulse_mws=round(0.5 * (lo + hi), 3), swap_found=True)
                return row
    if all(e.gap_hz is not None and e.gap_hz < 0 and e.worst_kind == "second_extremum" for e in samples):
        row.update(swap_status="right_censored", right_censored=True, lower_bound_mws=stop)
    elif all(e.gap_hz is not None and e.gap_hz > 0 and e.worst_kind == "first_extremum" for e in samples):
        row.update(swap_status="left_censored", left_censored=True, upper_bound_mws=start)
    if "bracket_lo_mws" not in row:
        row.update(witness(start, stop, samples[0], samples[-1]))
    return row


def run_swap_uncertainty_suite(workers: int = 6) -> dict[str, Any]:
    """Execute the 135-case swap-threshold uncertainty sweep and summarize it."""
    jobs = build_swap_uncertainty_jobs()
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(find_swap_threshold, jobs))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "swap_uncertainty_envelope.csv", index=False)
    found = df[df["swap_found"].astype(bool)]
    values = found["swap_impulse_mws"].to_numpy(float)
    correlations = {
        name: None if pd.isna(value) else round(float(value), 4)
        for name, value in {
            "q0": df["q0_per_unit_pu"].corr(df["swap_impulse_mws"], method="spearman"),
            "tw": df["tw_rated_s"].corr(df["swap_impulse_mws"], method="spearman"),
            "velm": df["dg_max_override"].corr(df["swap_impulse_mws"], method="spearman"),
            "damping": df["d_load_override"].corr(df["swap_impulse_mws"], method="spearman"),
        }.items()
    }
    rank_values = df["swap_impulse_mws"].copy()
    rank_values = rank_values.fillna(df["lower_bound_mws"])
    censored_correlations = {
        name: None if pd.isna(value) else round(float(value), 4)
        for name, value in {
            "q0": df["q0_per_unit_pu"].corr(rank_values, method="spearman"),
            "tw": df["tw_rated_s"].corr(rank_values, method="spearman"),
            "velm": df["dg_max_override"].corr(rank_values, method="spearman"),
            "damping": df["d_load_override"].corr(rank_values, method="spearman"),
        }.items()
    }
    summary = {
        "n_cases": int(len(df)),
        "n_swap_found": int(len(found)),
        "n_no_swap": int(len(df) - len(found)),
        "n_right_censored": int(df["right_censored"].astype(bool).sum()),
        "n_unresolved": int((~(df["swap_found"] | df["left_censored"] | df["right_censored"])).sum()),
        "status_counts": {str(k): int(v) for k, v in df["swap_status"].value_counts().items()},
        "n_left_censored": int(df["left_censored"].astype(bool).sum()),
        "right_censored_lower_bound_mws": float(df.loc[df["right_censored"].astype(bool), "lower_bound_mws"].max()) if df["right_censored"].astype(bool).any() else None,
        "swap_min_mws": round(float(np.min(values)), 3) if len(values) else None,
        "swap_p05_mws": round(float(np.percentile(values, 5)), 3) if len(values) else None,
        "swap_median_mws": round(float(np.median(values)), 3) if len(values) else None,
        "swap_p95_mws": round(float(np.percentile(values, 95)), 3) if len(values) else None,
        "swap_max_mws": round(float(np.max(values)), 3) if len(values) else None,
        "swap_std_mws": round(float(np.std(values)), 3) if len(values) else None,
        "spearman": correlations,
        "spearman_with_censored_lower_bounds": censored_correlations,
        "scope": "Model-conditional robust envelope over q0, Tw0, gate slew, and load damping; not a probabilistic guarantee.",
    }
    return summary


def compute_boundary_guard_confidence(boundary: dict[str, Any] | None = None) -> dict[str, Any]:
    """Attach exact binomial confidence bounds to the boundary guard audit."""
    if boundary is None:
        summary = json.loads((RESULTS_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
        boundary = summary["boundary_band_audit"]
    overall = boundary["overall"]
    validation = boundary["guard_validation"]["validation"]
    fs_lo, fs_hi = clopper_pearson_interval(int(overall["false_safe_count"]), int(overall["n_unsafe_truth"]))
    fa_lo, fa_hi = clopper_pearson_interval(int(overall["false_alarm_count"]), int(overall["n_safe_truth"]))
    vfs_lo, vfs_hi = clopper_pearson_interval(int(validation["false_safe_count"]), int(validation["n_unsafe_truth"]))
    vfa_lo, vfa_hi = clopper_pearson_interval(int(validation["false_alarm_count"]), int(validation["n_safe_truth"]))
    return {
        "overall": {
            "false_safe_count": int(overall["false_safe_count"]),
            "n_unsafe": int(overall["n_unsafe_truth"]),
            "false_safe_ci95": [round(fs_lo, 4), round(fs_hi, 4)],
            "false_alarm_count": int(overall["false_alarm_count"]),
            "n_safe": int(overall["n_safe_truth"]),
            "false_alarm_ci95": [round(fa_lo, 4), round(fa_hi, 4)],
        },
        "heldout_guard": {
            "guard_mhz": float(boundary["guard_validation"]["selected_guard_mhz"]),
            "false_safe_count": int(validation["false_safe_count"]),
            "n_unsafe": int(validation["n_unsafe_truth"]),
            "false_safe_ci95": [round(vfs_lo, 4), round(vfs_hi, 4)],
            "false_alarm_count": int(validation["false_alarm_count"]),
            "n_safe": int(validation["n_safe_truth"]),
            "false_alarm_ci95": [round(vfa_lo, 4), round(vfa_hi, 4)],
        },
    }
