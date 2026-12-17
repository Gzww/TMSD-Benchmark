# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from src.hydro_ibr_grid.analytical_bounds import (
    load_grid_params,
    lookup_station_reserve_budget,
    solve_critical_disturbance_margin,
)
from src.hydro_ibr_grid.dynamic_stability import (
    dynamic_stress_safe,
    fit_dynamic_stress_surrogate,
    predict_dynamic_stress,
)
from src.hydro_ibr_grid.hygov_dual_extremum import (
    HydroDispatchState,
    simulate_bidirectional_contingency,
)
from src.hydro_ibr_grid.network_gscr import compute_multi_infeed_gscr
from src.types import ReserveBudget

CAPSULE_DIR = Path(__file__).resolve().parents[2]
from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()


def load_dispatch_profiles() -> dict[str, np.ndarray]:
    """Build a deterministic 24-h dispatch day from AEMO TAS1 shape plus synthetic renewable availability."""
    aemo = pd.read_csv(RESULTS_DIR / "aemo_tas1_sa1_regimes.csv", parse_dates=["SETTLEMENTDATE"])
    tas = aemo[(aemo["REGIONID"] == "TAS1") & (aemo["SETTLEMENTDATE"].dt.date == pd.Timestamp("2024-01-19").date())]
    tas = tas.sort_values("SETTLEMENTDATE").set_index("SETTLEMENTDATE")
    quarter = tas.resample("15min").mean(numeric_only=True)
    demand_raw = quarter["TOTALDEMAND"].to_numpy(float)
    export_raw = np.clip(quarter["BASSLINK_MW"].to_numpy(float), 0.0, None)
    reserve_raw = np.clip(quarter["RAISE6SECLOCALDISPATCH"].to_numpy(float), 0.0, None)

    demand = demand_raw / np.mean(demand_raw) * 240.0
    hvdc_export = export_raw / max(float(np.max(export_raw)), 1e-9) * 45.0
    reserve = reserve_raw / max(float(np.max(reserve_raw)), 1e-9) * 30.0
    price = 32.0 + 28.0 * (demand - np.min(demand)) / max(float(np.ptp(demand)), 1e-9)

    hour = (np.arange(len(demand)) + 0.5) * 0.25
    solar = 170.0 * np.maximum(0.0, np.sin(np.pi * (hour - 6.0) / 12.0))
    wind = 112.0 + 24.0 * np.sin(2.0 * np.pi * (hour - 3.0) / 24.0) + 12.0 * np.sin(4.0 * np.pi * hour / 24.0)
    renewable = np.clip(solar + wind, 0.0, 300.0)
    return {
        "demand_mw": demand[:96],
        "renewable_available_mw": renewable[:96],
        "hvdc_export_mw": hvdc_export[:96],
        "price_usd_mwh": price[:96],
        "reserve_mw": reserve[:96],
    }


@functools.lru_cache(maxsize=1)
def build_nonfrequency_dispatch_cuts() -> dict[str, Any]:
    """GFM and ANDES dynamic constraints shared by all regional UC formulations."""
    sens = pd.read_csv(RESULTS_DIR / "sensitivity_tw_velm_gfm.csv")
    mitig = sens[sens["sweep_type"] == "gfm_soc_mitigation"].sort_values("param_primary")
    min_gfm = np.zeros(20, dtype=float)
    min_gfm[0] = 0.80
    for n in range(1, 20):
        row = mitig[np.isclose(mitig["param_primary"], n)].iloc[0]
        min_gfm[n] = min(0.80, float(row["min_gfm_share"]) + 0.01)
    dynamic_model = fit_dynamic_stress_surrogate()
    n_dynamic_min = 19
    for n in range(1, 20):
        predictions = [predict_dynamic_stress(dynamic_model, n, float(g)) for g in np.linspace(0.09, 0.50, 9)]
        if all(dynamic_stress_safe(pred) for pred in predictions):
            n_dynamic_min = n
            break
    return {"min_gfm_share": min_gfm, "n_dynamic_min": n_dynamic_min, "dynamic_model": dynamic_model}


@functools.lru_cache(maxsize=1)
def build_dispatch_cuts() -> dict[str, Any]:
    """Export GFM, SoC, contingency, and ANDES dynamic-stress cuts for the UC model."""
    params = load_grid_params()
    common = build_nonfrequency_dispatch_cuts()
    max_soc = np.zeros(20, dtype=float)
    max_soc[0] = 0.70
    for n in range(1, 20):
        safe_soc_candidates: list[float] = []
        for q0_trial in (0.18, 0.40, 0.70, 0.85):
            lo_soc, hi_soc = 0.70, 0.983
            for _ in range(14):
                mid_soc = 0.5 * (lo_soc + hi_soc)
                trial = simulate_bidirectional_contingency(
                    HydroDispatchState(n, 19, q0_trial, 1.0, 2.0),
                    ReserveBudget(20.0, 60.0, 10.0),
                    bess_soc=mid_soc,
                    delta_p_dist_pu=+0.15,
                    horizon_s=25.0,
                )
                if trial.worst_abs_hz <= params.df_max_hz:
                    lo_soc = mid_soc
                else:
                    hi_soc = mid_soc
            safe_soc_candidates.append(0.5 * (lo_soc + hi_soc))
        max_soc[n] = min(safe_soc_candidates)

    budget = lookup_station_reserve_budget(
        deload_ratio=0.15,
        pmsg_share=0.0,
        fleet_capacity_mw=params.s_base_mw,
        bess_energy_mwh=45.0,
    )
    n_req_pcrit = 19
    for n in range(1, 20):
        gscr = compute_multi_infeed_gscr(n, float(common["min_gfm_share"][n])).gscr
        margin = solve_critical_disturbance_margin(
            HydroDispatchState(n, 19, 0.85, 1.0, 2.0),
            budget,
            bess_soc=0.55,
            direction="underfreq",
            gscr=gscr,
            params=params,
        )
        if float(margin["p_crit_mw"]) >= 64.5:
            n_req_pcrit = n
            break

    n_req_overfreq = 19
    for n in range(1, 20):
        trial = simulate_bidirectional_contingency(
            HydroDispatchState(n, 19, 0.85, 1.0, 2.0),
            ReserveBudget(20.0, 60.0, 10.0),
            bess_soc=0.70,
            delta_p_dist_pu=+0.15,
            horizon_s=25.0,
        )
        if trial.worst_abs_hz <= params.df_max_hz:
            n_req_overfreq = n
            break

    return {
        **common,
        "max_safe_soc": max_soc,
        "n_req_pcrit_64p5mw": int(n_req_pcrit),
        "n_req_overfreq_45mw": int(n_req_overfreq),
        "min_deload_ratio": 0.15,
        "min_sustained_reserve_mw": 45.0,
    }


def _evaluate_dispatch_security(schedule: pd.DataFrame, cuts: dict[str, Any]) -> dict[str, float | int]:
    params = load_grid_params()
    dynamic_model = cuts["dynamic_model"]
    uf_viol = 0
    of_viol = 0
    dyn_viol = 0
    union_viol = 0
    max_uf = 0.0
    max_of = 0.0
    for _, row in schedule.iterrows():
        n = int(round(row["n_hydro_online"]))
        kappa = float(np.clip(row["gfm_share_installed"], 0.0, 0.95))
        gscr = compute_multi_infeed_gscr(n, kappa).gscr
        hydro = HydroDispatchState(n, 19, float(row["q0_pu"]), 1.0, 2.0)
        available_mw = max(float(row["renewable_available_mw"]), 1e-9)
        headroom_mw = max(float(row["renewable_headroom_mw"]), 0.0)
        deload_ratio = float(np.clip(headroom_mw / available_mw, 0.0, 0.25))
        budget_uf_row = lookup_station_reserve_budget(
            deload_ratio=deload_ratio,
            pmsg_share=0.0,
            fleet_capacity_mw=params.s_base_mw,
            bess_energy_mwh=45.0,
        )
        uf = simulate_bidirectional_contingency(
            hydro,
            budget_uf_row,
            bess_soc=0.55,
            delta_p_dist_pu=-0.215,
            horizon_s=25.0,
        )
        of = simulate_bidirectional_contingency(
            hydro,
            ReserveBudget(20.0, 60.0, 10.0),
            bess_soc=float(row["soc_mwh"] / 10.0),
            delta_p_dist_pu=+0.15,
            horizon_s=25.0,
        )
        uf_worst = uf.worst_abs_hz
        of_worst = of.worst_abs_hz
        max_uf = max(max_uf, uf_worst)
        max_of = max(max_of, of_worst)
        uf_bad = uf_worst > params.df_max_hz or gscr < params.gscr_crit
        of_bad = of_worst > params.df_max_hz or gscr < params.gscr_crit
        dyn_bad = not dynamic_stress_safe(predict_dynamic_stress(dynamic_model, n, kappa))
        uf_viol += int(uf_bad)
        of_viol += int(of_bad)
        dyn_viol += int(dyn_bad)
        union_viol += int(uf_bad or of_bad or dyn_bad)
    total = len(schedule)
    dt_h = 0.25
    return {
        "underfreq_violations": round(uf_viol * dt_h, 2),
        "overfreq_violations": round(of_viol * dt_h, 2),
        "dynamic_violations": round(dyn_viol * dt_h, 2),
        "security_violations": round(union_viol * dt_h, 2),
        "security_violation_slots": int(union_viol),
        "security_violation_rate_pct": round(100.0 * union_viol / max(total, 1), 2),
        "max_underfreq_hz": round(max_uf, 4),
        "max_overfreq_hz": round(max_of, 4),
    }


def run_dispatch_comparison() -> dict[str, Any]:
    """Solve and persist the baseline versus security-constrained 24-h dispatch comparison."""
    baseline = solve_security_constrained_dispatch(use_security_cuts=False, n_hours=24, evaluate_security=True)
    proposed = solve_security_constrained_dispatch(use_security_cuts=True, n_hours=24, evaluate_security=True)
    baseline["schedule"].to_csv(RESULTS_DIR / "dispatch_baseline_24h.csv", index=False)
    proposed["schedule"].to_csv(RESULTS_DIR / "dispatch_secured_24h.csv", index=False)
    serializable_cuts = {
        "min_gfm_share": [float(v) for v in proposed["cuts"]["min_gfm_share"]],
        "max_safe_soc": [float(v) for v in proposed["cuts"]["max_safe_soc"]],
        "n_req_pcrit_64p5mw": proposed["cuts"]["n_req_pcrit_64p5mw"],
        "n_req_overfreq_45mw": proposed["cuts"]["n_req_overfreq_45mw"],
        "n_dynamic_min": proposed["cuts"]["n_dynamic_min"],
        "min_deload_ratio": proposed["cuts"]["min_deload_ratio"],
        "min_sustained_reserve_mw": proposed["cuts"]["min_sustained_reserve_mw"],
    }
    summary = {
        "baseline": baseline["metrics"],
        "secured": proposed["metrics"],
        "cuts": serializable_cuts,
        "cost_increase_pct": round(
            100.0 * (proposed["metrics"]["total_cost_usd"] - baseline["metrics"]["total_cost_usd"])
            / max(baseline["metrics"]["total_cost_usd"], 1e-9),
            2,
        ),
        "scope": "Aggregated 24-h MILP dispatch on an AEMO-shaped TAS1 day; security is post-evaluated with the reduced nonlinear model and ANDES-derived dynamic surrogate.",
    }
    (RESULTS_DIR / "dispatch_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def solve_security_constrained_dispatch(
    use_security_cuts: bool,
    n_hours: int = 24,
    start_hour: int = 0,
    evaluate_security: bool = True,
) -> dict[str, Any]:
    """Solve a 24-h aggregated hydro/GFM/BESS UC/SCED MILP with optional exported security cuts."""
    if not 1 <= n_hours <= 24 or not 0 <= start_hour <= 24 - n_hours:
        raise ValueError("Invalid dispatch horizon")
    n_slots = int(n_hours * 4)
    start_slot = int(start_hour * 4)
    profiles = load_dispatch_profiles()
    sl = slice(start_slot, start_slot + n_slots)
    demand = profiles["demand_mw"][sl]
    available = profiles["renewable_available_mw"][sl]
    hvdc = profiles["hvdc_export_mw"][sl]
    price = profiles["price_usd_mwh"][sl]
    reserve_req = profiles["reserve_mw"][sl]
    cuts = build_dispatch_cuts()
    dt_h = 0.25
    eta = 0.95
    initial_soc = 5.0

    var_names = ["nh", "ph", "pr", "pgfm", "kappa", "pch", "pdis", "soc", "curt", "start"] + [
        f"y{n}" for n in range(20)
    ]
    v_count = len(var_names)
    n_vars = n_slots * v_count
    idx = np.arange(n_vars).reshape(n_slots, v_count)

    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    integrality = np.zeros(n_vars, dtype=int)

    def col(t: int, name: str) -> int:
        return int(idx[t, var_names.index(name)])

    for t in range(n_slots):
        c[col(t, "nh")] = 4.0
        c[col(t, "ph")] = float(price[t]) * dt_h
        c[col(t, "pgfm")] = (float(price[t]) + 6.0) * dt_h
        c[col(t, "kappa")] = 35.0
        c[col(t, "pch")] = (float(price[t]) + 3.0) * dt_h
        c[col(t, "pdis")] = (float(price[t]) + 3.0) * dt_h
        c[col(t, "soc")] = 0.05
        c[col(t, "curt")] = (float(price[t]) + 150.0) * dt_h
        c[col(t, "start")] = 80.0
        ub[col(t, "nh")] = 19.0
        ub[col(t, "ph")] = 950.0
        ub[col(t, "pr")] = 300.0
        ub[col(t, "pgfm")] = 300.0
        ub[col(t, "kappa")] = 0.50
        ub[col(t, "pch")] = 39.0
        ub[col(t, "pdis")] = 15.0
        ub[col(t, "soc")] = 10.0
        ub[col(t, "curt")] = 300.0
        ub[col(t, "start")] = 19.0
        integrality[col(t, "nh")] = 1
        for n in range(20):
            ub[col(t, f"y{n}")] = 1.0
            integrality[col(t, f"y{n}")] = 1

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def add(row: dict[int, float], lo: float = -np.inf, hi: float = np.inf) -> None:
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    for t in range(n_slots):
        add({col(t, f"y{n}"): 1.0 for n in range(20)}, 1.0, 1.0)
        add({col(t, "nh"): 1.0, **{col(t, f"y{n}"): -float(n) for n in range(20)}}, 0.0, 0.0)
        add({col(t, "ph"): 1.0, col(t, "nh"): -50.0}, -np.inf, 0.0)
        add({col(t, "ph"): -1.0, col(t, "nh"): 9.0}, -np.inf, 0.0)
        add({col(t, "pr"): 1.0, col(t, "curt"): 1.0}, float(available[t]), float(available[t]))
        add({col(t, "pgfm"): 1.0, col(t, "pr"): -1.0}, -np.inf, 0.0)
        add({col(t, "pgfm"): 1.0, col(t, "kappa"): -300.0}, -np.inf, 0.0)
        add({col(t, "ph"): 1.0, col(t, "pr"): 1.0, col(t, "pdis"): 1.0, col(t, "pch"): -1.0}, float(demand[t] + hvdc[t]), float(demand[t] + hvdc[t]))
        add({col(t, "ph"): 1.0}, -np.inf, float(50.0 * 19.0 - reserve_req[t]))

        if t == 0:
            add({col(t, "soc"): 1.0, col(t, "pch"): -eta * dt_h, col(t, "pdis"): dt_h / eta}, initial_soc, initial_soc)
            add({col(t, "start"): 1.0, col(t, "nh"): -1.0}, 0.0, np.inf)
        else:
            add({col(t, "soc"): 1.0, col(t - 1, "soc"): -1.0, col(t, "pch"): -eta * dt_h, col(t, "pdis"): dt_h / eta}, 0.0, 0.0)
            add({col(t, "ph"): 1.0, col(t - 1, "ph"): -1.0}, -20.0, 20.0)
            add({col(t, "start"): 1.0, col(t, "nh"): -1.0, col(t - 1, "nh"): 1.0}, 0.0, np.inf)

        if use_security_cuts:
            add({col(t, "pr"): 1.0}, -np.inf, float((1.0 - cuts["min_deload_ratio"]) * available[t]))
            add({col(t, "curt"): 1.0}, float(cuts["min_sustained_reserve_mw"]), np.inf)
            add(
                {col(t, "kappa"): 1.0, **{col(t, f"y{n}"): -float(cuts["min_gfm_share"][n]) for n in range(20)}},
                0.0,
                np.inf,
            )
            add(
                {col(t, "soc"): 1.0, **{col(t, f"y{n}"): -10.0 * float(cuts["max_safe_soc"][n]) for n in range(20)}},
                -np.inf,
                0.0,
            )
            add({col(t, "nh"): 1.0}, float(max(cuts["n_req_pcrit_64p5mw"], cuts["n_req_overfreq_45mw"])), np.inf)
            add({col(t, "nh"): 1.0}, float(cuts["n_dynamic_min"]), np.inf)
            add({col(t, "ph"): 1.0, col(t, "nh"): -42.5}, -np.inf, 0.0)

    add({col(t, "ph"): dt_h for t in range(n_slots)}, -np.inf, 5000.0)
    add({col(n_slots - 1, "soc"): 1.0}, initial_soc, np.inf)

    rr: list[int] = []
    cc: list[int] = []
    vv: list[float] = []
    for r, row in enumerate(rows):
        for j, value in row.items():
            if abs(value) > 1e-12:
                rr.append(r)
                cc.append(j)
                vv.append(value)
    a_mat = coo_matrix((vv, (rr, cc)), shape=(len(rows), n_vars)).tocsr()
    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(a_mat, np.asarray(lower), np.asarray(upper)),
        options={"time_limit": 60.0, "mip_rel_gap": 0.001, "disp": False},
    )
    if result.x is None or result.status != 0:
        raise RuntimeError(f"Dispatch MILP failed: status={result.status}, message={result.message}")

    schedule_rows: list[dict[str, float | int]] = []
    for t in range(n_slots):
        schedule_rows.append(
            {
                "hour": float(start_hour + t * dt_h),
                "demand_mw": float(demand[t]),
                "hvdc_export_mw": float(hvdc[t]),
                "renewable_available_mw": float(available[t]),
                "n_hydro_online": int(round(result.x[col(t, "nh")])),
                "hydro_mw": float(result.x[col(t, "ph")]),
                "q0_pu": float(np.clip(result.x[col(t, "ph")] / max(50.0 * round(result.x[col(t, "nh")]), 1e-9), 0.15, 0.98)),
                "renewable_mw": float(result.x[col(t, "pr")]),
                "gfm_mw": float(result.x[col(t, "pgfm")]),
                "gfm_share_installed": float(result.x[col(t, "kappa")]),
                "bess_charge_mw": float(result.x[col(t, "pch")]),
                "bess_discharge_mw": float(result.x[col(t, "pdis")]),
                "soc_mwh": float(result.x[col(t, "soc")]),
                "curtailment_mw": float(result.x[col(t, "curt")]),
                "renewable_headroom_mw": float(available[t] - result.x[col(t, "pr")]),
            }
        )
    schedule = pd.DataFrame(schedule_rows)
    if evaluate_security:
        security = _evaluate_dispatch_security(schedule, cuts)
    else:
        security = {}

    metrics = {
        "total_cost_usd": round(float(result.fun), 2),
        "total_curtailment_mwh": round(float(np.sum(schedule["curtailment_mw"]) * dt_h), 2),
        "average_gfm_share_pct": round(float(np.mean(schedule["gfm_share_installed"])) * 100.0, 2),
        "min_soc_pct": round(float(np.min(schedule["soc_mwh"])) / 10.0 * 100.0, 2),
        "max_soc_pct": round(float(np.max(schedule["soc_mwh"])) / 10.0 * 100.0, 2),
        "min_hydro_online": int(schedule["n_hydro_online"].min()),
        "average_hydro_online": round(float(schedule["n_hydro_online"].mean()), 2),
        **security,
    }
    return {
        "status": "optimal",
        "use_security_cuts": bool(use_security_cuts),
        "metrics": metrics,
        "schedule": schedule,
        "cuts": {k: v for k, v in cuts.items() if k != "dynamic_model"},
    }
