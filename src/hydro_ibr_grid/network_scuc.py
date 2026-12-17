# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from datetime import date, timedelta
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

CAPSULE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = CAPSULE_DIR
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.hydro_ibr_grid._data_store import load_rts_gmlc  # noqa: E402

from src.hydro_ibr_grid.analytical_bounds import (  # noqa: E402
    load_grid_params,
    lookup_station_reserve_budget,
)
from src.hydro_ibr_grid.dispatch_optimization import build_dispatch_cuts, build_nonfrequency_dispatch_cuts  # noqa: E402
from src.hydro_ibr_grid.dynamic_stability import (  # noqa: E402
    dynamic_stress_safe,
    fit_dynamic_stress_surrogate,
    predict_dynamic_stress,
)
from src.hydro_ibr_grid.hygov_dual_extremum import (  # noqa: E402
    HydroDispatchState,
    simulate_bidirectional_contingency,
)
from src.hydro_ibr_grid.network_gscr import compute_multi_infeed_gscr  # noqa: E402
from src.types import ReserveBudget  # noqa: E402

from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()
S_BASE_MW = 100.0
GFM_RETROFIT_COST_USD = 35.0
SOC_HOLDING_COST_USD = 0.05
BESS_THROUGHPUT_COST_USD_MWH = 53.0
CURTAILMENT_COST_USD_MWH = 150.0
FULL_DAY_TIME_LIMIT_S = 1800.0
MAIN_HYDRO_LOADING_FLOOR = 0.75
LOW_HYDRO_LOADING_FLOOR = 0.18
MAX_FLEET_LOADING = 0.85


def _regional_scale(n_online: int) -> float:
    params = load_grid_params()
    return 6.0 / (params.cap_max_pu * (max(n_online, 1) / params.n_total_fleet))


def _branch_coefficients(branch: dict[str, float]) -> tuple[float, float]:
    x = float(branch["x"])
    y = 1.0 / x if abs(x) > 1e-8 else 1e4
    tap = float(branch["tap"])
    return y, tap


def _build_b_bus(bus_ids: list[int], idx_map: dict[int, int], branches: list[dict], outage_uid: str | None = None) -> np.ndarray:
    b_bus = np.zeros((len(bus_ids), len(bus_ids)), dtype=float)
    for br in branches:
        if br["uid"] == outage_uid:
            continue
        i, j = idx_map[int(br["from_bus"])], idx_map[int(br["to_bus"])]
        y, tap = _branch_coefficients(br)
        b_dc = y / tap
        b_bus[i, i] += b_dc
        b_bus[j, j] += b_dc
        b_bus[i, j] -= b_dc
        b_bus[j, i] -= b_dc
    return b_bus


def _dc_flow(
    bus_ids: list[int],
    idx_map: dict[int, int],
    branches: list[dict],
    b_bus: np.ndarray,
    slack_bus: int,
    injection_mw: np.ndarray,
    outage_uid: str | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    slack_i = idx_map[int(slack_bus)]
    keep = np.array([i for i in range(len(bus_ids)) if i != slack_i], dtype=int)
    theta = np.zeros(len(bus_ids), dtype=float)
    theta[keep] = np.linalg.solve(b_bus[np.ix_(keep, keep)], injection_mw[keep] / S_BASE_MW)
    flows: dict[str, float] = {}
    for br in branches:
        if br["uid"] == outage_uid:
            continue
        i, j = idx_map[int(br["from_bus"])], idx_map[int(br["to_bus"])]
        y, tap = _branch_coefficients(br)
        flows[br["uid"]] = float((y / tap) * (theta[i] - theta[j]) * S_BASE_MW)
    return theta, flows


def build_dc_network() -> dict[str, Any]:
    """Build the 73-bus DC network and select three highest-loading AC branch contingencies."""
    rts = load_rts_gmlc()
    bus_df = rts["bus"].sort_values("Bus ID").reset_index(drop=True)
    branch_df = rts["branch"].copy()
    bus_ids = [int(v) for v in bus_df["Bus ID"].tolist()]
    idx_map = {bus: i for i, bus in enumerate(bus_ids)}
    branches: list[dict] = []
    for _, row in branch_df.iterrows():
        branches.append(
            {
                "uid": str(row["UID"]),
                "from_bus": int(row["From Bus"]),
                "to_bus": int(row["To Bus"]),
                "x": float(row["X"]),
                "tap": float(row["Tr Ratio"]) if float(row["Tr Ratio"]) > 0.0 else 1.0,
                "rating_mw": float(row["Cont Rating"]),
            }
        )
    slack_bus = int(bus_df.loc[bus_df["Bus Type"] == "Ref", "Bus ID"].iloc[0])
    b_bus = _build_b_bus(bus_ids, idx_map, branches)
    injection = np.zeros(len(bus_ids), dtype=float)
    for _, row in rts["gen"].iterrows():
        injection[idx_map[int(row["Bus ID"])]] += float(row["MW Inj"])
    injection -= bus_df["MW Load"].to_numpy(float)
    _, base_flows = _dc_flow(bus_ids, idx_map, branches, b_bus, slack_bus, injection)
    ranked = sorted(
        branches,
        key=lambda br: abs(base_flows.get(br["uid"], 0.0)) / max(br["rating_mw"], 1e-9),
        reverse=True,
    )
    contingencies = [br["uid"] for br in ranked[:3]]
    return {
        "rts": rts,
        "bus_ids": bus_ids,
        "idx_map": idx_map,
        "bus_df": bus_df,
        "branches": branches,
        "b_bus": b_bus,
        "slack_bus": slack_bus,
        "contingencies": contingencies,
    }


def build_generator_groups() -> list[dict[str, Any]]:
    """Aggregate thermal/renewable units by bus while preserving all 19 hydro commitments."""
    rts = load_rts_gmlc()
    gen = rts["gen"]
    groups: list[dict[str, Any]] = []

    def _cost(row: pd.Series) -> float:
        fuel = float(row.get("Fuel Price $/MMBTU", 20.0) or 20.0)
        hr = float(row.get("HR_avg_0", 10.0) or 10.0)
        vom = float(row.get("VOM", 0.0) or 0.0)
        return fuel * hr / 1000.0 + vom

    for _, row in gen.iterrows():
        utype = str(row["Unit Type"])
        if utype == "SYNC_COND" or utype == "STORAGE":
            continue
        rec = {
            "id": str(row["GEN UID"]),
            "bus": int(row["Bus ID"]),
            "unit_type": utype,
            "fuel": str(row["Fuel"]),
            "pmax_mw": float(row["PMax MW"]),
            "pmin_mw": float(row["PMin MW"]),
            "base_mw": float(row["MW Inj"]),
            "cost_usd_mwh": _cost(row),
            "startup_cost_usd": float(row.get("Non Fuel Start Cost $", 0.0) or 0.0),
            "ramp_mw_min": float(row.get("Ramp Rate MW/Min", 5.0) or 5.0),
            "members": [str(row["GEN UID"])],
            "is_hydro": utype == "HYDRO",
            "is_renewable": utype in {"PV", "RTPV", "WIND", "CSP"},
            "must_run": utype == "ROR",
        }
        groups.append(rec)

    aggregated: list[dict[str, Any]] = []
    bucket: dict[tuple, list[dict]] = {}
    for rec in groups:
        if rec["is_hydro"] or rec["must_run"]:
            aggregated.append(rec)
            continue
        key = (rec["bus"], "RENEW" if rec["is_renewable"] else rec["fuel"])
        bucket.setdefault(key, []).append(rec)

    for (bus, kind), items in bucket.items():
        pmax = sum(item["pmax_mw"] for item in items)
        weighted_cost = sum(item["cost_usd_mwh"] * item["pmax_mw"] for item in items) / max(pmax, 1e-9)
        aggregated.append(
            {
                "id": f"{bus}_{kind}",
                "bus": int(bus),
                "unit_type": "RENEW" if kind == "RENEW" else kind,
                "fuel": kind,
                "pmax_mw": pmax,
                "pmin_mw": sum(item["pmin_mw"] for item in items),
                "base_mw": sum(item["base_mw"] for item in items),
                "cost_usd_mwh": weighted_cost,
                "startup_cost_usd": sum(item["startup_cost_usd"] for item in items),
                "ramp_mw_min": sum(item["ramp_mw_min"] for item in items),
                "members": [member for item in items for member in item["members"]],
                "is_hydro": False,
                "is_renewable": kind == "RENEW",
                "must_run": False,
            }
        )
    return aggregated


def _hourly_profile(df: pd.DataFrame, value_cols: list[str], n_hours: int, start_hour: int = 0,
                    *, month: int = 1, day: int = 1) -> np.ndarray:
    study_day = date(2020, month, day)
    daily = []
    for offset in range((start_hour + n_hours - 1) // 24 + 1):
        current = study_day + timedelta(days=offset)
        sub = df.loc[(df["Year"] == current.year) & (df["Month"] == current.month) & (df["Day"] == current.day)]
        if len(sub) != 288 or set(sub["Period"]) != set(range(1, 289)):
            raise ValueError(f"Expected 288 distinct five-minute periods on {current.isoformat()}")
        hours = (sub["Period"].astype(int) - 1) // 12
        daily.append(sub.groupby(hours)[value_cols].mean().to_numpy(float))
    return np.concatenate(daily)[start_hour : start_hour + n_hours]


def build_hourly_inputs(net: dict[str, Any], groups: list[dict], n_hours: int, start_hour: int = 0,
                        *, month: int = 1, day: int = 1) -> dict[str, Any]:
    rts = net["rts"]
    bus_df = net["bus_df"]
    load_df = rts["load_rt_5min"]
    # Published area demand in MW sets the hourly level; bus "MW Load" only fixes intra-area shares.
    area_profiles = _hourly_profile(load_df, ["1", "2", "3"], n_hours, start_hour, month=month, day=day)
    area_peak = bus_df.groupby("Area")["MW Load"].transform("sum").to_numpy(float)
    load = np.zeros((n_hours, len(net["bus_ids"])), dtype=float)
    for b_i, row in bus_df.iterrows():
        area = int(row["Area"]) - 1
        share = float(row["MW Load"]) / max(float(area_peak[b_i]), 1e-9)
        load[:, b_i] = area_profiles[:, area] * share

    availability: dict[str, np.ndarray] = {}
    for table, cols in (
        (rts["pv_rt_5min"], [c for c in rts["pv_rt_5min"].columns if c not in {"Year", "Month", "Day", "Period"}]),
        (rts["rtpv_rt_5min"], [c for c in rts["rtpv_rt_5min"].columns if c not in {"Year", "Month", "Day", "Period"}]),
        (rts["wind_rt_5min"], [c for c in rts["wind_rt_5min"].columns if c not in {"Year", "Month", "Day", "Period"}]),
        (rts["hydro_rt_5min"], [c for c in rts["hydro_rt_5min"].columns if c not in {"Year", "Month", "Day", "Period"}]),
    ):
        if not cols:
            continue
        arr = _hourly_profile(table, cols, n_hours, start_hour, month=month, day=day)
        for j, col in enumerate(cols):
            availability[str(col)] = arr[:, j]

    avail = np.zeros((n_hours, len(groups)), dtype=float)
    for g_i, group in enumerate(groups):
        if group["is_renewable"] or group["is_hydro"]:
            member_avail = [availability.get(member, np.full(n_hours, group["base_mw"])) for member in group["members"]]
            avail[:, g_i] = np.minimum(group["pmax_mw"], np.sum(member_avail, axis=0))
        else:
            avail[:, g_i] = group["pmax_mw"]
    return {"load_mw": load, "availability_mw": avail}


def _network_post_evaluation(
    schedule: pd.DataFrame,
    flow_df: pd.DataFrame,
    terminal_of_cuts: pd.DataFrame | None = None,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    params = load_grid_params()
    dynamic_model = fit_dynamic_stress_surrogate()
    terminal_envelope = None if terminal_of_cuts is None else terminal_of_cuts.set_index("hydro_online")
    n_hours = schedule["hour_index"].nunique()
    max_loading = 0.0
    n1_violation_hours = 0.0
    regional_violation_hours = 0.0
    gscr_violation_hours = 0.0
    underfreq_violation_hours = 0.0
    overfreq_violation_hours = 0.0
    dynamic_violation_hours = 0.0
    terminal_of_cut_violation_hours = 0.0
    min_gscr = np.inf
    max_uf = 0.0
    max_of = 0.0
    hydro_online: list[int] = []
    hydro_loading: list[float] = []
    hourly_rows = []
    unit_loadings = []
    for t in range(n_hours):
        sub = schedule[schedule["hour_index"] == t]
        hydro = sub[sub["is_hydro"]]
        renewable = sub[sub["is_renewable"]]
        n_h = int(hydro["online"].sum())
        hydro_mw = float(hydro["p_base_mw"].sum())
        online = hydro.loc[hydro["online"].eq(1)]
        unit_loadings.extend((online["p_base_mw"] / online["nameplate_mw"]).tolist())
        dispatch_q0 = hydro_mw / online["nameplate_mw"].sum() if n_h else np.nan
        q0 = float(np.clip(dispatch_q0, 0.15, 0.98)) if n_h else 0.15
        hydro_online.append(n_h)
        hydro_loading.append(q0)
        kappa = float(sub["gfm_share"].iloc[0])
        soc = float(sub["soc_mwh"].iloc[0])
        headroom = float(renewable["headroom_mw"].sum())
        deload = float(np.clip(min(headroom, 75.0) / params.s_base_mw, 0.0, 0.25))
        budget_uf = lookup_station_reserve_budget(deload, 0.0, params.s_base_mw, 10.0)
        gscr = compute_multi_infeed_gscr(n_h, kappa).gscr
        min_gscr = min(min_gscr, float(gscr))
        uf = simulate_bidirectional_contingency(
            HydroDispatchState(n_h, 19, q0, 1.0, 2.0), budget_uf, soc / 10.0, -0.215, horizon_s=25.0
        )
        hvdc_mw = float(sub["hvdc_export_mw"].iloc[0]) if "hvdc_export_mw" in sub else 0.0
        if terminal_envelope is None:
            of_disturbance_pu = 0.15
            terminal_cap_mw = np.nan
            terminal_cut_safe = True
        else:
            of_disturbance_pu = hvdc_mw / load_grid_params().s_base_mw
            terminal_cap_mw = float(terminal_envelope.at[n_h, "max_hvdc_export_mw"])
            terminal_cut_safe = hvdc_mw <= terminal_cap_mw + 1e-6
        of = simulate_bidirectional_contingency(
            HydroDispatchState(n_h, 19, q0, 1.0, 2.0), ReserveBudget(20.0, 60.0, 10.0), soc / 10.0, +of_disturbance_pu, horizon_s=25.0
        )
        uf_worst = uf.worst_abs_hz
        of_worst = of.worst_abs_hz
        max_uf = max(max_uf, uf_worst)
        max_of = max(max_of, of_worst)
        dyn_bad = not dynamic_stress_safe(predict_dynamic_stress(dynamic_model, n_h, kappa))
        hourly_rows.append({
            "hour_index": t, "date": sub["date"].iloc[0], "hour": int(sub["hour"].iloc[0]), "hydro_online": n_h,
            "hydro_mw": hydro_mw, "dispatch_q0": dispatch_q0, "screen_q0": q0,
            "gfm_share": kappa, "soc_mwh": soc, "renewable_headroom_mw": headroom,
            "hvdc_export_mw": hvdc_mw, "hvdc_export_pu": of_disturbance_pu,
            "terminal_of_export_cap_mw": terminal_cap_mw, "terminal_of_cut_safe": terminal_cut_safe,
            "gscr": gscr, "underfreq_first_hz": uf.events.first_hz,
            "underfreq_second_hz": uf.events.second_hz, "overfreq_first_hz": of.events.first_hz,
            "overfreq_second_hz": of.events.second_hz, "underfreq_hz": uf_worst,
            "overfreq_hz": of_worst, "frequency_limit_hz": params.df_max_hz,
            "underfreq_violation": uf_worst > params.df_max_hz, "overfreq_violation": of_worst > params.df_max_hz,
            "gscr_violation": gscr < params.gscr_crit, "dynamic_violation": dyn_bad,
        })
        for direction, trace in (("underfreq", uf), ("overfreq", of)):
            event = trace.events
            hourly_rows[-1].update({
                f"{direction}_turn1_hz": event.first_hz, f"{direction}_turn2_hz": event.second_hz,
                f"{direction}_turn1_s": event.first_time_s, f"{direction}_turn2_s": event.second_time_s,
                f"{direction}_endpoint_hz": event.end_hz, f"{direction}_worst_kind": event.worst_kind,
                f"{direction}_worst_s": event.worst_time_s,
            })
        # Criteria are counted separately so the driver of a violation hour stays visible.
        gscr_violation_hours += float(gscr < params.gscr_crit)
        underfreq_violation_hours += float(uf_worst > params.df_max_hz)
        overfreq_violation_hours += float(of_worst > params.df_max_hz)
        dynamic_violation_hours += float(dyn_bad)
        terminal_of_cut_violation_hours += float(not terminal_cut_safe)
        if uf_worst > params.df_max_hz or of_worst > params.df_max_hz or gscr < params.gscr_crit or dyn_bad:
            regional_violation_hours += 1.0

        hour_flows = flow_df[flow_df["hour_index"] == t]
        max_loading = max(max_loading, float(hour_flows["loading_pct"].max()) / 100.0)
        if float(hour_flows["loading_pct"].max()) > 100.1:
            n1_violation_hours += 1.0
    hourly = pd.DataFrame(hourly_rows)
    return {
        "n1_branch_violation_hours": n1_violation_hours,
        "regional_violation_hours": regional_violation_hours,
        "gscr_violation_hours": gscr_violation_hours,
        "underfreq_violation_hours": underfreq_violation_hours,
        "overfreq_violation_hours": overfreq_violation_hours,
        "dynamic_violation_hours": dynamic_violation_hours,
        "terminal_of_cut_violation_hours": terminal_of_cut_violation_hours,
        "max_hydro_online": int(max(hydro_online)),
        "min_hydro_loading": round(float(min(hydro_loading)), 4),
        "max_hydro_loading": round(float(max(hydro_loading)), 4),
        "min_dispatch_hydro_loading": float(hourly["dispatch_q0"].min()) if unit_loadings else None,
        "max_dispatch_hydro_loading": float(hourly["dispatch_q0"].max()) if unit_loadings else None,
        "min_online_unit_loading": min(unit_loadings, default=None),
        "max_online_unit_loading": max(unit_loadings, default=None),
        "min_gfm_share": round(float(schedule.groupby("hour_index")["gfm_share"].first().min()), 4),
        "min_gscr": round(float(min_gscr), 4),
        "max_branch_loading_pct": round(max_loading * 100.0, 3),
        "max_underfreq_hz": round(max_uf, 4),
        "max_overfreq_hz": round(max_of, 4),
    }, hourly


def solve_network_scuc(
    use_regional_cuts: bool,
    n_hours: int = 24,
    time_limit_s: float = 180.0,
    start_hour: int = 0,
    load_shed_penalty_usd_mwh: float = 500.0,
    *,
    hydro_loading_floor: float = MAIN_HYDRO_LOADING_FLOOR,
    month: int = 1,
    day: int = 1,
    per_unit_floor: bool = True,
    matched_frequency_cuts: pd.DataFrame | None = None,
    terminal_of_cuts: pd.DataFrame | None = None,
    hvdc_export_target_mw: float = 45.0,
    hvdc_shortfall_penalty_usd_mwh: float = 150.0,
    firm_terminal: bool = False,
    spill_limit_mwh: float | None = None,
    dominance_anchor: tuple[float, float] | None = None,
    mip_rel_gap: float = .005,
) -> dict[str, Any]:
    """Solve a 73-bus DC security-constrained UC with three N-1 branch contingencies."""
    if not np.isfinite(mip_rel_gap) or not 0 <= mip_rel_gap < 1:
        raise ValueError("Invalid MILP relative gap")
    if not 1 <= n_hours <= 24 or not 0 <= start_hour <= 23:
        raise ValueError("Invalid dispatch horizon")
    if not 0 <= hydro_loading_floor <= MAX_FLEET_LOADING:
        raise ValueError("Loading floor must be between zero and the fleet loading cap")
    if matched_frequency_cuts is not None:
        if not use_regional_cuts or not per_unit_floor or hydro_loading_floor != MAIN_HYDRO_LOADING_FLOOR:
            raise ValueError("Matched frequency cuts require the high-floor regional dispatch")
        envelope = matched_frequency_cuts.set_index("hydro_online").sort_index()
        if list(envelope.index) != list(range(20)):
            raise ValueError("Expected one matched frequency envelope for each online count 0..19")
        if not pd.api.types.is_bool_dtype(envelope.admissible) or envelope.admissible.isna().any():
            raise ValueError("Frequency envelope admissibility must be a boolean for every count")
        admitted = envelope.loc[envelope.admissible]
        if not (admitted.min_headroom_mw.between(0.0, 75.0).all() and admitted.max_soc_pu.between(0.55, 1.0).all()):
            raise ValueError("Admissible frequency cuts must specify valid reserve and SoC bounds")
        if "max_mean_loading_pu" in admitted and not admitted.max_mean_loading_pu.between(
            hydro_loading_floor, MAX_FLEET_LOADING
        ).all():
            raise ValueError("Admissible mean loading caps must lie between the per-unit floor and fleet cap")
    if firm_terminal:
        if terminal_of_cuts is None or matched_frequency_cuts is None:
            raise ValueError("Firm terminal replay requires matched cuts and a terminal envelope")
        if "gfm_floor" not in admitted or not admitted.gfm_floor.between(0., .50).all():
            raise ValueError("Specify a valid GFM floor for every firm terminal option")
    if dominance_anchor is not None and (not firm_terminal or len(dominance_anchor) != 2
                                         or not all(np.isfinite(x) and x > 0 for x in dominance_anchor)):
        raise ValueError("Dominance requires a firm terminal and positive finite USD/MWh anchors")
    terminal_envelope = None
    if terminal_of_cuts is not None:
        if matched_frequency_cuts is None:
            raise ValueError("Terminal-aware OF cuts require the matched UF frequency envelope")
        terminal_envelope = terminal_of_cuts.set_index("hydro_online").sort_index()
        if list(terminal_envelope.index) != list(range(20)):
            raise ValueError("Expected one terminal OF export cap for each online count 0..19")
        if not terminal_envelope.max_hvdc_export_mw.between(0.0, 45.0).all():
            raise ValueError("Terminal OF export caps must lie in [0, 45] MW on the 300-MVA regional base")
        if not 0.0 <= hvdc_export_target_mw <= 45.0 or hvdc_shortfall_penalty_usd_mwh < 0.0:
            raise ValueError("Invalid HVDC export target or shortfall penalty")
    net = build_dc_network()
    groups = build_generator_groups()
    inputs = build_hourly_inputs(net, groups, n_hours, start_hour, month=month, day=day)
    cuts = build_dispatch_cuts() if matched_frequency_cuts is None else build_nonfrequency_dispatch_cuts()
    bus_ids = net["bus_ids"]
    idx_map = net["idx_map"]
    branches = net["branches"]
    n_bus = len(bus_ids)
    n_gen = len(groups)
    n_cont = len(net["contingencies"]) + 1 + int(terminal_of_cuts is not None)
    contingency_uids = [None] + list(net["contingencies"])
    if terminal_of_cuts is not None:
        contingency_uids.append("hvdc_block")
    b_matrices = [_build_b_bus(bus_ids, idx_map, branches, uid) for uid in contingency_uids]

    names: list[str] = []
    shapes: dict[str, tuple[int, ...]] = {}

    def alloc(name: str, shape: tuple[int, ...]) -> np.ndarray:
        start = len(names)
        size = int(np.prod(shape))
        names.extend([f"{name}_{i}" for i in range(size)])
        shapes[name] = shape
        return np.arange(start, start + size, dtype=int).reshape(shape)

    u = alloc("u", (n_hours, n_gen))
    p = alloc("p", (n_hours, n_gen, n_cont))
    theta = alloc("theta", (n_hours, n_bus, n_cont))
    start = alloc("start", (n_hours, n_gen))
    y = alloc("y", (n_hours, 20))
    gfm = alloc("gfm", (n_hours,))
    soc = alloc("soc", (n_hours,))
    pch = alloc("pch", (n_hours,))
    pdis = alloc("pdis", (n_hours,))
    curt = alloc("curt", (n_hours,))
    hvdc = alloc("hvdc", (n_hours,))
    hshort = alloc("hshort", (n_hours,))
    lshed = alloc("lshed", (n_hours, n_bus, n_cont))
    gain = int(alloc("common_gain", (1,))[0]) if dominance_anchor is not None else None
    n_vars = len(names)

    c = np.zeros(n_vars)
    lb = np.zeros(n_vars)
    ub = np.full(n_vars, np.inf)
    integrality = np.zeros(n_vars, dtype=int)
    for t in range(n_hours):
        for g_i, group in enumerate(groups):
            ub[u[t, g_i]] = 1.0
            integrality[u[t, g_i]] = 1
            if group["must_run"]:
                lb[u[t, g_i]] = 1.0
            ub[start[t, g_i]] = 1.0
            c[start[t, g_i]] = group["startup_cost_usd"]
            for c_i in range(n_cont):
                ub[p[t, g_i, c_i]] = group["pmax_mw"]
                if c_i == 0:
                    c[p[t, g_i, c_i]] = group["cost_usd_mwh"]
        for b_i in range(n_bus):
            for c_i in range(n_cont):
                lb[theta[t, b_i, c_i]] = -np.pi
                ub[theta[t, b_i, c_i]] = np.pi
        for n in range(20):
            ub[y[t, n]] = 1.0
            integrality[y[t, n]] = 1
            if matched_frequency_cuts is not None and not envelope.at[n, "admissible"]:
                ub[y[t, n]] = 0.0
        ub[gfm[t]] = 0.50
        c[gfm[t]] = GFM_RETROFIT_COST_USD
        ub[soc[t]] = 10.0
        c[soc[t]] = SOC_HOLDING_COST_USD
        ub[pch[t]] = 39.0
        ub[pdis[t]] = 15.0
        c[pch[t]] = BESS_THROUGHPUT_COST_USD_MWH
        c[pdis[t]] = BESS_THROUGHPUT_COST_USD_MWH
        ub[curt[t]] = 2000.0
        c[curt[t]] = CURTAILMENT_COST_USD_MWH
        ub[hvdc[t]] = 45.0 if terminal_of_cuts is not None else 0.0
        ub[hshort[t]] = hvdc_export_target_mw if terminal_of_cuts is not None else 0.0
        if firm_terminal:
            # Same contract and day-ahead storage trajectory for all paired policies.
            # Reach 5.5 MWh from 5 MWh once, leaving the BESS for frequency control.
            lb[hvdc[t]] = ub[hvdc[t]] = hvdc_export_target_mw
            ub[hshort[t]] = 0.
            lb[pch[t]] = ub[pch[t]] = .5 / .95 if t == 0 else 0.
            ub[pdis[t]] = 0.
        c[hshort[t]] = hvdc_shortfall_penalty_usd_mwh if terminal_of_cuts is not None else 0.0
        for b_i in range(n_bus):
            for c_i in range(n_cont):
                ub[lshed[t, b_i, c_i]] = float(inputs["load_mw"][t, b_i])
                c[lshed[t, b_i, c_i]] = float(load_shed_penalty_usd_mwh)

    rows: list[dict[int, float]] = []
    lower: list[float] = []
    upper: list[float] = []

    def add(row: dict[int, float], lo: float = -np.inf, hi: float = np.inf) -> None:
        rows.append(row)
        lower.append(lo)
        upper.append(hi)

    gen_by_bus: dict[int, list[int]] = {b: [] for b in bus_ids}
    for g_i, group in enumerate(groups):
        gen_by_bus[group["bus"]].append(g_i)

    for t in range(n_hours):
        for g_i, group in enumerate(groups):
            prev_u = u[t - 1, g_i] if t > 0 else None
            row = {int(start[t, g_i]): 1.0, int(u[t, g_i]): -1.0}
            if prev_u is not None:
                row[int(prev_u)] = 1.0
            add(row, 0.0, np.inf)
            for c_i in range(n_cont):
                add({int(p[t, g_i, c_i]): 1.0, int(u[t, g_i]): -float(inputs["availability_mw"][t, g_i])}, -np.inf, 0.0)
                p_min = float(group["pmin_mw"])
                if use_regional_cuts and per_unit_floor and group["is_hydro"] and c_i == 0:
                    p_min = max(p_min, hydro_loading_floor * group["pmax_mw"])
                add({int(p[t, g_i, c_i]): -1.0, int(u[t, g_i]): p_min}, -np.inf, 0.0)
                if t > 0:
                    ramp = max(group["ramp_mw_min"] * 60.0, 1.0)
                    add({int(p[t, g_i, c_i]): 1.0, int(p[t - 1, g_i, c_i]): -1.0}, -ramp, ramp)
                if c_i > 0:
                    corrective = max(0.20 * group["pmax_mw"], 1.0)
                    add({int(p[t, g_i, c_i]): 1.0, int(p[t, g_i, 0]): -1.0}, -corrective, corrective)

        for c_i in range(n_cont):
            b_mat = b_matrices[c_i]
            for b_i, bus in enumerate(bus_ids):
                row = {int(theta[t, b_i, c_i]): -float(b_mat[b_i, b_i])}
                for b_j in range(n_bus):
                    if b_j != b_i and abs(b_mat[b_i, b_j]) > 1e-12:
                        row[int(theta[t, b_j, c_i])] = -float(b_mat[b_i, b_j])
                for g_i in gen_by_bus[bus]:
                    row[int(p[t, g_i, c_i])] = 1.0 / S_BASE_MW
                if bus == 313:
                    row[int(pdis[t])] = 1.0 / S_BASE_MW
                    row[int(pch[t])] = -1.0 / S_BASE_MW
                row[int(lshed[t, b_i, c_i])] = 1.0 / S_BASE_MW
                # The HVDC terminal is a base-case PQ load at Bus 315. Its block
                # contingency removes that load while retaining every branch.
                if terminal_of_cuts is not None and bus == 315 and contingency_uids[c_i] != "hvdc_block":
                    row[int(hvdc[t])] = -1.0 / S_BASE_MW
                add(row, float(inputs["load_mw"][t, b_i]) / S_BASE_MW, float(inputs["load_mw"][t, b_i]) / S_BASE_MW)
            add({int(theta[t, idx_map[net["slack_bus"]], c_i]): 1.0}, 0.0, 0.0)
            for br in branches:
                if contingency_uids[c_i] == br["uid"]:
                    continue
                i, j = idx_map[br["from_bus"]], idx_map[br["to_bus"]]
                y_br, tap = _branch_coefficients(br)
                rating = br["rating_mw"] / S_BASE_MW
                add({int(theta[t, i, c_i]): y_br / tap, int(theta[t, j, c_i]): -y_br / tap}, -rating, rating)

        renewable_idx = [g_i for g_i, group in enumerate(groups) if group["is_renewable"]]
        add({int(curt[t]): 1.0, **{int(p[t, g_i, 0]): 1.0 for g_i in renewable_idx}}, float(np.sum(inputs["availability_mw"][t, renewable_idx])), float(np.sum(inputs["availability_mw"][t, renewable_idx])))
        if t == 0:
            add({int(soc[t]): 1.0, int(pch[t]): -0.95, int(pdis[t]): 1.0 / 0.95}, 5.0, 5.0)
        else:
            add({int(soc[t]): 1.0, int(soc[t - 1]): -1.0, int(pch[t]): -0.95, int(pdis[t]): 1.0 / 0.95}, 0.0, 0.0)

        if use_regional_cuts:
            add({int(y[t, n]): 1.0 for n in range(20)}, 1.0, 1.0)
            add(
                {**{int(u[t, g_i]): 1.0 for g_i, group in enumerate(groups) if group["is_hydro"]}, **{int(y[t, n]): -float(n) for n in range(20)}},
                0.0,
                0.0,
            )
            add({int(gfm[t]): 1.0, **{int(y[t, n]): -float(cuts["min_gfm_share"][n]) for n in range(20)}}, 0.0, np.inf)
            if firm_terminal:
                add({int(gfm[t]): 1., **{int(y[t, n]): -float(v)
                    for n, v in admitted.gfm_floor.items()}}, 0., 0.)
            if matched_frequency_cuts is None:
                add({int(y[t, n]): float(n) for n in range(20)}, float(max(cuts["n_req_pcrit_64p5mw"], cuts["n_req_overfreq_45mw"])), np.inf)
            add({int(y[t, n]): float(n) for n in range(20)}, float(cuts["n_dynamic_min"]), np.inf)
            hydro_output_row = {int(p[t, g_i, 0]): 1.0 for g_i, group in enumerate(groups) if group["is_hydro"]}
            hydro_capacity_row = {int(u[t, g_i]): group["pmax_mw"] for g_i, group in enumerate(groups) if group["is_hydro"]}
            if not per_unit_floor:
                add({**hydro_output_row, **{i: -hydro_loading_floor * cap for i, cap in hydro_capacity_row.items()}}, 0.0, np.inf)
            add({**hydro_output_row, **{i: -MAX_FLEET_LOADING * cap for i, cap in hydro_capacity_row.items()}}, -np.inf, 0.0)
            if matched_frequency_cuts is not None and "max_mean_loading_pu" in admitted:
                for n, q_cap in admitted.max_mean_loading_pu.items():
                    if q_cap < MAX_FLEET_LOADING:
                        # Inactive counts recover the ordinary fleet cap even for unequal unit sizes.
                        relax = (MAX_FLEET_LOADING - q_cap) * sum(hydro_capacity_row.values())
                        row = {i: -q_cap * cap for i, cap in hydro_capacity_row.items()}
                        add({**hydro_output_row, **row, int(y[t, n]): relax}, -np.inf, relax)
            if matched_frequency_cuts is None:
                max_soc = cuts["max_safe_soc"]
            else:
                max_soc = envelope["max_soc_pu"].fillna(0.0)
            add({int(soc[t]): 1.0, **{int(y[t, n]): -10.0 * float(max_soc[n]) for n in range(20)}}, -np.inf, 0.0)
            add({int(soc[t]): 1.0}, 5.5, np.inf)
            if matched_frequency_cuts is None:
                add({int(p[t, g_i, 0]): 1.0 for g_i in renewable_idx}, -np.inf, float(np.sum(inputs["availability_mw"][t, renewable_idx]) - max(cuts["min_sustained_reserve_mw"], 50.0)))
            else:
                min_headroom = envelope["min_headroom_mw"].fillna(0.0)
                add({int(curt[t]): 1.0, **{int(y[t, n]): -float(min_headroom[n]) for n in range(20)}}, 0.0, np.inf)
            if terminal_envelope is not None:
                add(
                    {int(hvdc[t]): 1.0, **{int(y[t, n]): -float(terminal_envelope.at[n, "max_hvdc_export_mw"]) for n in range(20)}},
                    -np.inf,
                    0.0,
                )
                add({int(hvdc[t]): 1.0, int(hshort[t]): 1.0}, float(hvdc_export_target_mw), np.inf)

    add({int(soc[n_hours - 1]): 1.0}, 5.0, np.inf)
    hydro_idx = [g_i for g_i, group in enumerate(groups) if group["is_hydro"]]
    add({int(p[t, g_i, 0]): 1.0 for t in range(n_hours) for g_i in hydro_idx}, -np.inf, float(np.sum(inputs["availability_mw"][:, hydro_idx])))

    if spill_limit_mwh is not None:
        if not firm_terminal or not np.isfinite(spill_limit_mwh) or spill_limit_mwh < 0:
            raise ValueError("Use a finite, nonnegative spill budget with a firm terminal")
        # One hour per period. Keep prices and the original USD objective unchanged.
        add({int(curt[t]): 1.0 for t in range(n_hours)}, -np.inf, spill_limit_mwh)
        ub[lshed] = 0.
    objective = c
    if gain is not None:
        cost_anchor, spill_anchor = dominance_anchor
        # Common gain in USD. Permit negative values so a failed comparison
        # is distinguishable from an infeasible physical dispatch.
        lb[gain], ub[gain] = -np.inf, np.inf
        ub[lshed] = 0.
        add({**{int(i): c[i] for i in np.flatnonzero(c)}, gain: 1.}, -np.inf, cost_anchor)
        add({**{int(i): CURTAILMENT_COST_USD_MWH for i in curt}, gain: 1.},
            -np.inf, CURTAILMENT_COST_USD_MWH * spill_anchor)
        objective = np.zeros_like(c)
        objective[gain] = -1.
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
        c=objective,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(a_mat, np.asarray(lower), np.asarray(upper)),
        options={"time_limit": time_limit_s, "mip_rel_gap": mip_rel_gap, "disp": False},
    )
    context = {
        "study_date": f"2020-{month:02d}-{day:02d}", "start_hour": start_hour, "n_hours": n_hours,
        "load_shed_penalty_usd_mwh": float(load_shed_penalty_usd_mwh),
        "hydro_loading_floor": hydro_loading_floor if use_regional_cuts else None,
        "hydro_loading_floor_basis": ("online_unit" if per_unit_floor else "fleet_average") if use_regional_cuts else None,
        "terminal_of_constraints": bool(terminal_of_cuts is not None),
        "hvdc_export_target_mw": float(hvdc_export_target_mw) if terminal_of_cuts is not None else None,
        "hvdc_shortfall_penalty_usd_mwh": float(hvdc_shortfall_penalty_usd_mwh) if terminal_of_cuts is not None else None,
    }
    common = {
        "use_regional_cuts": bool(use_regional_cuts), "contingencies": list(contingency_uids[1:]),
        "n_generator_groups": n_gen, "hourly_load_mw": inputs["load_mw"].sum(axis=1).tolist(),
    }
    if result.status == 2:
        return {**common, "status": "infeasible", "metrics": {**context, "solver_status": "infeasible",
                "solver_status_code": int(result.status), "solver_message": str(result.message)}}
    if result.x is None or result.status not in (0, 1):
        raise RuntimeError(f"Network SCUC failed: status={result.status}, message={result.message}")
    # A time-limited incumbent is kept only together with its reported optimality gap.
    solver_status = "optimal" if result.status == 0 else "time_limit"

    schedule_rows: list[dict[str, Any]] = []
    flow_rows: list[dict[str, Any]] = []
    for t in range(n_hours):
        n_h = int(sum(round(result.x[u[t, g_i]]) for g_i, group in enumerate(groups) if group["is_hydro"]))
        gfm_share = float(result.x[gfm[t]])
        soc_mwh = float(result.x[soc[t]])
        renewable_headroom = float(result.x[curt[t]])
        for g_i, group in enumerate(groups):
            row: dict[str, Any] = {
                "hour_index": t,
                "hour": (start_hour + t) % 24,
                "date": (date(2020, month, day) + timedelta(days=(start_hour + t) // 24)).isoformat(),
                "gen_group": group["id"],
                "bus": group["bus"],
                "unit_type": group["unit_type"],
                "is_hydro": group["is_hydro"],
                "is_renewable": group["is_renewable"],
                "online": int(round(result.x[u[t, g_i]])),
                "nameplate_mw": group["pmax_mw"],
                "availability_mw": float(inputs["availability_mw"][t, g_i]),
                "p_base_mw": float(result.x[p[t, g_i, 0]]),
                "headroom_mw": float(inputs["availability_mw"][t, g_i] - result.x[p[t, g_i, 0]]) if group["is_renewable"] else 0.0,
                "gfm_share": gfm_share,
                "soc_mwh": soc_mwh,
                "bess_charge_mw": float(result.x[pch[t]]),
                "bess_discharge_mw": float(result.x[pdis[t]]),
                "renewable_headroom_mw": renewable_headroom,
                "hvdc_export_mw": float(result.x[hvdc[t]]),
                "hvdc_export_shortfall_mw": float(result.x[hshort[t]]),
                "load_shed_base_mw": float(np.sum(result.x[lshed[t, :, 0]])),
                **{f"load_shed_c{c_i}_mw": float(np.sum(result.x[lshed[t, :, c_i]])) for c_i in range(1, n_cont)},
            }
            for c_i in range(1, n_cont):
                row[f"p_c{c_i}_mw"] = float(result.x[p[t, g_i, c_i]])
            schedule_rows.append(row)
        for c_i in range(n_cont):
            for br in branches:
                if contingency_uids[c_i] == br["uid"]:
                    continue
                i, j = idx_map[br["from_bus"]], idx_map[br["to_bus"]]
                y_br, tap = _branch_coefficients(br)
                flow = (y_br / tap) * (result.x[theta[t, i, c_i]] - result.x[theta[t, j, c_i]]) * S_BASE_MW
                flow_rows.append(
                    {
                        "hour_index": t,
                        "contingency": "base" if c_i == 0 else contingency_uids[c_i],
                        "branch_uid": br["uid"],
                        "flow_mw": float(flow),
                        "rating_mw": float(br["rating_mw"]),
                        "loading_pct": round(abs(float(flow)) / max(br["rating_mw"], 1e-9) * 100.0, 4),
                    }
                )
    schedule = pd.DataFrame(schedule_rows)
    flow_df = pd.DataFrame(flow_rows)
    security, hourly_security = _network_post_evaluation(schedule, flow_df, terminal_of_cuts)
    fuel_usd_mwh = np.array([group["cost_usd_mwh"] for group in groups])
    startup_usd = np.array([group["startup_cost_usd"] for group in groups])
    base_shed_mwh = float(np.sum(result.x[lshed[:, :, 0]]))
    contingency_shed_mwh = float(np.sum(result.x[lshed[:, :, 1:]]))
    # Preventive cost excludes every shedding penalty so it is comparable across penalties.
    cost_parts = {
        "fuel_cost_usd": float(np.sum(result.x[p[:, :, 0]] * fuel_usd_mwh[None, :])),
        "startup_cost_usd": float(np.sum(result.x[start] * startup_usd[None, :])),
        "gfm_cost_usd": GFM_RETROFIT_COST_USD * float(np.sum(result.x[gfm])),
        "soc_cost_usd": SOC_HOLDING_COST_USD * float(np.sum(result.x[soc])),
        "bess_cost_usd": BESS_THROUGHPUT_COST_USD_MWH * float(np.sum(result.x[pch]) + np.sum(result.x[pdis])),
        "curtailment_cost_usd": CURTAILMENT_COST_USD_MWH * float(np.sum(result.x[curt])),
    }
    dispatch_cost_usd = float(sum(cost_parts.values()))
    hvdc_export_mwh = float(np.sum(result.x[hvdc]))
    hvdc_shortfall_mwh = float(np.sum(result.x[hshort]))
    hvdc_shortfall_cost_usd = hvdc_shortfall_penalty_usd_mwh * hvdc_shortfall_mwh
    hvdc_block_shed_mwh = float(np.sum(result.x[lshed[:, :, -1]])) if terminal_of_cuts is not None else 0.0
    metrics = {
        **context,
        "total_cost_usd": round(float(c @ result.x) if gain is not None else float(result.fun), 2),
        "dispatch_cost_usd": round(dispatch_cost_usd, 2),
        "hvdc_shortfall_cost_usd": round(hvdc_shortfall_cost_usd, 2),
        **{key: round(value, 2) for key, value in cost_parts.items()},
        "base_load_shed_cost_usd": round(load_shed_penalty_usd_mwh * base_shed_mwh, 2),
        "contingency_load_shed_cost_usd": round(load_shed_penalty_usd_mwh * contingency_shed_mwh, 2),
        "solver_status": solver_status,
        "mip_gap": None if result.mip_gap is None else round(float(result.mip_gap), 6),
        "mip_dual_bound_usd": None if gain is not None or result.mip_dual_bound is None else round(float(result.mip_dual_bound), 2),
        **({"common_gain_usd": float(-result.fun),
            "common_gain_upper_usd": None if result.mip_dual_bound is None else float(-result.mip_dual_bound),
            "cost_anchor_usd": cost_anchor, "spill_anchor_mwh": spill_anchor} if gain is not None else {}),
        "renewable_curtailment_mwh": round(float(np.sum(schedule.groupby("hour_index")["renewable_headroom_mw"].first())), 2),
        "hvdc_export_mwh": round(hvdc_export_mwh, 2),
        "hvdc_export_shortfall_mwh": round(hvdc_shortfall_mwh, 2),
        "min_hvdc_export_mw": round(float(schedule.groupby("hour_index")["hvdc_export_mw"].first().min()), 2),
        "max_hvdc_export_mw": round(float(schedule.groupby("hour_index")["hvdc_export_mw"].first().max()), 2),
        "hvdc_block_load_shed_mwh": round(hvdc_block_shed_mwh, 2),
        "load_shed_mwh": round(base_shed_mwh, 2),
        "max_contingency_load_shed_mw": round(float(np.max(np.sum(result.x[lshed[:, :, 1:]], axis=1))), 2),
        "contingency_load_shed_mwh": round(contingency_shed_mwh, 2),
        **{
            f"contingency_{contingency_uids[c_i]}_load_shed_mwh": round(float(np.sum(result.x[lshed[:, :, c_i]])), 2)
            for c_i in range(1, n_cont)
        },
        "average_gfm_share_pct": round(float(np.mean(schedule.groupby("hour_index")["gfm_share"].first())) * 100.0, 2),
        "min_hydro_online": int(schedule[schedule["is_hydro"]].groupby("hour_index")["online"].sum().min()),
        **security,
    }
    return {
        **common,
        "status": solver_status,
        "metrics": metrics,
        "schedule": schedule,
        "branch_flows": flow_df,
        "hourly_security": hourly_security,
    }


def _cost_increase_pct(reference: float, value: float) -> float:
    return round(100.0 * (value - reference) / max(reference, 1e-9), 2)


def _cost_increase_bounds_pct(baseline: dict[str, Any], secured: dict[str, Any]) -> list[float] | None:
    """Outward-rounded interval for the increase in total objective, including any shedding penalties."""
    if baseline["mip_dual_bound_usd"] is None or secured["mip_dual_bound_usd"] is None:
        return None
    # Certify the interval even after both objective and dual bound have been rounded to cents.
    lo = (secured["mip_dual_bound_usd"] - 0.005) / (baseline["total_cost_usd"] + 0.005) - 1.0
    hi = (secured["total_cost_usd"] + 0.005) / (baseline["mip_dual_bound_usd"] - 0.005) - 1.0
    return [math.floor(lo * 10000) / 100, math.ceil(hi * 10000) / 100]


_RESULT_SUFFIXES = {"schedule": "24h", "branch_flows": "flows_24h", "hourly_security": "security_24h"}


def refresh_network_replays(prefix: str = "network_scuc") -> dict[str, Any]:
    """Re-evaluate published feasible schedules without changing their commitments or solver objectives."""
    if prefix not in {"network_scuc", "network_scuc_jan1"}:
        raise ValueError("Expected a published high/low-floor comparison prefix")
    path = RESULTS_DIR / f"{prefix}_summary.json"
    summary = json.loads(path.read_text(encoding="utf-8"))
    replays = {}
    for arm in ("baseline", "secured_low_loading", "secured"):
        if summary[arm]["solver_status"] == "infeasible":
            continue
        base = f"{prefix}_{arm}"
        sched = pd.read_csv(RESULTS_DIR / f"{base}_24h.csv")
        flows = pd.read_csv(RESULTS_DIR / f"{base}_flows_24h.csv")
        metrics, replay = _network_post_evaluation(sched, flows)
        summary[arm].update(metrics)
        replays[RESULTS_DIR / f"{base}_security_24h.csv"] = replay
    for destination, replay in replays.items():
        staged = destination.with_suffix(".csv.tmp")
        replay.to_csv(staged, index=False)
        staged.replace(destination)
    staged = path.with_suffix(".json.tmp")
    staged.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    staged.replace(path)
    return summary


def _hydro_loading_feasibility(month: int, day: int, start_hour: int) -> pd.DataFrame:
    """Availability-only necessary conditions; the full network MILP determines feasibility."""
    net = build_dc_network()
    groups = build_generator_groups()
    data = build_hourly_inputs(net, groups, 24, start_hour, month=month, day=day)
    hydro_idx = [i for i, group in enumerate(groups) if group["is_hydro"]]
    rated_mw = np.array([groups[i]["pmax_mw"] for i in hydro_idx])
    if not np.allclose(rated_mw, rated_mw[0]):
        raise ValueError("The equal-nameplate RTS hydro certificate requires a common unit rating")
    cuts = build_dispatch_cuts()
    k = int(max(cuts["n_req_pcrit_64p5mw"], cuts["n_req_overfreq_45mw"], cuts["n_dynamic_min"]))
    availability = data["availability_mw"][:, hydro_idx]
    best = np.sort(availability, axis=1)[:, -k:]
    required_mw = rated_mw[0] * MAIN_HYDRO_LOADING_FLOOR
    return pd.DataFrame({
        "hour_index": np.arange(24), "hour": (start_hour + np.arange(24)) % 24,
        "date": [(date(2020, month, day) + timedelta(days=(start_hour + h) // 24)).isoformat() for h in range(24)],
        "required_units": k, "required_unit_mw": required_mw,
        "eligible_units": np.sum(availability >= required_mw - 1e-9, axis=1),
        "kth_highest_unit_availability_mw": best[:, 0],
        "max_fleet_q0_at_required_units": best.mean(axis=1) / rated_mw[0],
    })


def write_network_scuc_comparison(baseline: dict, secured_low_loading: dict, secured: dict, *,
                                  prefix: str = "network_scuc") -> dict[str, Any]:
    """Publish a matched 24-h comparison, retaining explicit infeasibility instead of fabricated schedules."""
    cases = {"baseline": baseline, "secured_low_loading": secured_low_loading, "secured": secured}
    metrics = {name: case["metrics"] for name, case in cases.items()}
    study_date = date.fromisoformat(metrics["baseline"]["study_date"])
    start_hour = metrics["baseline"]["start_hour"]
    floors = {"baseline": None, "secured_low_loading": LOW_HYDRO_LOADING_FLOOR, "secured": MAIN_HYDRO_LOADING_FLOOR}
    for name, case in cases.items():
        m = case["metrics"]
        if (m["study_date"] != study_date.isoformat() or m["start_hour"] != start_hour or m["n_hours"] != 24
                or m["hydro_loading_floor"] != floors[name]
                or (name != "baseline" and m["hydro_loading_floor_basis"] != "online_unit")
                or (m.get("load_shed_penalty_usd_mwh", 500.0) != metrics["baseline"]["load_shed_penalty_usd_mwh"])
                or case["contingencies"] != baseline["contingencies"]
                or not np.allclose(case["hourly_load_mw"], baseline["hourly_load_mw"])):
            raise ValueError(f"Mismatched network SCUC case: {name}")
    cert = _hydro_loading_feasibility(study_date.month, study_date.day, start_hour)
    summary = {
        **metrics,
        "study_date": study_date.isoformat(), "start_hour": start_hour, "n_hours": 24,
        "hydro_loading_feasibility": {
            "required_units": int(cert["required_units"].iloc[0]),
            "required_unit_mw": float(cert["required_unit_mw"].iloc[0]),
            "min_eligible_units": int(cert["eligible_units"].min()),
            "max_eligible_units": int(cert["eligible_units"].max()),
            "hours_below_required_count": int((cert["eligible_units"] < cert["required_units"]).sum()),
            "min_kth_highest_unit_availability_mw": float(cert["kth_highest_unit_availability_mw"].min()),
            "max_kth_highest_unit_availability_mw": float(cert["kth_highest_unit_availability_mw"].max()),
            "max_fleet_q0_at_required_units": float(cert["max_fleet_q0_at_required_units"].max()),
        },
        "contingencies": baseline["contingencies"],
        "n_generator_groups": baseline["n_generator_groups"],
        "load_shed_penalty_usd_mwh": baseline["metrics"]["load_shed_penalty_usd_mwh"],
        "daily_load_gwh": round(float(np.sum(baseline["hourly_load_mw"])) / 1000.0, 3),
        "peak_load_mw": round(float(np.max(baseline["hourly_load_mw"])), 2),
        "thermal_capacity_mw": round(
            float(
                sum(group["pmax_mw"] for group in build_generator_groups() if not (group["is_hydro"] or group["is_renewable"]))
            ),
            2,
        ),
        "scope": "Common RTS-GMLC five-minute inputs averaged hourly; individual preventive hydro loading floor "
                 "and fleet-average cap in the two secured cases. Three identical N-1 line outages with corrective "
                 "redispatch bounded to 20% of nameplate. Regional frequency replay uses preventive schedules.",
    }
    for label, reference, compared in (("", "baseline", "secured"), ("low_loading_", "baseline", "secured_low_loading"),
                                       ("high_vs_low_", "secured_low_loading", "secured")):
        ref, comp = metrics[reference], metrics[compared]
        available = "total_cost_usd" in ref and "total_cost_usd" in comp
        summary[label + "cost_increase_pct"] = _cost_increase_pct(ref["total_cost_usd"], comp["total_cost_usd"]) if available else None
        summary[label + "dispatch_cost_increase_pct"] = _cost_increase_pct(ref["dispatch_cost_usd"], comp["dispatch_cost_usd"]) if available else None
        summary[label + "cost_increase_bounds_pct"] = _cost_increase_bounds_pct(ref, comp) if available else None
    summary_path = RESULTS_DIR / f"{prefix}_summary.json"
    summary_path.unlink(missing_ok=True)
    for name, case in cases.items():
        for field, suffix in _RESULT_SUFFIXES.items():
            path = RESULTS_DIR / f"{prefix}_{name}_{suffix}.csv"
            if case["status"] == "infeasible":
                path.unlink(missing_ok=True)
            else:
                frame = case[field]
                periods = start_hour + frame["hour_index"]
                frame = frame.assign(date=(periods // 24).map(lambda d: (study_date + timedelta(days=d)).isoformat()),
                                     hour=periods % 24)
                frame.to_csv(path, index=False)
    cert.to_csv(RESULTS_DIR / f"{prefix}_hydro_loading_feasibility.csv", index=False)
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def run_network_scuc_comparison(*, month: int = 7, day: int = 13, start_hour: int = 4,
                                prefix: str = "network_scuc") -> dict[str, Any]:
    options = dict(n_hours=24, time_limit_s=FULL_DAY_TIME_LIMIT_S, month=month, day=day, start_hour=start_hour)
    baseline = solve_network_scuc(False, **options)
    low = solve_network_scuc(True, **options, hydro_loading_floor=LOW_HYDRO_LOADING_FLOOR)
    main = solve_network_scuc(True, **options, hydro_loading_floor=MAIN_HYDRO_LOADING_FLOOR)
    return write_network_scuc_comparison(baseline, low, main, prefix=prefix)


_PENALTY_STUDY_SCOPE = (
    "2020-01-01 00:00, 24 hourly intervals; original secured fleet-average q0 floor of 0.18. "
    "Preventive cost excludes penalties; emergency shedding is summed over three N-1 outages."
)


def run_network_scuc_load_shed_sensitivity() -> dict[str, Any]:
    """Split preventive dispatch cost from emergency shedding over alternative shedding penalties."""
    rows: list[dict[str, Any]] = []
    cases: list[dict[str, Any]] = []
    for penalty in (100.0, 500.0, 2000.0):
        metrics: dict[str, dict[str, Any]] = {}
        for name, use_regional_cuts in (("baseline", False), ("secured", True)):
            result = solve_network_scuc(
                use_regional_cuts=use_regional_cuts,
                n_hours=24,
                start_hour=0,
                time_limit_s=FULL_DAY_TIME_LIMIT_S,
                load_shed_penalty_usd_mwh=penalty,
                hydro_loading_floor=LOW_HYDRO_LOADING_FLOOR,
                per_unit_floor=False,
            )
            metrics[name] = result["metrics"]
            rows.append({"case": name, **result["metrics"], "scope": _PENALTY_STUDY_SCOPE})
        cases.append(
            {
                "load_shed_penalty_usd_mwh": penalty,
                "baseline": metrics["baseline"],
                "secured": metrics["secured"],
                "cost_increase_pct": _cost_increase_pct(
                    metrics["baseline"]["total_cost_usd"], metrics["secured"]["total_cost_usd"]
                ),
                "dispatch_cost_increase_pct": _cost_increase_pct(
                    metrics["baseline"]["dispatch_cost_usd"], metrics["secured"]["dispatch_cost_usd"]
                ),
                "cost_increase_bounds_pct": _cost_increase_bounds_pct(metrics["baseline"], metrics["secured"]),
            }
        )
    summary = {
        "cases": cases, "scope": _PENALTY_STUDY_SCOPE,
        "study_date": "2020-01-01", "start_hour": 0, "secured_hydro_loading_floor": LOW_HYDRO_LOADING_FLOOR,
        "secured_hydro_loading_floor_basis": "fleet_average",
    }
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "network_scuc_load_shed_sensitivity.csv", index=False)
    (RESULTS_DIR / "network_scuc_load_shed_sensitivity.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_or_run_network_scuc_load_shed_sensitivity(force_rerun: bool = False) -> dict[str, Any]:
    summary_path = RESULTS_DIR / "network_scuc_load_shed_sensitivity.json"
    csv_path = RESULTS_DIR / "network_scuc_load_shed_sensitivity.csv"
    if not force_rerun and summary_path.exists() and csv_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cases = summary.get("cases", [])
        if [case["load_shed_penalty_usd_mwh"] for case in cases] == [100.0, 500.0, 2000.0]:
            if (summary.get("study_date") == "2020-01-01"
                    and summary.get("secured_hydro_loading_floor_basis") == "fleet_average"
                    and summary.get("secured_hydro_loading_floor") == LOW_HYDRO_LOADING_FLOOR):
                return summary
            if ("study_date" not in summary and
                    all(case["secured"]["min_hydro_loading"] == LOW_HYDRO_LOADING_FLOOR for case in cases)):
                # Label the original complete Jan-1 study without treating it as a unitwise-floor experiment.
                summary.update(study_date="2020-01-01", start_hour=0, secured_hydro_loading_floor=LOW_HYDRO_LOADING_FLOOR,
                               secured_hydro_loading_floor_basis="fleet_average", scope=_PENALTY_STUDY_SCOPE)
                frame = pd.read_csv(csv_path)
                frame["scope"] = _PENALTY_STUDY_SCOPE
                frame.to_csv(csv_path, index=False)
                summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
                return summary
    return run_network_scuc_load_shed_sensitivity()


def load_or_run_network_scuc_comparison(force_rerun: bool = False, *, month: int = 7, day: int = 13,
                                        start_hour: int = 4, prefix: str = "network_scuc") -> dict[str, Any]:
    summary_path = RESULTS_DIR / f"{prefix}_summary.json"
    if not force_rerun and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        floors = {"baseline": None, "secured_low_loading": LOW_HYDRO_LOADING_FLOOR, "secured": MAIN_HYDRO_LOADING_FLOOR}
        if (summary.get("study_date") == date(2020, month, day).isoformat() and summary.get("start_hour") == start_hour
                and (RESULTS_DIR / f"{prefix}_hydro_loading_feasibility.csv").is_file()):
            for name, floor in floors.items():
                m = summary.get(name, {})
                if (m.get("n_hours") != 24 or m.get("hydro_loading_floor") != floor
                        or (floor is not None and m.get("hydro_loading_floor_basis") != "online_unit")):
                    break
                files = [RESULTS_DIR / f"{prefix}_{name}_{suffix}.csv" for suffix in _RESULT_SUFFIXES.values()]
                if any(path.exists() != (m["solver_status"] != "infeasible") for path in files):
                    break
            else:
                return summary
    return run_network_scuc_comparison(month=month, day=day, start_hour=start_hour, prefix=prefix)
