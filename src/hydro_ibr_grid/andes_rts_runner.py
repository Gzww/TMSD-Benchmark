# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd

os.environ.setdefault("MPMATH_NOGMPY", "1")
os.environ.setdefault("SYMPY_GROUND_TYPES", "python")
import andes

from src.types import ReserveBudget
from src.hydro_ibr_grid.hygov_dual_extremum import (
    HydroDispatchState,
    extract_directional_events,
    simulate_bidirectional_contingency,
)
from src.hydro_ibr_grid.analytical_bounds import load_grid_params

CAPSULE_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = CAPSULE_DIR
from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()
from src.hydro_ibr_grid._data_store import get_datasets_dir
RTS_MATPOWER_PATH = (
    get_datasets_dir() / "raw" / "RTS-GMLC" / "RTS_Data" / "FormattedData" / "MATPOWER" / "RTS_GMLC.m"
)
HVDC_TERMINAL_BUS = 315
HVDC_TERMINAL_EXPORT_PU = 0.15
HVDC_TERMINAL_POWER_FACTOR = 0.95


@dataclass(frozen=True)
class AndesRTSTrace:
    """73-Bus RTS-GMLC nonlinear multi-machine & multi-converter DAE verification result from CURENT/andes 2.0."""

    scenario_name: str
    first_extremum_hz: float | None
    second_extremum_hz: float | None
    t_ext1_s: float | None
    t_ext2_s: float | None
    dominant_event: str
    dominance_gap_hz: float | None
    v_min_73bus_pu: float
    v_max_73bus_pu: float
    pll_freq_dev_peak_hz: float
    rmse_vs_reduced_hz: float | None
    elapsed_s: float
    csv_path: str
    tds_busted: bool = False
    max_rotor_angle_spread_deg: float = 0.0
    tds_error_msg: str = ""
    observed_first_hz: float | None = None
    observed_second_hz: float | None = None
    observed_first_time_s: float | None = None
    observed_second_time_s: float | None = None
    observed_gap_hz: float | None = None
    window_endpoint_hz: float | None = None
    worst_abs_hz: float | None = None
    worst_time_s: float | None = None
    worst_kind: str | None = None
    disturbance_mapping: str = "global_pq"
    hvdc_terminal_bus: int | None = None
    hvdc_terminal_export_pu: float = 0.0


class AndesReplayIncomplete(RuntimeError):
    """Power flow or time-domain integration failed to reach the requested state."""


def _observed_event_fields(t_post: np.ndarray, df_coi: np.ndarray, is_over: bool) -> dict:
    ev = extract_directional_events(t_post, df_coi, is_over)
    return {
        "first_extremum_hz": ev.first_hz, "second_extremum_hz": ev.second_hz,
        "t_ext1_s": ev.first_time_s, "t_ext2_s": ev.second_time_s,
        "dominance_gap_hz": ev.gap_hz, "dominant_event": ev.worst_kind,
        "observed_first_hz": ev.first_hz, "observed_second_hz": ev.second_hz,
        "observed_first_time_s": ev.first_time_s, "observed_second_time_s": ev.second_time_s,
        "observed_gap_hz": ev.gap_hz, "window_endpoint_hz": ev.end_hz,
        "worst_abs_hz": ev.worst_abs_hz, "worst_time_s": ev.worst_time_s,
        "worst_kind": ev.worst_kind,
    }


@functools.lru_cache(maxsize=1)
def _canonical_wecc_converter_defaults() -> tuple[dict, dict]:
    """Extract canonical WECC REECA1 and distributed ESD1 defaults from built-in ANDES reference cases."""
    s_reec = andes.load(andes.get_case("ieee14/ieee14_regcp1.xlsx"), setup=False, no_output=True)
    reec_kw = {
        k: v
        for k, v in s_reec.REECA1.as_df().to_dict("records")[0].items()
        if k not in ("idx", "u", "name", "reg", "busr")
    }
    reec_kw["Vref0"] = 0.0
    s_esd = andes.load(andes.get_case("ieee14/ieee14_esd1.xlsx"), setup=False, no_output=True)
    esd_kw = {
        k: v
        for k, v in s_esd.ESD1.as_df().to_dict("records")[0].items()
        if k
        not in (
            "idx",
            "u",
            "name",
            "bus",
            "gen",
            "busf",
            "Sn",
            "fn",
            "gammap",
            "gammaq",
            "SOCinit",
            "SOCmax",
            "SOCmin",
            "En",
            "ialim",
            "ft0",
            "ft1",
            "ft2",
            "ft3",
        )
    }
    return reec_kw, esd_kw


def build_rts73_andes_system(
    n_hydro_online: int = 5,
    n_hydro_total_ref: int = 19,
    q0_pu: float = 0.85,
    tw_rated_s: float = 2.0,
    gfm_share: float = 0.30,
    bess_soc0: float = 0.72,
    bess_energy_mwh: float = 10.0,
    hvdc_terminal_bus: int | None = None,
    hvdc_terminal_export_pu: float = HVDC_TERMINAL_EXPORT_PU,
    hvdc_terminal_power_factor: float = HVDC_TERMINAL_POWER_FACTOR,
) -> andes.system.System:
    """
    Build and converge the 73-bus, 120-line GridMod/RTS-GMLC AC power system in CURENT/andes 2.0:
      - Online synchronous hydro units across Areas 1..3: GENROU + EXDC2 + nonlinear HYGOV.
      - Legacy PLL-synchronized GFL renewable converters across Areas 1..3: PLL1 + REGCP1 + REECA1.
      - Voltage-source VSG GFM renewable converters across Areas 1..3: REGCV1 (double-loop PI + virtual rotor).
      - SoC-bounded battery energy storage converter in Area 3: ESD1 (SOCinit, SOCmax = 0.9835).
      - Optional explicit HVDC sending-end PQ terminal (default Bus 315) whose pre-event export is
        expressed on the 300-MVA reduced base and scaled by the same regional factor as the DAE.
      - Remaining active synchronous/condenser units: coherent GENROU + EXDC2 machines sized so total
        100-MVA system-base inertia equals 2 * H_sys(n_h) * s_eff with zero double-scaling.
    """
    params = load_grid_params()
    reec_kw, esd_kw = _canonical_wecc_converter_defaults()
    ss = andes.load(str(RTS_MATPOWER_PATH), setup=False, no_output=True, default_config=True)

    terminal_idx: int | None = None
    if hvdc_terminal_bus is not None:
        if not np.isfinite(hvdc_terminal_export_pu) or hvdc_terminal_export_pu <= 0.0:
            raise ValueError("hvdc_terminal_export_pu must be positive and finite")
        if not 0.80 <= hvdc_terminal_power_factor <= 1.0:
            raise ValueError("hvdc_terminal_power_factor must lie in [0.80, 1.00]")
        bus_table = ss.Bus.as_df().set_index("idx")
        if int(hvdc_terminal_bus) not in bus_table.index:
            raise ValueError(f"Unknown HVDC terminal bus: {hvdc_terminal_bus}")

    online_frac = float(np.clip(n_hydro_online / max(n_hydro_total_ref, 1), 0.05, 1.0))
    h_sys = params.h_base_ibr_s + params.h_hydro_full_s * online_frac
    kappa = float(np.clip(gfm_share, 0.05, 0.90))

    q0 = float(np.clip(q0_pu, 0.20, 0.96))
    pm0_unit = params.a_t * (q0 - params.q_nl_pu)
    g_min_tech = min(0.58, q0 - 0.05)

    pv_df = ss.PV.as_df()
    sl_df = ss.Slack.as_df()
    act_pv = pv_df[pv_df["u"] == 1].copy()
    act_pv["area"] = (act_pv["bus"].astype(int) // 100).astype(int)
    act_sl = sl_df[sl_df["u"] == 1].copy()

    # 1) Pick 6 active 230-kV synchronous hydro slots evenly across Areas 1, 2, 3 (2 per Area)
    hy_230 = act_pv[act_pv["Vn"] >= 230.0].copy()
    chosen_hy: list[pd.Series] = []
    for r_round in range(2):
        for ar in (1, 2, 3):
            sub_ar = hy_230[hy_230["area"] == ar]
            if len(sub_ar) > r_round:
                chosen_hy.append(sub_ar.iloc[r_round])

    used_idx = {int(r["idx"]) for r in chosen_hy}

    # 2) Pick 3 GFL (PLL1+REGCP1+REECA1) slots + 3 GFM (REGCV1) slots across Areas 1, 2, 3 + 1 ESD1 slot in Area 3
    rem_pv = act_pv[~act_pv["idx"].isin(used_idx)].copy()
    chosen_gfl: list[pd.Series] = []
    chosen_gfm: list[pd.Series] = []
    for ar in (1, 2, 3):
        sub_ar = rem_pv[(rem_pv["area"] == ar) & (rem_pv["p0"].abs() <= 1.6)].sort_values("p0")
        if len(sub_ar) >= 2:
            chosen_gfl.append(sub_ar.iloc[0])
            chosen_gfm.append(sub_ar.iloc[1])
            used_idx.add(int(sub_ar.iloc[0]["idx"]))
            used_idx.add(int(sub_ar.iloc[1]["idx"]))

    rem_a3 = act_pv[(~act_pv["idx"].isin(used_idx)) & (act_pv["area"] == 3)].sort_values("p0")
    esd_row = rem_a3.iloc[0]
    used_idx.add(int(esd_row["idx"]))

    # Scale GFL/GFM static generator pre-fault dispatch according to (1 - kappa) and kappa, and zero pre-fault BESS p0
    for r_gfl, r_gfm in zip(chosen_gfl, chosen_gfm):
        p_pair = max(0.20, float(r_gfl["p0"]) + float(r_gfm["p0"]))
        ss.PV.set("p0", int(r_gfl["idx"]), (1.0 - kappa) * p_pair, base="device")
        ss.PV.set("p0", int(r_gfm["idx"]), kappa * p_pair, base="device")
    ss.PV.set("p0", int(esd_row["idx"]), 0.0, base="device")

    n_hy_slots = len(chosen_hy)
    s_eff = float(n_hy_slots) / max(params.cap_max_pu * online_frac, 1e-3)
    m_target_tot = 2.0 * h_sys * s_eff
    d_target_tot = params.d_load_pu * s_eff

    other_gens = [r for _, r in act_sl.iterrows()] + [
        r for _, r in act_pv.iterrows() if int(r["idx"]) not in used_idx
    ]
    other_sn_list = [max(100.0, 1.85 * abs(float(r["p0"])) * 100.0) for r in other_gens]
    n_gfm_slots = len(chosen_gfm)
    # Total 100-MVA inertia-carrying base across hydro GENROU (100 MVA each), REGCV1 GFM (100 MVA each), and background GENROU
    total_inertia_sn_pu = float(n_hy_slots + n_gfm_slots) + float(sum(other_sn_list)) / 100.0
    m_per_100mva = m_target_tot / total_inertia_sn_pu
    d_per_100mva = d_target_tot / total_inertia_sn_pu

    # Attach synchronous hydro GENROU + EXDC2 + nonlinear HYGOV
    for row in chosen_hy:
        gidx = int(row["idx"])
        gbus = int(row["bus"])
        gvn = float(row["Vn"])
        ss.PV.set("p0", gidx, pm0_unit, base="device")
        syn_id = ss.add(
            "GENROU",
            dict(
                bus=gbus,
                gen=gidx,
                Sn=100.0,
                Vn=gvn,
                fn=50.0,
                M=m_per_100mva,
                D=d_per_100mva,
                ra=0.0,
                xl=0.08,
                xd=1.15,
                xq=1.05,
                xd1=params.xd_prime_pu,
                xq1=0.42,
                xd2=0.20,
                xq2=0.20,
                Td10=5.5,
                Td20=0.05,
                Tq10=0.4,
                Tq20=0.05,
            ),
        )
        ss.add(
            "EXDC2",
            dict(
                syn=syn_id,
                TR=0.02,
                KA=45.0,
                TA=0.05,
                KE=1.0,
                TE=0.8,
                KF1=0.04,
                TF1=1.0,
                VRMAX=5.0,
                VRMIN=-4.5,
            ),
        )
        ss.add(
            "HYGOV",
            dict(
                syn=syn_id,
                Sg=100.0,
                Tn=100.0,
                R=params.r_gov,
                r=1000.0,
                Tr=1.0,
                Tf=0.010,
                Tg=0.015,
                VELM=params.dg_max_pu_s,
                GMAX=1.18,
                GMIN=g_min_tech,
                Tw=float(tw_rated_s),
                At=params.a_t,
                qNL=params.q_nl_pu,
                Dt=0.0,
            ),
        )

    # Attach PLL-synchronized WECC GFL converters (PLL1 + REGCP1 + REECA1) across Areas 1..3
    # Keep identical 20-Hz SRF-PLL controller gains across all GFM shares for a fair controlled comparison
    kp_pll = 1.80
    ki_pll = 18.0
    for r_gfl in chosen_gfl:
        b_gfl = int(r_gfl["bus"])
        g_gfl = int(r_gfl["idx"])
        pll_id = ss.add("PLL1", dict(bus=b_gfl, fn=50.0, Kp=kp_pll, Ki=ki_pll, Tf=0.005, Tp=0.005))
        reg_id = ss.add(
            "REGCP1",
            dict(bus=b_gfl, gen=g_gfl, Sn=100.0, Tg=0.04, Khv=0.0, pll=pll_id, gammap=1.0, gammaq=1.0),
        )
        ss.add("REECA1", dict(reg=reg_id, **reec_kw))

    # Attach double-loop PI VSG GFM converters (REGCV1) across Areas 1..3
    for r_gfm in chosen_gfm:
        ss.add(
            "REGCV1",
            dict(
                bus=int(r_gfm["bus"]),
                gen=int(r_gfm["idx"]),
                Sn=100.0,
                fn=50.0,
                M=m_per_100mva,
                D=d_per_100mva,
                xs=params.x_gfm_vsg_pu,
                kw=0.0,
                kv=0.02,
                gammap=1.0,
                gammaq=1.0,
            ),
        )

    # Regional BusFreq probes (Area 1 Bus 122, Area 2 Bus 215, Area 3 Bus 316, plus ESD1 bus if distinct)
    probe_map: dict[int, str] = {}
    for b_probe in (122, 215, 316):
        probe_map[b_probe] = ss.add("BusFreq", dict(bus=b_probe, Tf=0.02, Tw=0.05, fn=50.0))

    b_esd = int(esd_row["bus"])
    bf_esd = probe_map.get(b_esd) or ss.add("BusFreq", dict(bus=b_esd, Tf=0.02, Tw=0.05, fn=50.0))
    esd_clean = dict(esd_kw)
    esd_clean["ddn"] = 0.0
    esd_clean["fdbd"] = -1.0
    ss.add(
        "ESD1",
        dict(
            bus=b_esd,
            gen=int(esd_row["idx"]),
            Sn=100.0,
            fn=50.0,
            busf=bf_esd,
            ialim=10.0,
            ft0=48.0,
            ft1=49.0,
            ft2=51.0,
            ft3=52.0,
            SOCinit=float(np.clip(bess_soc0, 0.05, 0.983)),
            SOCmax=params.bess_soc_cv_cutoff,
            SOCmin=params.bess_soc_min_cutoff,
            En=max(1.0, float(bess_energy_mwh)),
            gammap=1.0,
            gammaq=1.0,
            **esd_clean,
        ),
    )

    # Remaining synchronous condensers / background voltage-source backbone scaled by kappa (stiffer as GFM share rises)
    x_backbone = max(0.16, 0.44 - 0.55 * kappa)
    for r, sn_i in zip(other_gens, other_sn_list):
        syn_g = ss.add(
            "GENROU",
            dict(
                bus=int(r["bus"]),
                gen=int(r["idx"]),
                Sn=sn_i,
                Vn=float(r["Vn"]),
                fn=50.0,
                M=m_per_100mva,
                D=d_per_100mva,
                ra=0.0,
                xl=0.06,
                xd=0.95,
                xq=0.95,
                xd1=x_backbone,
                xq1=min(x_backbone + 0.05, 0.42),
                xd2=0.18,
                xq2=0.18,
                Td10=5.5,
                Td20=0.05,
                Tq10=0.4,
                Tq20=0.05,
            ),
        )
        ss.add(
            "EXDC2",
            dict(
                syn=syn_g,
                TR=0.02,
                KA=50.0,
                TA=0.05,
                KE=1.0,
                TE=0.8,
                KF1=0.04,
                TF1=1.0,
                VRMAX=5.5,
                VRMIN=-4.5,
            ),
        )

    if hvdc_terminal_bus is not None:
        bus_row = ss.Bus.as_df().set_index("idx").loc[int(hvdc_terminal_bus)]
        terminal_p0 = float(hvdc_terminal_export_pu) * s_eff
        terminal_q0 = terminal_p0 * float(np.tan(np.arccos(hvdc_terminal_power_factor)))
        terminal_idx = ss.add(
            "PQ",
            dict(
                bus=int(hvdc_terminal_bus),
                Vn=float(bus_row["Vn"]),
                p0=terminal_p0,
                q0=terminal_q0,
                vmax=1.20,
                vmin=0.80,
                u=1,
            ),
        )

    ss.PQ.config.pq2z = 0
    ss.PQ.config.p2p = 1.0
    ss.PQ.config.p2z = 0.0
    ss.PQ.config.q2q = 0.0
    ss.PQ.config.q2z = 1.0
    ss.ESD1.config.plim = 0

    ss.setup()
    ss.PFlow.run()
    ss._tmsd_s_eff = s_eff
    ss._tmsd_hvdc_terminal_uid = ss.PQ.idx2uid(terminal_idx) if terminal_idx is not None else None
    ss._tmsd_hvdc_terminal_bus = int(hvdc_terminal_bus) if hvdc_terminal_bus is not None else None
    ss._tmsd_hvdc_terminal_export_pu = float(hvdc_terminal_export_pu) if hvdc_terminal_bus is not None else 0.0
    # System-base M is already scaled by Sn/100 inside ANDES setup(); never double-multiply by Sn/100
    ss._tmsd_m_total = float(np.sum(ss.GENROU.M.v) + np.sum(ss.REGCV1.M.v))
    return ss


def run_andes_rts_contingency(
    scenario_name: str,
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc0: float,
    delta_p_dist_pu: float,
    gfm_share: float = 0.30,
    t_event_s: float = 1.0,
    post_horizon_s: float = 25.0,
    area3_localized: bool = False,
    disturbance_mapping: str | None = None,
    hvdc_terminal_bus: int | None = None,
    hvdc_terminal_export_pu: float = HVDC_TERMINAL_EXPORT_PU,
    hvdc_terminal_power_factor: float = HVDC_TERMINAL_POWER_FACTOR,
    *,
    output_dir: Path | None = None,
    require_completion: bool = False,
    compare_reduced: bool = True,
    anticipatory_sink: bool = False,
    bess_base_net_charge_mw: float = 0.0,
) -> AndesRTSTrace:
    """
    Execute a 73-bus RTS-GMLC nonlinear multi-machine & multi-converter DAE time-domain simulation
    in CURENT/andes 2.0 at 25-ms implicit-trapezoidal step resolution, coupling GENROU+HYGOV,
    PLL1+REGCP1+REECA1, REGCV1, and ESD1, and cross-validate against the reduced nonlinear model.
    """
    if anticipatory_sink:
        from src.hydro_ibr_grid.sink_control import anticipatory_sink_target

    if disturbance_mapping is None:
        if hvdc_terminal_bus is not None:
            disturbance_mapping = "hvdc_terminal"
        elif area3_localized:
            disturbance_mapping = "area3_localized"
        else:
            disturbance_mapping = "global_pq"
    if disturbance_mapping not in ("global_pq", "area3_localized", "hvdc_terminal"):
        raise ValueError(f"Unknown disturbance mapping: {disturbance_mapping}")
    if disturbance_mapping == "hvdc_terminal" and hvdc_terminal_bus is None:
        hvdc_terminal_bus = HVDC_TERMINAL_BUS

    t0_wall = time.perf_counter()
    params = load_grid_params()
    base_charge = float(bess_base_net_charge_mw) / params.s_base_mw
    if not -params.bess_p_discharge_max_pu <= base_charge <= params.bess_p_charge_max_pu:
        raise ValueError("Scheduled battery dispatch exceeds the DAE operating power range")
    ss = build_rts73_andes_system(
        n_hydro_online=hydro.n_online,
        n_hydro_total_ref=hydro.n_total,
        q0_pu=hydro.q0_per_unit_pu,
        tw_rated_s=hydro.tw_rated_s,
        gfm_share=gfm_share,
        bess_soc0=bess_soc0,
        bess_energy_mwh=ibr_budget.energy_mwh,
        hvdc_terminal_bus=hvdc_terminal_bus,
        hvdc_terminal_export_pu=hvdc_terminal_export_pu,
        hvdc_terminal_power_factor=hvdc_terminal_power_factor,
    )
    s_eff = float(getattr(ss, "_tmsd_s_eff"))
    if require_completion and not ss.PFlow.converged:
        raise AndesReplayIncomplete("Initial AC power flow did not converge")

    ss.TDS.config.criteria = 0
    ss.TDS.config.no_tqdm = 1
    ss.TDS.config.tstep = 0.025
    ss.TDS.init()
    if require_completion and not ss.TDS.test_ok:
        raise AndesReplayIncomplete("DAE initialization failed its residual test")

    p_pq_base = ss.PQ.Ppf.v.copy()
    pq_buses = np.asarray(ss.PQ.bus.v, dtype=int)
    terminal_uid = getattr(ss, "_tmsd_hvdc_terminal_uid", None)
    if disturbance_mapping == "hvdc_terminal":
        if terminal_uid is None:
            raise AndesReplayIncomplete("Explicit HVDC-terminal mapping requested without a terminal PQ device")
        p_pq_weights = np.zeros(len(p_pq_base), dtype=float)
        p_pq_weights[terminal_uid] = 1.0
    elif disturbance_mapping == "area3_localized":
        # Concentrate disturbance at peripheral Area 3 collector buses (Buses 301..325) to stress weak multi-infeed PLLs
        a3_mask = (pq_buses // 100 == 3).astype(float)
        p_pq_weights = np.maximum(p_pq_base, 0.05) * (0.85 * a3_mask + 0.15)
    else:
        p_pq_weights = np.maximum(p_pq_base, 0.05)
    p_pq_weights = p_pq_weights / np.sum(p_pq_weights)
    terminal_p0 = float(p_pq_base[terminal_uid]) if terminal_uid is not None else 0.0

    # Pre-contingency equilibrium verification window [0, t_event_s]
    ss.TDS.config.tf = t_event_s
    reached_event = ss.TDS.run()
    if require_completion and not reached_event:
        raise AndesReplayIncomplete(f"Pre-event integration stopped at {float(ss.dae.t):.6f} s: {ss.TDS.err_msg}")

    p_sust_cap = max(0.0, ibr_budget.sustained_mw / params.s_base_mw)
    e_imp_init = max(0.0, ibr_budget.fast_impulse_mws / params.s_base_mw)
    bess_cap_pus = max(1e-3, ibr_budget.energy_mwh * 3600.0 / params.s_base_mw)
    is_over = delta_p_dist_pu >= 0.0

    soc = float(np.clip(bess_soc0, 0.02, 0.999))
    e_used = 0.0
    p_sust = 0.0
    p_bess = 0.0
    df_lp = 0.0
    p_imp = 0.0

    # Exact 100-MVA system-base COI inertia weights across GENROU and REGCV1 virtual rotors
    m_genrou = ss.GENROU.M.v.copy()
    m_regcv1 = ss.REGCV1.M.v.copy()
    m_sum = float(np.sum(m_genrou) + np.sum(m_regcv1))

    dt_ctrl = 0.025
    t_final = t_event_s + post_horizon_s
    n_ctrl = int(round(post_horizon_s / dt_ctrl))

    ctrl_log: list[tuple[float, float, float, float, float, float]] = [
        (0.0, 0.0, 0.0, 0.0, soc, terminal_p0),
        (t_event_s, 0.0, 0.0, 0.0, soc, terminal_p0),
    ]

    q0_hy = float(np.clip(hydro.q0_per_unit_pu, 0.20, 0.96))
    g_min_hy = min(0.58, q0_hy - 0.05)
    g_max_hy = 1.18
    hy_syn_uids = [ss.GENROU.idx2uid(s_idx) for s_idx in ss.HYGOV.syn.v]
    x_tr_vec = np.zeros(len(hy_syn_uids), dtype=float)

    pref_regcv1_base = ss.REGCV1.Pref.v.copy()
    gfm_weight_vec = np.ones(ss.REGCV1.n, dtype=float) / max(ss.REGCV1.n, 1)

    for step_i in range(1, n_ctrl + 1):
        w_coi = float(
            (np.dot(ss.GENROU.omega.v, m_genrou) + np.dot(1.0 + ss.REGCV1.dw.v, m_regcv1)) / m_sum
        )
        df_pu = w_coi - 1.0

        # Local-speed IEEE HYGOV gate servo + transient-droop dashpot (r_tr = 0.08, T_r = 4.5 s)
        w_hy_vec = ss.GENROU.omega.v[hy_syn_uids] - 1.0
        g_cur_vec = ss.HYGOV.gtpos.v
        dg_dev_vec = g_cur_vec - q0_hy
        x_tr_vec = x_tr_vec + dt_ctrl * ((dg_dev_vec - x_tr_vec) / 4.5)
        g_tgt_vec = np.clip(q0_hy - (w_hy_vec + 0.08 * (dg_dev_vec - x_tr_vec)) / params.r_gov, g_min_hy, g_max_hy)
        desired_pd_vec = (g_tgt_vec - g_cur_vec) / params.t_g_s
        natural_pd_vec = -w_hy_vec + params.r_gov * (q0_hy - ss.HYGOV.dg.v)
        ss.HYGOV.paux0.v[:] = desired_pd_vec - natural_pd_vec

        # 25-ms 2nd-order Heun update for three-dimension deloaded droop, washout fast impulse, and CC-CV BESS
        def _outer_rhs(st_tup: tuple[float, float, float, float, float, float]) -> tuple[float, float, float, float, float, float]:
            eu_s, sc_s, ps_s, pb_s, lp_s, pi_s = st_tup
            ps_cmd = (
                float(np.clip(-params.k_sust_up_pu * df_pu, 0.0, p_sust_cap))
                if df_pu <= 0.0
                else float(np.clip(-params.k_sust_down_pu * df_pu, -params.p_sust_down_cap_pu, 0.0))
            )
            tau_s = params.tau_sust_up_s if (ps_s >= -1e-4 and ps_cmd >= 0.0) else params.tau_pitch_down_s
            dps_d = (ps_cmd - ps_s) / tau_s

            dlp_d = (df_pu - lp_s) / params.tau_washout_s
            df_tr = df_pu - lp_s
            if not is_over and e_imp_init > 1e-6:
                rem_g = float(np.clip((e_imp_init - eu_s) / max(0.16 * e_imp_init, 0.008), 0.0, 1.0))
                pw = float(np.clip(-params.k_wash_up_pu * df_tr, 0.0, params.p_wash_cap_pu))
                pr = (1.0 - rem_g) * min(max(eu_s, 0.0) / 1.05, params.p_rec_draw_pu)
                dpi_d = (rem_g * pw - pr - pi_s) / 0.15
                deu_d = pi_s
            elif is_over and anticipatory_sink and e_imp_init > 1e-6:
                sink_target = anticipatory_sink_target(
                    df_tr, ps_s - ps_cmd, sc_s, eu_s, pi_s, e_imp_init,
                    bess_cap_pus, params.bess_soc_cv_cutoff, params.bess_p_charge_max_pu,
                    params.tau_pitch_down_s,
                )
                dpi_d = (sink_target - pi_s) / 0.10
                deu_d = max(-pi_s, 0.0)
            elif is_over and e_imp_init > 1e-6:
                rem_g = float(np.clip((e_imp_init - eu_s) / max(0.12 * e_imp_init, 0.006), 0.0, 1.0))
                b_sat = float(np.clip((sc_s - 0.9830) / 0.0005, 0.0, 1.0))
                gap_p = max(0.0, ps_s - ps_cmd) + max(0.0, 12.0 * df_tr)
                dpi_d = (-b_sat * min(gap_p, params.bess_p_charge_max_pu) * rem_g - pi_s) / 0.10
                deu_d = max(-pi_s, 0.0)
            else:
                dpi_d = -pi_s / 0.15
                deu_d = 0.0

            pb_raw = float(np.clip(-params.bess_k_droop_pu * df_pu,
                                   -params.bess_p_charge_max_pu + base_charge,
                                   params.bess_p_discharge_max_pu + base_charge))
            absolute_target = pb_raw - base_charge
            if absolute_target < 0.0:
                absolute_target *= float(np.clip((params.bess_soc_cv_cutoff - sc_s) / 0.0004, 0.0, 1.0))
            else:
                absolute_target *= float(np.clip((sc_s - params.bess_soc_min_cutoff) / 0.01, 0.0, 1.0))
            pb_tgt = absolute_target + base_charge
            dpb_d = (pb_tgt - pb_s) / params.bess_tau_s
            dsc_d = (base_charge - pb_s) / bess_cap_pus
            return (deu_d, dsc_d, dps_d, dpb_d, dlp_d, dpi_d)

        st0 = (e_used, soc, p_sust, p_bess, df_lp, p_imp)
        k1 = _outer_rhs(st0)
        k2 = _outer_rhs(tuple(st0[j] + dt_ctrl * k1[j] for j in range(6)))  # type: ignore[arg-type]
        e_used = st0[0] + 0.5 * dt_ctrl * (k1[0] + k2[0])
        soc = float(np.clip(st0[1] + 0.5 * dt_ctrl * (k1[1] + k2[1]), 0.0, 1.0))
        p_sust = st0[2] + 0.5 * dt_ctrl * (k1[2] + k2[2])
        p_bess = st0[3] + 0.5 * dt_ctrl * (k1[3] + k2[3])
        df_lp = st0[4] + 0.5 * dt_ctrl * (k1[4] + k2[4])
        p_imp = st0[5] + 0.5 * dt_ctrl * (k1[5] + k2[5])

        # Route per-100-MVA unit share directly through each 100-MVA REGCV1 (Pref) and 100-MVA ESD1 (Pext0) converter
        # (keeping every converter strictly within its 100-MVA current/voltage capability), and distribute the remaining
        # regional fleet ports across the 73-bus network buses so total system active-power injection equals s_eff * (...)
        kap_c = float(np.clip(gfm_share, 0.05, 0.90))
        per_gfm_unit = kap_c * (p_sust + p_imp)
        ss.REGCV1.Pref.v[:] = pref_regcv1_base + per_gfm_unit
        gfm_assigned_sys = per_gfm_unit * float(ss.REGCV1.n)

        esd_unit_inj = p_bess
        ss.ESD1.Pext0.v[:] = esd_unit_inj

        total_target_sys = (delta_p_dist_pu + p_sust + p_imp + p_bess) * s_eff
        rem_sys = total_target_sys - gfm_assigned_sys - esd_unit_inj
        ss.PQ.Ppf.v[:] = p_pq_base - rem_sys * p_pq_weights
        terminal_power = float(ss.PQ.Ppf.v[terminal_uid]) if terminal_uid is not None else 0.0

        t_next = min(t_final, round(t_event_s + step_i * dt_ctrl, 6))
        ss.TDS.config.tf = t_next
        reached_step = ss.TDS.run()
        if require_completion and not reached_step:
            raise AndesReplayIncomplete(f"DAE stopped at {float(ss.dae.t):.6f} s, target {t_next:.6f} s: {ss.TDS.err_msg}")
        ctrl_log.append((t_next, p_sust, p_imp, p_bess, soc, terminal_power))

    t_dae = np.asarray(ss.dae.ts.t, dtype=float)
    _, uniq_idx = np.unique(np.round(t_dae, 7), return_index=True)
    t_dae = t_dae[uniq_idx]

    angle_cols = list(ss.GENROU.delta.a)
    if ss.REGCV1.n > 0:
        angle_cols += list(ss.REGCV1.delta.a)
    if angle_cols:
        angle_mat_deg = np.rad2deg(
            np.unwrap(np.asarray(ss.dae.ts.x[uniq_idx][:, angle_cols], dtype=float), axis=0)
        )
        rotor_angle_spread_deg = np.ptp(angle_mat_deg, axis=1)
        max_rotor_angle_spread = float(np.max(rotor_angle_spread_deg))
    else:
        max_rotor_angle_spread = 0.0
    tds_busted = bool(getattr(ss.TDS, "busted", False))
    tds_error_msg = str(getattr(ss.TDS, "err_msg", ""))

    w_genrou_mat = np.asarray(ss.dae.ts.x[uniq_idx][:, ss.GENROU.omega.a], dtype=float)
    dw_regcv1_mat = np.asarray(ss.dae.ts.x[uniq_idx][:, ss.REGCV1.dw.a], dtype=float)
    w_coi_vec = (w_genrou_mat @ m_genrou + (1.0 + dw_regcv1_mat) @ m_regcv1) / m_sum
    df_coi_hz = (w_coi_vec - 1.0) * params.f0_hz

    bf_mat = np.asarray(ss.dae.ts.y[uniq_idx][:, ss.BusFreq.f.a], dtype=float)
    df_area1_hz = (bf_mat[:, 0] - 1.0) * params.f0_hz
    df_area2_hz = (bf_mat[:, 1] - 1.0) * params.f0_hz
    df_area3_hz = (bf_mat[:, 2] - 1.0) * params.f0_hz

    # Extract exact GFL PLL1 internal PI frequency estimate (PI_y * fn) relative to COI frequency
    pll_df_mat_hz = np.asarray(ss.dae.ts.y[uniq_idx][:, ss.PLL1.PI_y.a], dtype=float) * params.f0_hz
    pll_slip_hz = np.max(np.abs(pll_df_mat_hz - df_coi_hz[:, None]), axis=1)

    pout_hy = np.sum(np.asarray(ss.dae.ts.y[uniq_idx][:, ss.HYGOV.pout.a], dtype=float), axis=1)
    dp_hydro_pu = (pout_hy - pout_hy[0]) / s_eff

    v_mat = np.asarray(ss.dae.ts.y[uniq_idx][:, ss.Bus.v.a], dtype=float)
    v_min_trace = np.min(v_mat, axis=1)
    v_max_trace = np.max(v_mat, axis=1)

    ctrl_arr = np.asarray(ctrl_log, dtype=float)
    p_sust_tr = np.interp(t_dae, ctrl_arr[:, 0], ctrl_arr[:, 1])
    p_imp_tr = np.interp(t_dae, ctrl_arr[:, 0], ctrl_arr[:, 2])
    p_bess_tr = np.interp(t_dae, ctrl_arr[:, 0], ctrl_arr[:, 3])
    soc_tr = np.interp(t_dae, ctrl_arr[:, 0], ctrl_arr[:, 4])
    terminal_power_tr = np.interp(t_dae, ctrl_arr[:, 0], ctrl_arr[:, 5])

    post_mask = t_dae >= t_event_s
    t_rel = t_dae[post_mask] - t_event_s
    df_post = df_coi_hz[post_mask]
    pll_peak_hz = float(np.max(pll_slip_hz[post_mask]))
    rmse_hz = None
    if compare_reduced:
        red = simulate_bidirectional_contingency(
            hydro=hydro, ibr_budget=ibr_budget, bess_soc=bess_soc0,
            delta_p_dist_pu=delta_p_dist_pu, horizon_s=post_horizon_s,
            anticipatory_sink=anticipatory_sink,
            bess_base_net_charge_mw=bess_base_net_charge_mw,
        )
        df_red_interp = np.interp(t_rel, red.t_s, red.df_hz)
        rmse_hz = round(float(np.sqrt(np.mean((df_post - df_red_interp) ** 2))), 5)
    elapsed_wall = float(time.perf_counter() - t0_wall)

    destination = RESULTS_DIR if output_dir is None else output_dir
    destination.mkdir(parents=True, exist_ok=True)
    csv_path = destination / f"andes_rts73_{scenario_name}.csv"
    pd.DataFrame(
        {
            "t_s": np.round(t_dae, 5),
            "t_post_s": np.round(t_dae - t_event_s, 5),
            "df_coi_hz": df_coi_hz,
            "df_area1_bus122_hz": np.round(df_area1_hz, 6),
            "df_area2_bus215_hz": np.round(df_area2_hz, 6),
            "df_area3_bus316_hz": np.round(df_area3_hz, 6),
            "pll_slip_hz": np.round(pll_slip_hz, 6),
            "dp_hydro_pu": np.round(dp_hydro_pu, 6),
            "p_ibr_sust_pu": np.round(p_sust_tr, 6),
            "p_ibr_imp_pu": np.round(p_imp_tr, 6),
            "p_bess_pu": np.round(p_bess_tr, 6),
            "p_hvdc_terminal_pu": np.round(terminal_power_tr, 6),
            "soc": np.round(soc_tr, 6),
            "v_min_73bus_pu": np.round(v_min_trace, 5),
            "v_max_73bus_pu": np.round(v_max_trace, 5),
        }
    ).to_csv(csv_path, index=False)

    return AndesRTSTrace(
        scenario_name=scenario_name,
        v_min_73bus_pu=round(float(np.min(v_min_trace)), 4),
        v_max_73bus_pu=round(float(np.max(v_max_trace)), 4),
        pll_freq_dev_peak_hz=round(pll_peak_hz, 5),
        rmse_vs_reduced_hz=rmse_hz,
        elapsed_s=round(elapsed_wall, 3),
        csv_path=str(csv_path.name),
        tds_busted=tds_busted,
        max_rotor_angle_spread_deg=round(max_rotor_angle_spread, 3),
        tds_error_msg=tds_error_msg,
        disturbance_mapping=disturbance_mapping,
        hvdc_terminal_bus=int(hvdc_terminal_bus) if hvdc_terminal_bus is not None else None,
        hvdc_terminal_export_pu=float(hvdc_terminal_export_pu) if hvdc_terminal_bus is not None else 0.0,
        **_observed_event_fields(t_rel, df_post, is_over),
    )


def load_or_run_andes_verifications(force_rerun: bool = False) -> dict[str, dict]:
    """Load cached 73-bus ANDES DAE summary & CSVs, or execute all 6 bidirectional + Case 3 gSCR runs."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = RESULTS_DIR / "andes_rts73_summary.json"
    keys = (
        "uf_low_impulse",
        "uf_high_impulse",
        "of_high_soc",
        "of_mid_soc",
        "case3_low_gscr",
        "case3_gfm_stabilized",
    )
    if (
        not force_rerun
        and meta_path.exists()
        and all((RESULTS_DIR / f"andes_rts73_{k}.csv").exists() for k in keys)
    ):
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_mappings = {
            "uf_low_impulse": "global_pq",
            "uf_high_impulse": "global_pq",
            "of_high_soc": "hvdc_terminal",
            "of_mid_soc": "hvdc_terminal",
            "case3_low_gscr": "area3_localized",
            "case3_gfm_stabilized": "area3_localized",
        }
        if all(k in cached and "elapsed_s" in cached[k]
               and cached[k].get("disturbance_mapping") == expected_mappings[k] for k in keys):
            changed = False
            for k in keys:
                trace = pd.read_csv(RESULTS_DIR / cached[k]["csv_path"])
                post = trace[trace["t_post_s"] >= 0.0]
                fields = _observed_event_fields(
                    post["t_post_s"].to_numpy(), post["df_coi_hz"].to_numpy(), k.startswith("of_"),
                )
                changed |= any(name not in cached[k] or cached[k][name] != value for name, value in fields.items())
                cached[k].update(fields)
            if changed:
                meta_path.write_text(json.dumps(cached, indent=2, allow_nan=False), encoding="utf-8")
            return cached

    hydro_uf = HydroDispatchState(n_online=8, n_total=19, q0_per_unit_pu=0.85, tw_rated_s=2.0)
    hydro_of = HydroDispatchState(n_online=6, n_total=19, q0_per_unit_pu=0.88, tw_rated_s=2.0)
    hydro_c3 = HydroDispatchState(n_online=2, n_total=19, q0_per_unit_pu=0.86, tw_rated_s=2.0)

    specs = [
        ("uf_low_impulse", hydro_uf, ReserveBudget(19.5, 18.0, 50.0), 0.55, -0.142, 0.30, False, 25.0),
        ("uf_high_impulse", hydro_uf, ReserveBudget(19.5, 120.0, 50.0), 0.55, -0.142, 0.30, False, 25.0),
        ("of_high_soc", hydro_of, ReserveBudget(20.0, 60.0, 10.0), 0.980, +0.15, 0.30, False, 25.0),
        ("of_mid_soc", hydro_of, ReserveBudget(20.0, 60.0, 10.0), 0.720, +0.15, 0.30, False, 25.0),
        ("case3_low_gscr", hydro_c3, ReserveBudget(25.0, 110.0, 50.0), 0.55, -0.10, 0.10, True, 12.0),
        ("case3_gfm_stabilized", hydro_c3, ReserveBudget(25.0, 110.0, 50.0), 0.55, -0.10, 0.40, True, 12.0),
    ]
    out: dict[str, dict] = {}
    for name, hy, bud, soc0, dist_pu, gfm, a3_loc, hor_s in specs:
        mapping = "hvdc_terminal" if name.startswith("of_") else ("area3_localized" if a3_loc else "global_pq")
        tr = run_andes_rts_contingency(
            scenario_name=name,
            hydro=hy,
            ibr_budget=bud,
            bess_soc0=soc0,
            delta_p_dist_pu=dist_pu,
            gfm_share=gfm,
            post_horizon_s=hor_s,
            disturbance_mapping=mapping,
            hvdc_terminal_bus=HVDC_TERMINAL_BUS if mapping == "hvdc_terminal" else None,
        )
        out[name] = asdict(tr)

    meta_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
