# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

from src.types import ReserveBudget
from src.hydro_ibr_grid.sink_control import anticipatory_sink_target
from src.hydro_ibr_grid.hygov_dual_extremum import (
    HydroDispatchState,
    DirectionalEvents,
    _candidate_values,
    extract_directional_events,
    frequency_violation_regime,
    compute_effective_tw,
)

CAPSULE_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = CAPSULE_DIR / "config"
_UF_WASHOUT = ContextVar("uf_washout_s", default=None)


@contextmanager
def washout_trial(seconds: float):
    """Scope the common controller setting to one experiment without editing the benchmark."""
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("Washout time must be finite and positive")
    token = _UF_WASHOUT.set(float(seconds))
    try:
        yield
    finally:
        _UF_WASHOUT.reset(token)


@dataclass(frozen=True)
class GridParams:
    """Canonical hybrid GFL/GFM hydro-renewable regional grid benchmark parameters."""

    f0_hz: float
    s_base_mw: float
    rts_total_base_mw: float
    df_max_hz: float
    rocof_max_hz_s: float
    gscr_crit: float
    gfm_default_share: float
    n_total_fleet: int
    rts_n_hydro_units: int
    cap_max_pu: float
    h_base_ibr_s: float
    h_hydro_full_s: float
    d_load_pu: float
    r_gov: float
    t_g_s: float
    dg_max_pu_s: float
    tw_rated_default_s: float
    a_t: float
    q_nl_pu: float
    xd_prime_pu: float
    tau_sust_up_s: float
    tau_pitch_down_s: float
    tau_washout_s: float
    k_sust_up_pu: float
    k_sust_down_pu: float
    p_sust_down_cap_pu: float
    k_wash_up_pu: float
    p_wash_cap_pu: float
    p_rec_draw_pu: float
    x_gfm_vsg_pu: float
    bess_k_droop_pu: float
    bess_p_charge_max_pu: float
    bess_p_discharge_max_pu: float
    bess_soc_cv_cutoff: float
    bess_soc_min_cutoff: float
    bess_tau_s: float


@dataclass(frozen=True)
class AnalyticalExtremumPrediction:
    """Operating-point linearized water-hammer & piecewise impulse-conservation extremum prediction."""

    ext1_hz: float
    ext2_hz: float
    t_ext1_s: float
    t_ext2_s: float
    worst_abs_hz: float
    dominance_gap_hz: float
    dominant_event: str
    tw_eff_s: float
    h_sys_s: float
    events: DirectionalEvents


@dataclass(frozen=True)
class BaselinePrediction:
    """Safety verdict and predicted excursion under a candidate frequency/stability model."""

    method: str
    ext1_hz: float
    ext2_hz: float
    worst_abs_hz: float
    is_safe: bool
    binding_regime: str
    events: DirectionalEvents | None = None


def load_grid_params(path: Path | None = None) -> GridParams:
    cfg_path = path or (CONFIG_DIR / "grid_params.json")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    hy = raw["hydro"]
    ib = raw["ibr"]
    bs = raw["bess"]
    return GridParams(
        f0_hz=float(raw["f0_hz"]),
        s_base_mw=float(raw["s_base_mw"]),
        rts_total_base_mw=float(raw["rts_total_base_mw"]),
        df_max_hz=float(raw["df_max_hz"]),
        rocof_max_hz_s=float(raw["rocof_max_hz_s"]),
        gscr_crit=float(raw["gscr_crit"]),
        gfm_default_share=float(raw["gfm_default_share"]),
        n_total_fleet=int(hy["n_total_fleet"]),
        rts_n_hydro_units=int(hy["rts_n_hydro_units"]),
        cap_max_pu=float(hy["cap_max_pu"]),
        h_base_ibr_s=float(hy["h_base_ibr_s"]),
        h_hydro_full_s=float(hy["h_hydro_full_s"]),
        d_load_pu=float(hy["d_load_pu"]),
        r_gov=float(hy["r_gov"]),
        t_g_s=float(hy["t_g_s"]),
        dg_max_pu_s=float(hy["dg_max_pu_s"]),
        tw_rated_default_s=float(hy["tw_rated_default_s"]),
        a_t=float(hy["a_t"]),
        q_nl_pu=float(hy["q_nl_pu"]),
        xd_prime_pu=float(hy["xd_prime_pu"]),
        tau_sust_up_s=float(ib["tau_sust_up_s"]),
        tau_pitch_down_s=float(ib["tau_pitch_down_s"]),
        tau_washout_s=_UF_WASHOUT.get() or float(ib["tau_washout_s"]),
        k_sust_up_pu=float(ib["k_sust_up_pu"]),
        k_sust_down_pu=float(ib["k_sust_down_pu"]),
        p_sust_down_cap_pu=float(ib["p_sust_down_cap_pu"]),
        k_wash_up_pu=float(ib["k_wash_up_pu"]),
        p_wash_cap_pu=float(ib["p_wash_cap_pu"]),
        p_rec_draw_pu=float(ib["p_rec_draw_pu"]),
        x_gfm_vsg_pu=float(ib["x_gfm_vsg_pu"]),
        bess_k_droop_pu=float(bs["k_droop_pu"]),
        bess_p_charge_max_pu=float(bs["p_charge_max_pu"]),
        bess_p_discharge_max_pu=float(bs["p_discharge_max_pu"]),
        bess_soc_cv_cutoff=float(bs["soc_cv_cutoff"]),
        bess_soc_min_cutoff=float(bs["soc_min_cutoff"]),
        bess_tau_s=float(bs["tau_bess_s"]),
    )


def finite_time_water_hammer_coefficient(alpha_q: float, normalized_time: float) -> float:
    """Analytical reverse-impulse coefficient for a finite normalized horizon."""
    if not 0.0 < alpha_q < 1.0:
        raise ValueError("alpha_q must lie in (0, 1)")
    if normalized_time < 0.0:
        raise ValueError("normalized_time must be non-negative")
    c = 0.5 * (1.0 + 2.0 * alpha_q)
    x_rev = brentq(lambda x: x - c * (1.0 - np.exp(-2.0 * x)), 1e-12, 2.0 * alpha_q)
    x = min(float(normalized_time), x_rev)
    value = (c * x - 0.5 * x * x - 0.5 * c * (1.0 - np.exp(-2.0 * x))) / alpha_q
    return float(value)


def lookup_station_reserve_budget(
    deload_ratio: float,
    pmsg_share: float = 0.5,
    fleet_capacity_mw: float = 300.0,
    bess_energy_mwh: float = 40.0,
) -> ReserveBudget:
    """Interpolate station-level decoupled (sustained_mw, fast_impulse_mws) curves for a hybrid PV/PMSG fleet."""
    link = json.loads((CONFIG_DIR / "station_capability_link.json").read_text(encoding="utf-8"))
    knots = np.asarray(link["deload_ratio_knots"], dtype=float)
    sust_100 = np.asarray(link["sustained_mw_per_100mva"], dtype=float)
    pv_imp_100 = np.asarray(link["pv_fast_impulse_mws_per_100mva"], dtype=float)
    w_imp_100 = np.asarray(link["pmsg_fast_impulse_mws_per_100mva"], dtype=float)

    d_clamped = float(np.clip(deload_ratio, float(knots[0]), float(knots[-1])))
    w_share = float(np.clip(pmsg_share, 0.0, 1.0))
    scale = max(0.0, float(fleet_capacity_mw)) / float(link["provenance"]["station_rating_mva"])

    sust_val = float(np.interp(d_clamped, knots, sust_100)) * scale
    imp_pv = float(np.interp(d_clamped, knots, pv_imp_100))
    imp_w = float(np.interp(d_clamped, knots, w_imp_100))
    imp_val = (w_share * imp_w + (1.0 - w_share) * imp_pv) * scale

    return ReserveBudget(
        sustained_mw=sust_val,
        fast_impulse_mws=imp_val,
        energy_mwh=max(0.0, float(bess_energy_mwh)),
    )


def evaluate_analytical_extrema(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    delta_p_dist_pu: float,
    params: GridParams | None = None,
    horizon_s: float = 25.0,
    d_load_override: float | None = None,
    *,
    anticipatory_sink: bool = False,
    bess_base_net_charge_mw: float = 0.0,
) -> AnalyticalExtremumPrediction:
    """
    Evaluate Proposition 1's operating-point linearized non-minimum-phase HYGOV transfer function
        Delta P_m(s)/Delta g(s) = A_t h0^{3/2} (1 - alpha_q s Tw_eff) / (1 + 0.5 s Tw_eff)
    (with Tw_eff = (q0/h0) Tw0 and alpha_q = (q0 - q_nl)/q0) coupled with piecewise three-dimension
    impulse-conservation depletion and CC-CV BESS SoC cutoff via an allocation-free 2nd-order Heun recurrence.
    """
    p = params or load_grid_params()
    base_charge_pu = bess_base_net_charge_mw / p.s_base_mw
    if not -p.bess_p_discharge_max_pu <= base_charge_pu <= p.bess_p_charge_max_pu:
        raise ValueError("Scheduled net battery power exceeds its converter rating")
    d_load_pu = float(d_load_override) if d_load_override is not None else p.d_load_pu
    online_frac = float(np.clip(hydro.n_online / max(hydro.n_total, 1), 0.05, 1.0))
    hydro_cap = p.cap_max_pu * online_frac
    h_sys = p.h_base_ibr_s + p.h_hydro_full_s * online_frac

    q0 = float(np.clip(hydro.q0_per_unit_pu, 0.15, 0.98))
    h0 = float(max(hydro.h0_pu, 0.5))
    sqrt_h0 = float(np.sqrt(h0))
    g0 = q0 / sqrt_h0
    g_min = min(0.58, g0 - 0.05)
    g_max = 1.18
    tw_eff = compute_effective_tw(hydro)

    # Exact Proposition 1 state-space coefficients around (q0, h0, g0 = q0 / sqrt(h0)):
    # d(Delta q)/dt = -(2 / Tw_eff) * (Delta q - sqrt(h0) * Delta g)
    # Delta P_m,unit = A_t * h0 * ((3 - 2 q_nl / q0) * Delta q - 2 * (1 - q_nl / q0) * sqrt(h0) * Delta g)
    inv_tw_2 = 2.0 / max(tw_eff, 0.05)
    c_dq_pm = p.a_t * h0 * (3.0 - 2.0 * p.q_nl_pu / q0)
    c_dg_pm = 2.0 * p.a_t * h0 * (1.0 - p.q_nl_pu / q0) * sqrt_h0

    p_sust_cap = max(0.0, ibr_budget.sustained_mw / p.s_base_mw)
    e_imp_init = max(0.0, ibr_budget.fast_impulse_mws / p.s_base_mw)
    bess_cap_pus = max(1e-3, ibr_budget.energy_mwh * 3600.0 / p.s_base_mw)
    soc = float(np.clip(bess_soc, 0.02, 0.999))
    is_over = delta_p_dist_pu >= 0.0

    dt = 0.025
    n_steps = int(round(horizon_s / dt)) + 1
    t_arr = np.linspace(0.0, horizon_s, n_steps)
    df_arr = np.zeros(n_steps, dtype=float)

    def _clip(v: float, lo: float, hi: float) -> float:
        return lo if v < lo else (hi if v > hi else v)

    inv_2h = 1.0 / (2.0 * h_sys)
    e_rem_uf_den = max(0.16 * e_imp_init, 0.008)
    e_rem_of_den = max(0.12 * e_imp_init, 0.006)

    def _step_deriv(
        st: tuple[float, float, float, float, float, float, float, float, float, float]
    ) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        df_s, dg_s, dq_s, eu_s, sc_s, ps_s, pb_s, lp_s, pi_s, xt_s = st
        dq_d = -inv_tw_2 * (dq_s - sqrt_h0 * dg_s)
        dp_hy = hydro_cap * (c_dq_pm * dq_s - c_dg_pm * dg_s)

        dxt_d = (dg_s - xt_s) / 4.5
        g_tgt = _clip(g0 - (df_s + 0.08 * (dg_s - xt_s)) / p.r_gov, g_min, g_max) - g0
        dg_d = _clip((g_tgt - dg_s) / p.t_g_s, -p.dg_max_pu_s, p.dg_max_pu_s)

        ps_cmd = (
            _clip(-p.k_sust_up_pu * df_s, 0.0, p_sust_cap)
            if df_s <= 0.0
            else _clip(-p.k_sust_down_pu * df_s, -p.p_sust_down_cap_pu, 0.0)
        )
        tau_s = p.tau_sust_up_s if (ps_s >= -1e-4 and ps_cmd >= 0.0) else p.tau_pitch_down_s
        dps_d = (ps_cmd - ps_s) / tau_s

        dlp_d = (df_s - lp_s) / p.tau_washout_s
        df_tr = df_s - lp_s

        if not is_over and e_imp_init > 1e-6:
            rem_g = _clip((e_imp_init - eu_s) / e_rem_uf_den, 0.0, 1.0)
            pw = _clip(-p.k_wash_up_pu * df_tr, 0.0, p.p_wash_cap_pu)
            eu_pos = eu_s if eu_s > 0.0 else 0.0
            pr_raw = eu_pos / 1.05
            pr = (1.0 - rem_g) * (pr_raw if pr_raw < p.p_rec_draw_pu else p.p_rec_draw_pu)
            pi_tgt = rem_g * pw - pr
            dpi_d = (pi_tgt - pi_s) / 0.15
            deu_d = pi_s
        elif is_over and e_imp_init > 1e-6:
            rem_g = _clip((e_imp_init - eu_s) / e_rem_of_den, 0.0, 1.0)
            b_sat = _clip((sc_s - 0.9830) / 0.0005, 0.0, 1.0)
            gap1 = ps_s - ps_cmd
            gap2 = 12.0 * df_tr
            gap_p = (gap1 if gap1 > 0.0 else 0.0) + (gap2 if gap2 > 0.0 else 0.0)
            pi_tgt = -b_sat * (gap_p if gap_p < p.bess_p_charge_max_pu else p.bess_p_charge_max_pu) * rem_g
            if anticipatory_sink:
                pi_tgt = anticipatory_sink_target(
                    df_tr, gap1, sc_s, eu_s, pi_s, e_imp_init, bess_cap_pus,
                    p.bess_soc_cv_cutoff, p.bess_p_charge_max_pu, p.tau_pitch_down_s,
                )
            dpi_d = (pi_tgt - pi_s) / 0.10
            deu_d = -pi_s if -pi_s > 0.0 else 0.0
        else:
            dpi_d = -pi_s / 0.15
            deu_d = 0.0

        pb_raw = _clip(-p.bess_k_droop_pu * df_s, base_charge_pu - p.bess_p_charge_max_pu,
                       base_charge_pu + p.bess_p_discharge_max_pu)
        absolute_request = pb_raw - base_charge_pu
        if absolute_request < 0.0:
            cg = _clip((p.bess_soc_cv_cutoff - sc_s) / 0.0004, 0.0, 1.0)
            pb_tgt = base_charge_pu + absolute_request * cg
        else:
            dg_b = _clip((sc_s - p.bess_soc_min_cutoff) / 0.01, 0.0, 1.0)
            pb_tgt = base_charge_pu + absolute_request * dg_b
        dpb_d = (pb_tgt - pb_s) / p.bess_tau_s
        dsc_d = (base_charge_pu - pb_s) / bess_cap_pus

        p_mis = delta_p_dist_pu + dp_hy + ps_s + pi_s + pb_s - d_load_pu * df_s
        ddf_d = p_mis * inv_2h
        return (ddf_d, dg_d, dq_d, deu_d, dsc_d, dps_d, dpb_d, dlp_d, dpi_d, dxt_d)

    s0, s1, s2, s3, s4, s5, s6, s7, s8, s9 = 0.0, 0.0, 0.0, 0.0, soc, 0.0, 0.0, 0.0, 0.0, 0.0
    half_dt = 0.5 * dt
    for k in range(1, n_steps):
        k1 = _step_deriv((s0, s1, s2, s3, s4, s5, s6, s7, s8, s9))
        k2 = _step_deriv(
            (
                s0 + dt * k1[0],
                s1 + dt * k1[1],
                s2 + dt * k1[2],
                s3 + dt * k1[3],
                s4 + dt * k1[4],
                s5 + dt * k1[5],
                s6 + dt * k1[6],
                s7 + dt * k1[7],
                s8 + dt * k1[8],
                s9 + dt * k1[9],
            )
        )
        s0 += half_dt * (k1[0] + k2[0])
        s1 += half_dt * (k1[1] + k2[1])
        s2 += half_dt * (k1[2] + k2[2])
        s3 += half_dt * (k1[3] + k2[3])
        s4 += half_dt * (k1[4] + k2[4])
        s5 += half_dt * (k1[5] + k2[5])
        s6 += half_dt * (k1[6] + k2[6])
        s7 += half_dt * (k1[7] + k2[7])
        s8 += half_dt * (k1[8] + k2[8])
        s9 += half_dt * (k1[9] + k2[9])
        df_arr[k] = s0 * p.f0_hz

    events = extract_directional_events(t_arr, df_arr, is_over)
    ext1, ext2, t1, t2 = _candidate_values(events, t_arr, df_arr, is_over)
    return AnalyticalExtremumPrediction(
        ext1_hz=ext1,
        ext2_hz=ext2,
        t_ext1_s=t1,
        t_ext2_s=t2,
        worst_abs_hz=events.worst_abs_hz,
        events=events,
        dominance_gap_hz=events.gap_hz if events.gap_hz is not None else np.nan,
        dominant_event=events.worst_kind,
        tw_eff_s=tw_eff,
        h_sys_s=h_sys,
    )


def _simulate_sfr_baseline(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    delta_p_dist_pu: float,
    params: GridParams,
    include_rated_water_hammer: bool,
    horizon_s: float = 25.0,
) -> tuple[float, float, DirectionalEvents]:
    """
    Classical SFR baselines:
      - M1 (include_rated_water_hammer=False): Minimum-phase thermal SFR ignoring penstock reversal (Tw=0),
        pooling MW + (MW*s / 10s) + BESS as inexhaustible static droop.
      - M2 (include_rated_water_hammer=True): Standard transient-droop-stabilized linearized hydro SFR
        (Kundur r_t = 0.32, T_r = 5.0 s) using fleet-averaged Tw_avg = eta_h * q0 * Tw0
        (confusing unit decommitment with uniform part-loading) and inexhaustible pooled static droop.
    """
    p = params
    online_frac = float(np.clip(hydro.n_online / max(hydro.n_total, 1), 0.05, 1.0))
    hydro_cap = p.cap_max_pu * online_frac
    h_sys = p.h_base_ibr_s + p.h_hydro_full_s * online_frac
    is_over = delta_p_dist_pu >= 0.0

    p_sust_cap = max(0.0, ibr_budget.sustained_mw / p.s_base_mw)
    p_pooled_imp = max(0.0, ibr_budget.fast_impulse_mws / (10.0 * p.s_base_mw))
    p_bess_cap = p.bess_p_charge_max_pu if is_over else p.bess_p_discharge_max_pu

    dt = 0.025
    n_steps = int(round(horizon_s / dt)) + 1
    t_arr = np.linspace(0.0, horizon_s, n_steps)
    df_arr = np.zeros(n_steps, dtype=float)

    df_pu = 0.0
    dg = 0.0
    dq = 0.0
    x_tr = 0.0
    p_ibr_static = 0.0
    r_trans = 0.32
    t_reset = 5.0
    # M2 assumes uniform fleet part-loading q_fleet = online_frac * q0 across all N units -> underestimates Tw_eff!
    tw_m2 = max(0.25, online_frac * hydro.q0_per_unit_pu * hydro.tw_rated_s)

    for k in range(1, n_steps):
        if include_rated_water_hammer:
            x_tr += dt * ((dg - x_tr) / t_reset)
            g_err = -df_pu - p.r_gov * dg - r_trans * (dg - x_tr)
            dg_rate = float(np.clip(g_err / (p.r_gov * p.t_g_s), -p.dg_max_pu_s, p.dg_max_pu_s))
            dg = float(np.clip(dg + dt * dg_rate, -0.35, 0.35))
            dq += dt * (-(2.0 / tw_m2) * (dq - dg))
            dp_hydro = hydro_cap * p.a_t * (3.0 * dq - 2.0 * dg)
        else:
            g_tgt = float(np.clip(-df_pu / p.r_gov, -0.35, 0.35))
            dg_rate = float(np.clip((g_tgt - dg) / p.t_g_s, -p.dg_max_pu_s, p.dg_max_pu_s))
            dg += dt * dg_rate
            dp_hydro = hydro_cap * p.a_t * dg

        if not is_over:
            p_fast_cmd = min(
                (p.k_sust_up_pu + p.k_wash_up_pu + p.bess_k_droop_pu) * max(-df_pu, 0.0),
                p_sust_cap + p_pooled_imp + p_bess_cap,
            )
        else:
            p_fast_cmd = -min(
                (p.k_sust_down_pu + p.bess_k_droop_pu) * max(df_pu, 0.0),
                p.p_sust_down_cap_pu + p_pooled_imp + p_bess_cap,
            )
        p_ibr_static += dt * (p_fast_cmd - p_ibr_static) / 0.20
        p_mis = delta_p_dist_pu + dp_hydro + p_ibr_static - p.d_load_pu * df_pu
        df_pu += dt * (p_mis / (2.0 * h_sys))
        df_arr[k] = df_pu * p.f0_hz

    events = extract_directional_events(t_arr, df_arr, is_over)
    ext1, ext2, _, _ = _candidate_values(events, t_arr, df_arr, is_over)
    return ext1, ext2, events


def evaluate_sfr_baselines(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    delta_p_dist_pu: float,
    gscr: float,
    params: GridParams | None = None,
) -> dict[str, BaselinePrediction]:
    """Compare M1 (Thermal SFR), M2 (Linear Hydro Static), M3 (Dual-Extremum no gSCR), and Proposed."""
    p = params or load_grid_params()

    e1_m1, e2_m1, events_m1 = _simulate_sfr_baseline(hydro, ibr_budget, delta_p_dist_pu, p, include_rated_water_hammer=False)
    w_m1 = events_m1.worst_abs_hz
    m1 = BaselinePrediction(
        method="M1_ThermalSFR",
        ext1_hz=e1_m1,
        ext2_hz=e2_m1,
        worst_abs_hz=w_m1,
        is_safe=bool(w_m1 <= p.df_max_hz),
        binding_regime="Safe" if w_m1 <= p.df_max_hz else frequency_violation_regime(events_m1.worst_kind),
        events=events_m1,
    )

    e1_m2, e2_m2, events_m2 = _simulate_sfr_baseline(hydro, ibr_budget, delta_p_dist_pu, p, include_rated_water_hammer=True)
    w_m2 = events_m2.worst_abs_hz
    m2 = BaselinePrediction(
        method="M2_LinearHydroStatic",
        ext1_hz=e1_m2,
        ext2_hz=e2_m2,
        worst_abs_hz=w_m2,
        is_safe=bool(w_m2 <= p.df_max_hz),
        binding_regime="Safe" if w_m2 <= p.df_max_hz else frequency_violation_regime(events_m2.worst_kind),
        events=events_m2,
    )

    ana = evaluate_analytical_extrema(hydro, ibr_budget, bess_soc, delta_p_dist_pu, params=p)
    freq_safe = ana.worst_abs_hz <= p.df_max_hz
    freq_regime = "Safe" if freq_safe else frequency_violation_regime(ana.events.worst_kind)
    m3 = BaselinePrediction(
        method="M3_DualExtNoGSCR",
        ext1_hz=ana.ext1_hz,
        ext2_hz=ana.ext2_hz,
        worst_abs_hz=ana.worst_abs_hz,
        is_safe=bool(freq_safe),
        binding_regime=freq_regime,
        events=ana.events,
    )

    if gscr < p.gscr_crit:
        prop_safe = False
        prop_regime = "Regime_III_LowGSCR"
    else:
        prop_safe = bool(freq_safe)
        prop_regime = freq_regime

    prop = BaselinePrediction(
        method="Proposed_ThreeRegime",
        ext1_hz=ana.ext1_hz,
        ext2_hz=ana.ext2_hz,
        worst_abs_hz=ana.worst_abs_hz,
        is_safe=prop_safe,
        binding_regime=prop_regime,
        events=ana.events,
    )
    return {
        "M1_ThermalSFR": m1,
        "M2_LinearHydroStatic": m2,
        "M3_DualExtNoGSCR": m3,
        "Proposed_ThreeRegime": prop,
    }


def solve_critical_disturbance_margin(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    direction: str = "underfreq",
    gscr: float = 2.0,
    params: GridParams | None = None,
) -> dict[str, float | str]:
    """Invert the full-window frequency limit on the benchmark disturbance range.

    The numeric per-event field is populated only for an observed binding event.
    A disappearing or inactive branch has no individually identified margin.
    """
    if direction not in ("underfreq", "overfreq"):
        raise ValueError(f"Invalid direction {direction!r}")
    p = params or load_grid_params()
    if gscr < p.gscr_crit:
        return {
            "p_crit_pu": 0.0,
            "p_crit_mw": 0.0,
            "p_crit_ext1_pu": np.nan,
            "p_crit_ext2_pu": np.nan,
            "p_crit_gap_pu": np.nan,
            "binding_regime": "Regime_III_LowGSCR",
        }

    sgn = -1.0 if direction == "underfreq" else 1.0

    lo, hi = 0.0, 0.35
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        outcome = evaluate_analytical_extrema(hydro, ibr_budget, bess_soc, sgn * mid, params=p)
        if outcome.worst_abs_hz <= p.df_max_hz:
            lo = mid
        else:
            hi = mid
    p_crit = hi
    critical = evaluate_analytical_extrema(hydro, ibr_budget, bess_soc, sgn * hi, params=p)
    regime = (frequency_violation_regime(critical.events.worst_kind)
              if critical.worst_abs_hz > p.df_max_hz else "SearchUpperBound")
    return {
        "p_crit_pu": round(p_crit, 5),
        "p_crit_mw": round(p_crit * p.s_base_mw, 2),
        "p_crit_ext1_pu": round(p_crit, 5) if regime == "Regime_I_FirstExtremum" else np.nan,
        "p_crit_ext2_pu": round(p_crit, 5) if regime == "Regime_II_SecondExtremum" else np.nan,
        "p_crit_gap_pu": np.nan,
        "binding_regime": regime,
    }
