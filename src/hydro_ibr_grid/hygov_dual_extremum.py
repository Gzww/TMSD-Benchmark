# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import find_peaks

from src.types import ReserveBudget
from src.hydro_ibr_grid.sink_control import anticipatory_sink_target


@dataclass(frozen=True)
class HydroDispatchState:
    """Operating point of synchronous hydropower fleet during peak shaving."""

    n_online: int
    n_total: int
    q0_per_unit_pu: float
    h0_pu: float = 1.0
    tw_rated_s: float = 1.8


@dataclass(frozen=True)
class DirectionalEvents:
    """Observed interior turning points, distinct from the finite-window safety maximum."""

    first_hz: float | None
    second_hz: float | None
    first_time_s: float | None
    second_time_s: float | None
    end_hz: float
    worst_abs_hz: float
    worst_time_s: float
    worst_kind: str
    n_turning_points: int

    @property
    def gap_hz(self) -> float | None:
        if self.first_hz is None or self.second_hz is None:
            return None
        return abs(self.first_hz) - abs(self.second_hz)


def extract_directional_events(t_s: np.ndarray, df_hz: np.ndarray, is_overfreq: bool) -> DirectionalEvents:
    """Find chronological same-direction peaks with two interior flanks on the sampled trace.

    Retain the benchmark's 0.20 s onset and 15 mHz excursion filter. A 0.1 mHz
    prominence rejects solver chatter. Neither filter applies to the safety maximum.
    Flat interior tops count once when bounded by a rise and a fall.
    """
    times = np.asarray(t_s, dtype=float)
    values = np.asarray(df_hz, dtype=float)
    if times.ndim != 1 or times.shape != values.shape or not len(times):
        raise ValueError("Expected nonempty, matching one-dimensional time and frequency arrays")
    if not (np.isfinite(times).all() and np.isfinite(values).all() and np.all(np.diff(times) > 0)):
        raise ValueError("Trace must be finite with strictly increasing sample times")
    signed = values if is_overfreq else -values
    peaks, _ = find_peaks(signed, height=0.015, prominence=0.0001)
    peaks = peaks[times[peaks] >= 0.20]
    first = int(peaks[0]) if len(peaks) else None
    second = int(peaks[1]) if len(peaks) > 1 else None
    worst_index = int(np.argmax(np.abs(values)))
    worst = abs(float(values[worst_index]))
    equal_peaks = np.flatnonzero(np.abs(signed[peaks] - worst) <= 1e-12)
    if len(equal_peaks):
        ordinal = int(equal_peaks[0])
        worst_index = int(peaks[ordinal])
        kind = ("first_extremum", "second_extremum")[ordinal] if ordinal < 2 else "later_extremum"
    elif worst_index == 0 or abs(values[-1]) == worst:
        if worst_index != 0:
            worst_index = len(values) - 1
        kind = "window_endpoint"
    else:
        kind = "other_excursion"
    return DirectionalEvents(
        float(values[first]) if first is not None else None,
        float(values[second]) if second is not None else None,
        float(times[first]) if first is not None else None,
        float(times[second]) if second is not None else None,
        float(values[-1]), worst, float(times[worst_index]), kind, len(peaks),
    )


def frequency_violation_regime(worst_kind: str) -> str:
    """Classify the actual full-window violation by its observed location."""
    return {
        "first_extremum": "Regime_I_FirstExtremum",
        "second_extremum": "Regime_II_SecondExtremum",
        "window_endpoint": "Regime_WindowEndpoint",
        "later_extremum": "Regime_LaterExtremum",
    }.get(worst_kind, "Regime_OtherExcursion")


@dataclass(frozen=True)
class DualExtremumResult:
    """Time-domain trajectory and separated 1st vs 2nd frequency extrema."""

    t_s: np.ndarray
    df_hz: np.ndarray
    first_extremum_hz: float
    second_extremum_hz: float
    dominant_event: str
    tw_eff_s: float
    t_ext1_s: float = 0.0
    t_ext2_s: float = 0.0
    dominance_gap_hz: float = 0.0
    p_hydro_pu: np.ndarray | None = None
    p_ibr_sust_pu: np.ndarray | None = None
    p_ibr_imp_pu: np.ndarray | None = None
    p_bess_pu: np.ndarray | None = None
    soc_trace: np.ndarray | None = None
    e_imp_used_mws: np.ndarray | None = None
    events: DirectionalEvents | None = None

    @property
    def worst_abs_hz(self) -> float:
        return float(np.max(np.abs(self.df_hz)))


def compute_effective_tw(state: HydroDispatchState) -> float:
    """Exact linearized penstock water starting time Tw_eff = (q0 / h0) * Tw0."""
    if state.h0_pu <= 0.0 or state.tw_rated_s <= 0.0:
        raise ValueError("h0_pu and tw_rated_s must be positive.")
    return float((max(state.q0_per_unit_pu, 0.05) / state.h0_pu) * state.tw_rated_s)


def _extract_two_extrema_with_times(
    t_s: np.ndarray, df_hz: np.ndarray, is_overfreq: bool
) -> tuple[float, float, float, float]:
    """Legacy numeric candidates. Use extract_directional_events for physical peak labels."""
    events = extract_directional_events(t_s, df_hz, is_overfreq)
    return _candidate_values(events, t_s, df_hz, is_overfreq)


def _candidate_values(
    events: DirectionalEvents, t_s: np.ndarray, df_hz: np.ndarray, is_overfreq: bool
) -> tuple[float, float, float, float]:
    i = int(np.argmax(df_hz if is_overfreq else -df_hz))
    first = events.first_hz if events.first_hz is not None else float(df_hz[i])
    first_t = events.first_time_s if events.first_time_s is not None else float(t_s[i])
    second = events.second_hz if events.second_hz is not None else events.end_hz
    second_t = events.second_time_s if events.second_time_s is not None else float(t_s[-1])
    return first, second, first_t, second_t


def simulate_bidirectional_contingency(
    hydro: HydroDispatchState,
    ibr_budget: ReserveBudget,
    bess_soc: float,
    delta_p_dist_pu: float,
    horizon_s: float = 25.0,
    s_base_mw: float = 300.0,
    dg_max_override: float | None = None,
    d_load_override: float | None = None,
    *,
    anticipatory_sink: bool = False,
    bess_base_net_charge_mw: float = 0.0,
    tau_washout_s: float = 3.0,
) -> DualExtremumResult:
    """Simulate nonlinear IEEE HYGOV penstock + zero-leakage washout fast-impulse + CC-CV BESS response."""
    if horizon_s <= 0.0:
        raise ValueError("horizon_s must be strictly positive.")
    base_charge_pu = bess_base_net_charge_mw / s_base_mw
    if not -0.050 <= base_charge_pu <= 0.13:
        raise ValueError("Scheduled net battery power exceeds its converter rating")
    f0_hz = 50.0
    online_frac = float(np.clip(hydro.n_online / max(hydro.n_total, 1), 0.05, 1.0))
    hydro_cap_pu = 0.55 * online_frac

    h_sys_s = 1.25 + 3.80 * online_frac
    d_load_pu = float(d_load_override) if d_load_override is not None else 1.35

    q0 = float(np.clip(hydro.q0_per_unit_pu, 0.15, 0.98))
    h0 = float(max(hydro.h0_pu, 0.5))
    g0 = q0 / np.sqrt(h0)
    g_min_tech = min(0.58, g0 - 0.05)
    g_max_tech = 1.18
    q_nl = 0.06
    a_t = 1.12
    pm0_unit = a_t * h0 * (q0 - q_nl)

    r_gov = 0.04
    t_g_s = 0.35
    dg_max = float(dg_max_override) if dg_max_override is not None else 0.16
    tw0 = float(max(hydro.tw_rated_s, 0.2))
    if not np.isfinite(tau_washout_s) or tau_washout_s <= 0:
        raise ValueError("Invalid washout time")

    p_sust_max_pu = max(0.0, ibr_budget.sustained_mw / s_base_mw)
    e_imp_init_pus = max(0.0, ibr_budget.fast_impulse_mws / s_base_mw)
    bess_cap_pus = max(1e-3, ibr_budget.energy_mwh * 3600.0 / s_base_mw)
    soc0 = float(np.clip(bess_soc, 0.02, 0.999))
    is_overfreq = delta_p_dist_pu >= 0.0

    def rhs(_t: float, x: np.ndarray) -> list[float]:
        # States: [df_pu, g_gate, q_water, e_used_pus, soc, p_sust, p_bess, df_washout_lp, p_imp_act, x_tr_dashpot]
        df_pu, g_gate, q_water, e_used, soc, p_sust, p_bess, df_lp, p_imp_act, x_tr = x

        # 1) Exact IEEE HYGOV nonlinear orifice head q = g * sqrt(h) => h = (q / g)^2 + transient droop dashpot (r_tr, T_r)
        g_eff = max(g_gate, 0.10)
        h_head = (q_water / g_eff) ** 2
        dq_dt = (h0 - h_head) / tw0
        pm_unit = a_t * h_head * (q_water - q_nl)
        dp_hydro_pu = hydro_cap_pu * (pm_unit - pm0_unit)

        dg_dev = g_gate - g0
        dx_tr_dt = (dg_dev - x_tr) / 4.5
        g_target = float(np.clip(g0 - (df_pu + 0.08 * (dg_dev - x_tr)) / r_gov, g_min_tech, g_max_tech))
        dg_dt = float(np.clip((g_target - g_gate) / t_g_s, -dg_max, dg_max))

        # 2) Deloaded sustained renewable droop: upward converter response 0.25s; mechanical blade pitch curtailment/un-pitching 8.5s
        p_sust_cmd = (
            float(np.clip(-15.0 * df_pu, 0.0, p_sust_max_pu))
            if df_pu <= 0.0
            else float(np.clip(-24.0 * df_pu, -0.12, 0.0))
        )
        tau_sust_eff = 0.25 if (p_sust >= -1e-4 and p_sust_cmd >= 0.0) else 8.5
        dp_sust_dt = (p_sust_cmd - p_sust) / tau_sust_eff

        # 3) Bidirectional finite fast impulse (smooth energy-proportional depletion & recharge; zero steady-state leakage)
        ddf_lp_dt = (df_pu - df_lp) / tau_washout_s
        df_transient = df_pu - df_lp
        if not is_overfreq and e_imp_init_pus > 1e-6:
            rem_gate = float(np.clip((e_imp_init_pus - e_used) / max(0.16 * e_imp_init_pus, 0.008), 0.0, 1.0))
            p_wash_req = float(np.clip(-20.0 * df_transient, 0.0, 0.090))
            p_rec_draw = (1.0 - rem_gate) * min(max(e_used, 0.0) / 1.05, 0.056)
            p_imp_target = rem_gate * p_wash_req - p_rec_draw
            dp_imp_dt = (p_imp_target - p_imp_act) / 0.15
            de_used_dt = p_imp_act
        elif is_overfreq and e_imp_init_pus > 1e-6:
            rem_sink_gate = float(np.clip((e_imp_init_pus - e_used) / max(0.12 * e_imp_init_pus, 0.006), 0.0, 1.0))
            bess_saturated = float(np.clip((soc - 0.9830) / 0.0005, 0.0, 1.0))
            pitch_lag_gap = max(0.0, p_sust - p_sust_cmd) + max(0.0, 12.0 * df_transient)
            p_imp_target = -bess_saturated * min(pitch_lag_gap, 0.13) * rem_sink_gate
            if anticipatory_sink:
                p_imp_target = anticipatory_sink_target(
                    df_transient, p_sust - p_sust_cmd, soc, e_used, p_imp_act,
                    e_imp_init_pus, bess_cap_pus, 0.9835, 0.13, 8.5,
                )
            dp_imp_dt = (p_imp_target - p_imp_act) / 0.10
            de_used_dt = max(-p_imp_act, 0.0)
        else:
            dp_imp_dt = -p_imp_act / 0.15
            de_used_dt = 0.0

        # 4) BESS SoC-bounded response (CC-CV charging cutoff above SoC = 0.9835)
        p_bess_raw = float(np.clip(-18.0 * df_pu, base_charge_pu - 0.13, base_charge_pu + 0.050))
        absolute_request = p_bess_raw - base_charge_pu
        if absolute_request < 0.0:
            charge_gate = float(np.clip((0.9835 - soc) / 0.0004, 0.0, 1.0))
            p_bess_target = base_charge_pu + absolute_request * charge_gate
        else:
            discharge_gate = float(np.clip((soc - 0.05) / 0.01, 0.0, 1.0))
            p_bess_target = base_charge_pu + absolute_request * discharge_gate

        dp_bess_dt = (p_bess_target - p_bess) / 0.12
        dsoc_dt = (base_charge_pu - p_bess) / bess_cap_pus

        p_elec_mismatch = delta_p_dist_pu + dp_hydro_pu + p_sust + p_imp_act + p_bess - d_load_pu * df_pu
        ddf_dt = p_elec_mismatch / (2.0 * h_sys_s)
        return [ddf_dt, dg_dt, dq_dt, de_used_dt, dsoc_dt, dp_sust_dt, dp_bess_dt, ddf_lp_dt, dp_imp_dt, dx_tr_dt]

    x0 = np.array([0.0, g0, q0, 0.0, soc0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    n_pts = max(2, int(round(horizon_s / 0.02)) + 1)
    t_eval = np.linspace(0.0, horizon_s, n_pts)
    sol = solve_ivp(
        rhs, (0.0, horizon_s), x0, t_eval=t_eval, method="RK45", max_step=min(0.05, horizon_s), rtol=1e-6, atol=1e-8
    )

    if not sol.success or len(sol.t) != len(t_eval):
        raise RuntimeError(f"Incomplete nonlinear frequency trajectory: {sol.message}")
    df_hz = sol.y[0] * f0_hz
    g_arr = np.maximum(sol.y[1], 0.10)
    q_arr = sol.y[2]
    h_arr = (q_arr / g_arr) ** 2
    p_hydro_arr = hydro_cap_pu * (a_t * h_arr * (q_arr - q_nl) - pm0_unit)
    e_used_mws_arr = np.maximum(sol.y[3], 0.0) * s_base_mw

    events = extract_directional_events(sol.t, df_hz, is_overfreq)
    ext1_hz, ext2_hz, t1_s, t2_s = _candidate_values(events, sol.t, df_hz, is_overfreq)

    return DualExtremumResult(
        t_s=sol.t,
        df_hz=df_hz,
        first_extremum_hz=ext1_hz,
        second_extremum_hz=ext2_hz,
        dominant_event=events.worst_kind,
        events=events,
        tw_eff_s=compute_effective_tw(hydro),
        t_ext1_s=t1_s,
        t_ext2_s=t2_s,
        dominance_gap_hz=events.gap_hz if events.gap_hz is not None else np.nan,
        p_hydro_pu=p_hydro_arr,
        p_ibr_sust_pu=sol.y[5].copy(),
        p_ibr_imp_pu=sol.y[8].copy(),
        p_bess_pu=sol.y[6].copy(),
        soc_trace=sol.y[4].copy(),
        e_imp_used_mws=e_used_mws_arr,
    )


def locate_constraint_swap_gap(
    hydro: HydroDispatchState,
    ibr_impulse_mws_grid: np.ndarray,
    bess_soc: float,
    direction: str = "underfreq",
) -> np.ndarray:
    """Compute directional dominance gap G_f = |ext_1| - |ext_2| across fast-impulse reserve grid."""
    if direction not in ("underfreq", "overfreq"):
        raise ValueError(f"direction must be 'underfreq' or 'overfreq', got {direction!r}")
    dist_pu = -0.12 if direction == "underfreq" else +0.15
    energy_mwh = 50.0 if direction == "underfreq" else 10.0
    sustained_mw = 15.0 if direction == "underfreq" else 20.0
    gaps: list[float] = []
    for imp_mws in np.asarray(ibr_impulse_mws_grid, dtype=float):
        res = simulate_bidirectional_contingency(
            hydro=hydro,
            ibr_budget=ReserveBudget(
                sustained_mw=sustained_mw, fast_impulse_mws=float(imp_mws), energy_mwh=energy_mwh
            ),
            bess_soc=bess_soc,
            delta_p_dist_pu=dist_pu,
        )
        gaps.append(res.dominance_gap_hz)
    return np.asarray(gaps, dtype=float)
