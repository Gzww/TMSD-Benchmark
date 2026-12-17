# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Core physics, three-dimension reserve separation, and 73-bus network tests for TMSD."""

from __future__ import annotations

import numpy as np

from src.types import ReserveBudget
from src.hydro_ibr_grid.analytical_bounds import lookup_station_reserve_budget
from src.hydro_ibr_grid.hygov_dual_extremum import (
    HydroDispatchState,
    compute_effective_tw,
    simulate_bidirectional_contingency,
)
from src.hydro_ibr_grid.network_gscr import build_rts_gmlc_admittance, compute_multi_infeed_gscr
from src.hydro_ibr_grid.network_scuc import build_dc_network, build_generator_groups, build_hourly_inputs


def test_water_hammer_operating_point_sign_law() -> None:
    """IEEE HYGOV effective water starting time T_{w,eff} = (q_0 / h_0) * T_{w0}."""
    s_low_q = HydroDispatchState(n_online=19, n_total=19, q0_per_unit_pu=0.40, h0_pu=1.00, tw_rated_s=2.0)
    s_high_q = HydroDispatchState(n_online=8, n_total=19, q0_per_unit_pu=0.80, h0_pu=1.00, tw_rated_s=2.0)
    tw_low_q = compute_effective_tw(s_low_q)
    tw_high_q = compute_effective_tw(s_high_q)
    assert np.isclose(tw_low_q, 0.80)
    assert np.isclose(tw_high_q, 1.60)
    assert tw_low_q < tw_high_q


def test_three_dimension_reserve_separation_and_washout_zero_leakage() -> None:
    budget = lookup_station_reserve_budget(
        deload_ratio=0.10, pmsg_share=0.50, fleet_capacity_mw=300.0, bess_energy_mwh=100.0
    )
    assert budget.sustained_mw > 0.0
    assert budget.fast_impulse_mws > 0.0
    assert budget.energy_mwh == 100.0

    state = HydroDispatchState(n_online=8, n_total=19, q0_per_unit_pu=0.80, h0_pu=1.0, tw_rated_s=2.0)
    sim = simulate_bidirectional_contingency(
        hydro=state,
        ibr_budget=ReserveBudget(sustained_mw=40.0, fast_impulse_mws=55.0, energy_mwh=100.0),
        bess_soc=0.60,
        delta_p_dist_pu=-0.09,
        horizon_s=25.0,
    )
    assert sim.p_ibr_imp_pu is not None
    assert abs(float(sim.p_ibr_imp_pu[-1])) < 5e-3


def test_bidirectional_dual_extremum_dominance_swapping() -> None:
    state = HydroDispatchState(n_online=8, n_total=19, q0_per_unit_pu=0.80, h0_pu=1.0, tw_rated_s=2.0)
    uf_rich = simulate_bidirectional_contingency(
        hydro=state,
        ibr_budget=ReserveBudget(sustained_mw=42.0, fast_impulse_mws=65.0, energy_mwh=100.0),
        bess_soc=0.70,
        delta_p_dist_pu=-0.095,
    )
    uf_depleted = simulate_bidirectional_contingency(
        hydro=state,
        ibr_budget=ReserveBudget(sustained_mw=42.0, fast_impulse_mws=8.0, energy_mwh=100.0),
        bess_soc=0.70,
        delta_p_dist_pu=-0.095,
    )
    assert uf_depleted.worst_abs_hz > uf_rich.worst_abs_hz

    budget_of = ReserveBudget(sustained_mw=36.0, fast_impulse_mws=35.0, energy_mwh=100.0)
    of_mid = simulate_bidirectional_contingency(
        hydro=state, ibr_budget=budget_of, bess_soc=0.55, delta_p_dist_pu=+0.135
    )
    of_sat = simulate_bidirectional_contingency(
        hydro=state, ibr_budget=budget_of, bess_soc=0.985, delta_p_dist_pu=+0.135
    )
    assert of_sat.worst_abs_hz > of_mid.worst_abs_hz


def test_self_contained_rts73_gscr_and_study_windows() -> None:
    y_bus, bus_ids, gen_df = build_rts_gmlc_admittance()
    assert y_bus.shape == (73, 73)
    assert len(bus_ids) == 73
    assert int((gen_df["Unit Type"] == "HYDRO").sum()) == 19

    r_weak = compute_multi_infeed_gscr(n_hydro_online=4, gfm_share=0.05)
    r_strong = compute_multi_infeed_gscr(n_hydro_online=12, gfm_share=0.40)
    assert r_strong.gscr > r_weak.gscr

    net = build_dc_network()
    groups = build_generator_groups()
    jul13 = build_hourly_inputs(net, groups, n_hours=24, start_hour=4, month=7, day=13)
    jan01 = build_hourly_inputs(net, groups, n_hours=24, start_hour=0, month=1, day=1)
    assert jul13["load_mw"].shape == (24, 73)
    assert jan01["load_mw"].shape == (24, 73)
