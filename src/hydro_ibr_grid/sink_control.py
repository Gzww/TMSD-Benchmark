# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Activation of the existing renewable-converter sink (power in p.u., energy in p.u. s)."""

SINK_ACTUATOR_S = 0.10
SINK_MAX_PU = 0.13


def anticipatory_sink_target(
    df_transient: float,
    pitch_gap: float,
    soc: float,
    used_pus: float,
    p_imp_pu: float,
    budget_pus: float,
    bess_capacity_pus: float,
    soc_cv: float,
    charge_cap_pu: float,
    tau_pitch_s: float,
) -> float:
    """Signed sink command. Both requests draw on one finite impulse reservoir.

    With absorption a = -p_imp and tau * da/dt = request - a, energy
    already committed to the actuator tail is tau*a. Its sum with the
    delivered impulse has derivative request even as the command is released.
    """
    if budget_pus <= 0:
        return 0.0
    committed = max(0.0, used_pus) + SINK_ACTUATOR_S * max(0.0, -p_imp_pu)
    taper = max(0.12 * budget_pus, 0.006)
    remaining = max(0.0, budget_pus - committed)
    washout = max(0.0, 12.0 * df_transient)

    early = 0.0
    if (soc_cv - soc) * bess_capacity_pus >= charge_cap_pu * tau_pitch_s:
        early_remaining = max(0.0, 0.5 * budget_pus - committed)
        early = min(washout, SINK_MAX_PU) * min(1.0, early_remaining / taper)

    cv_weight = min(1.0, max(0.0, (soc - (soc_cv - 0.0005)) / 0.0005))
    bridge = min(SINK_MAX_PU, max(0.0, pitch_gap) + washout)
    bridge *= cv_weight * min(1.0, max(0.0, budget_pus - used_pus) / taper)
    return -min(max(early, bridge), remaining / SINK_ACTUATOR_S)
