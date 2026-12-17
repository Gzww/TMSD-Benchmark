# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Core TMSD hybrid GFL/GFM hydro-renewable frequency-manifold engine."""

from src.types import ReserveBudget
from src.hydro_ibr_grid.copyright_lock import (
    CopyrightLockError,
    canonical_authorship_digest,
    format_provenance_banner,
    pdf_copyright_metadata,
    verify_copyright_lock,
)

# Enforce SHA-256 Real-Name Copyright & Provenance Lock automatically on import
verify_copyright_lock(quiet=True)

from src.hydro_ibr_grid.hygov_dual_extremum import (  # noqa: E402
    HydroDispatchState,
    DualExtremumResult,
    compute_effective_tw,
    simulate_bidirectional_contingency,
    locate_constraint_swap_gap,
)
from src.hydro_ibr_grid.analytical_bounds import (  # noqa: E402
    GridParams,
    AnalyticalExtremumPrediction,
    BaselinePrediction,
    load_grid_params,
    lookup_station_reserve_budget,
    evaluate_analytical_extrema,
    evaluate_sfr_baselines,
    solve_critical_disturbance_margin,
)
from src.hydro_ibr_grid.network_gscr import (  # noqa: E402
    RTSGSCRReport,
    build_rts_gmlc_admittance,
    compute_multi_infeed_gscr,
)
from src.hydro_ibr_grid.aemo_telemetry import (  # noqa: E402
    AEMOTelemetrySummary,
    load_bundled_aemo_4s_fpp_traces,
    load_bundled_aemo_5min_regimes,
)
from src.hydro_ibr_grid.andes_rts_runner import (  # noqa: E402
    AndesRTSTrace,
    build_rts73_andes_system,
    run_andes_rts_contingency,
    load_or_run_andes_verifications,
)

__all__ = [
    "ReserveBudget",
    "CopyrightLockError",
    "canonical_authorship_digest",
    "format_provenance_banner",
    "pdf_copyright_metadata",
    "verify_copyright_lock",
    "HydroDispatchState",
    "DualExtremumResult",
    "compute_effective_tw",
    "simulate_bidirectional_contingency",
    "locate_constraint_swap_gap",
    "GridParams",
    "AnalyticalExtremumPrediction",
    "BaselinePrediction",
    "load_grid_params",
    "lookup_station_reserve_budget",
    "evaluate_analytical_extrema",
    "evaluate_sfr_baselines",
    "solve_critical_disturbance_margin",
    "RTSGSCRReport",
    "build_rts_gmlc_admittance",
    "compute_multi_infeed_gscr",
    "AEMOTelemetrySummary",
    "load_bundled_aemo_4s_fpp_traces",
    "load_bundled_aemo_5min_regimes",
    "AndesRTSTrace",
    "build_rts73_andes_system",
    "run_andes_rts_contingency",
    "load_or_run_andes_verifications",
]
