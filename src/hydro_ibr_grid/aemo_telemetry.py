# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Public AEMO NEM asynchronous TAS1 (hydro-HVDC) and SA1 (high-IBR midday trough) telemetry interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

CAPSULE_DIR = Path(__file__).resolve().parents[2]
from src.hydro_ibr_grid._data_store import get_results_dir
RESULTS_DIR = get_results_dir()


@dataclass(frozen=True)
class AEMOTelemetrySummary:
    """Empirical summary of asynchronous TAS1 (hydro-HVDC) and SA1 (high-IBR midday trough) AEMO NEM records."""

    tas1_intervals: int
    sa1_intervals: int
    tas1_min_demand_mw: float
    tas1_max_demand_mw: float
    tas1_basslink_max_export_mw: float
    tas1_basslink_max_import_mw: float
    tas1_max_export_to_demand_ratio: float
    tas1_raise6s_median_mw: float
    tas1_lower6s_p95_mw: float
    sa1_min_demand_mw: float
    sa1_max_demand_mw: float
    sa1_trough_fraction_below_400mw: float
    fpp_tas1_rms_mhz: float
    fpp_mainland_rms_mhz: float


def load_bundled_aemo_4s_fpp_traces() -> pd.DataFrame:
    """Load the bundled public AEMO 4-second FPP frequency deviation traces (TAS1 and Mainland NEM)."""
    return pd.read_csv(RESULTS_DIR / "aemo_fpp_4s_traces.csv")


def load_bundled_aemo_5min_regimes() -> pd.DataFrame:
    """Load the bundled public AEMO 5-minute TAS1/SA1 operating regime table."""
    return pd.read_csv(RESULTS_DIR / "aemo_tas1_sa1_regimes.csv")
