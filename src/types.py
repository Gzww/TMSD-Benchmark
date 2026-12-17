# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ReserveBudget:
    """Strictly separated physical dimensions across control and dispatch."""

    sustained_mw: float
    fast_impulse_mws: float
    energy_mwh: float


@dataclass(frozen=True)
class PulseWaveform:
    """Sub-second/second-scale AI cluster pulsed active power trajectory."""

    t_s: np.ndarray
    p_aidc_pu: np.ndarray
    sync_ratio: float
    dominant_freq_hz: float


@dataclass(frozen=True)
class ClusterQueueProfile:
    """5-minute macro workload arrival and flexibility bounds from cluster logs."""

    t_5min_idx: np.ndarray
    job_arrival_mw: np.ndarray
    interactive_floor_mw: np.ndarray
    deferrable_cap_mw: np.ndarray
