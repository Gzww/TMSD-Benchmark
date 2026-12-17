# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Transparent stdlib unpacker and path resolver for bundled TMSD benchmark data."""

from __future__ import annotations

from pathlib import Path
import sys
import tarfile
import pandas as pd

CAPSULE_DIR = Path(__file__).resolve().parents[2]
ARCHIVE_PATH = CAPSULE_DIR / "data" / "tmsd_benchmark_data.tar.gz"
RUNTIME_DATA_DIR = CAPSULE_DIR / ".runtime_data"


def ensure_runtime_data() -> Path:
    """Materialize bundled benchmark tables on first access using Python stdlib tarfile."""
    marker = RUNTIME_DATA_DIR / ".ready_v1"
    if marker.is_file():
        return RUNTIME_DATA_DIR
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Missing benchmark bundle: {ARCHIVE_PATH}")
    RUNTIME_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tf:
        if sys.version_info >= (3, 12):
            tf.extractall(RUNTIME_DATA_DIR, filter="data")
        else:
            tf.extractall(RUNTIME_DATA_DIR)
    marker.write_text("ok\n", encoding="utf-8")
    return RUNTIME_DATA_DIR


def get_results_dir() -> Path:
    return ensure_runtime_data() / "results"


def get_datasets_dir() -> Path:
    return ensure_runtime_data() / "datasets"


def load_rts_gmlc(datasets_root: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load the bundled 73-bus GridMod/RTS-GMLC topology tables and study-window profiles."""
    root = (Path(datasets_root) if datasets_root is not None else get_datasets_dir()) / "raw" / "RTS-GMLC" / "RTS_Data"
    src = root / "SourceData"
    ts = root / "timeseries_data_files"
    return {
        "bus": pd.read_csv(src / "bus.csv"),
        "branch": pd.read_csv(src / "branch.csv"),
        "dc_branch": pd.read_csv(src / "dc_branch.csv"),
        "gen": pd.read_csv(src / "gen.csv"),
        "storage": pd.read_csv(src / "storage.csv"),
        "reserves": pd.read_csv(src / "reserves.csv"),
        "hydro_rt_5min": pd.read_csv(ts / "Hydro" / "REAL_TIME_hydro.csv"),
        "wind_rt_5min": pd.read_csv(ts / "WIND" / "REAL_TIME_wind.csv"),
        "pv_rt_5min": pd.read_csv(ts / "PV" / "REAL_TIME_pv.csv"),
        "rtpv_rt_5min": pd.read_csv(ts / "RTPV" / "REAL_TIME_rtpv.csv"),
        "load_rt_5min": pd.read_csv(ts / "Load" / "REAL_TIME_regional_Load.csv"),
    }
