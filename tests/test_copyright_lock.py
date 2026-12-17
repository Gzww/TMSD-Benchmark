# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Verification and anti-tamper tests for the SHA-256 Benchmark Integrity Lock."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
import pytest

from src.hydro_ibr_grid.copyright_lock import (
    CAPSULE_ROOT,
    EXPECTED_CAPSULE_SHA256,
    CopyrightLockError,
    canonical_authorship_digest,
    pdf_copyright_metadata,
    verify_copyright_lock,
)


@contextmanager
def _staged_capsule_lock():
    scratch_base = CAPSULE_ROOT / "output" / "_tamper_test_scratch"
    scratch_base.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=scratch_base))
    try:
        (tmp_dir / "config").mkdir(parents=True, exist_ok=True)
        (tmp_dir / "data").mkdir(parents=True, exist_ok=True)
        for fname in ("LICENSE", "NOTICE", "CAPSULE_LOCK.json"):
            shutil.copy2(CAPSULE_ROOT / fname, tmp_dir / fname)
        for cfg in ("grid_params.json", "station_capability_link.json"):
            shutil.copy2(CAPSULE_ROOT / "config" / cfg, tmp_dir / "config" / cfg)
        shutil.copy2(
            CAPSULE_ROOT / "data" / "tmsd_benchmark_data.tar.gz",
            tmp_dir / "data" / "tmsd_benchmark_data.tar.gz",
        )
        yield tmp_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_authentic_benchmark_lock_passes() -> None:
    manifest = verify_copyright_lock(CAPSULE_ROOT, quiet=True)
    assert canonical_authorship_digest(CAPSULE_ROOT) == EXPECTED_CAPSULE_SHA256
    assert manifest["capsule_sha256"] == EXPECTED_CAPSULE_SHA256
    assert manifest["framework_acronym"] == "TMSD"


def test_tampering_license_or_config_triggers_lock_error() -> None:
    with _staged_capsule_lock() as staged:
        lic = (staged / "LICENSE").read_text(encoding="utf-8") + "\n# unauthorized edit\n"
        (staged / "LICENSE").write_text(lic, encoding="utf-8")
        with pytest.raises(CopyrightLockError, match="SHA-256 digest mismatch"):
            verify_copyright_lock(staged, quiet=True)

    with _staged_capsule_lock() as staged2:
        cfg_p = staged2 / "config" / "grid_params.json"
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        cfg["df_max_hz"] = 0.95
        cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(CopyrightLockError, match="SHA-256 digest mismatch"):
            verify_copyright_lock(staged2, quiet=True)


def test_deleting_protected_file_triggers_lock_error() -> None:
    with _staged_capsule_lock() as staged:
        (staged / "NOTICE").unlink()
        with pytest.raises(CopyrightLockError, match="missing"):
            verify_copyright_lock(staged, quiet=True)


def test_pdf_metadata_is_neutral() -> None:
    meta = pdf_copyright_metadata()
    assert meta["Title"] == "TMSD Benchmark Figure"
    assert meta["Author"] == "TMSD Contributors"
