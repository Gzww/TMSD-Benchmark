# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Cryptographic SHA-256 benchmark integrity lock for the TMSD reproducibility capsule."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

CAPSULE_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_ACRONYM = "TMSD"
EXPECTED_CAPSULE_SHA256 = '5c60abe1c8cfaed569a25491b1f984d93162e3e64b654a2388f15e67791e6c64'
PROTECTED_KEYS: tuple[str, ...] = (
    "LICENSE",
    "NOTICE",
    "config/grid_params.json",
    "config/station_capability_link.json",
    "data/tmsd_benchmark_data.tar.gz",
)


class CopyrightLockError(RuntimeError):
    """Raised when protected license, parameter, or benchmark archive files are altered."""


def _file_sha256(path: Path) -> str:
    raw = path.read_bytes()
    if path.suffix != ".gz":
        raw = raw.replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def canonical_authorship_digest(capsule_root: Path | None = None) -> str:
    root = Path(capsule_root).resolve() if capsule_root is not None else CAPSULE_ROOT
    parts = []
    for rel in sorted(PROTECTED_KEYS):
        p = root / rel
        if not p.is_file():
            raise CopyrightLockError(f"Benchmark Integrity Lock Violation: missing required file {rel}.")
        parts.append(f"{rel}:{_file_sha256(p)}")
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def verify_copyright_lock(capsule_root: Path | None = None, quiet: bool = False) -> dict:
    root = Path(capsule_root).resolve() if capsule_root is not None else CAPSULE_ROOT
    lock_path = root / "CAPSULE_LOCK.json"
    if not lock_path.is_file():
        raise CopyrightLockError(f"Benchmark Integrity Lock Violation: missing CAPSULE_LOCK.json at {lock_path}.")
    try:
        manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CopyrightLockError(f"Benchmark Integrity Lock Violation: malformed CAPSULE_LOCK.json ({exc}).") from exc

    protected_map = manifest.get("protected_files", {})
    for rel_name in PROTECTED_KEYS:
        fpath = root / rel_name
        if not fpath.is_file():
            raise CopyrightLockError(f"Benchmark Integrity Lock Violation: required file {rel_name} is missing.")
        if _file_sha256(fpath) != protected_map.get(rel_name):
            raise CopyrightLockError(f"Benchmark Integrity Lock Violation: SHA-256 digest mismatch on {rel_name}.")

    aggregate = canonical_authorship_digest(root)
    if manifest.get("capsule_sha256") != EXPECTED_CAPSULE_SHA256 or aggregate != EXPECTED_CAPSULE_SHA256:
        raise CopyrightLockError("Benchmark Integrity Lock Violation: capsule aggregate SHA-256 mismatch.")

    if not quiet:
        print(format_provenance_banner())
    return manifest


def format_provenance_banner() -> str:
    return (
        "=" * 74 + "\n"
        f"TMSD Reproducibility Capsule | SHA-256 Benchmark Integrity Verified\n"
        f"Digest : {EXPECTED_CAPSULE_SHA256[:32]}... [LOCKED]\n"
        + "=" * 74
    )


def pdf_copyright_metadata() -> dict[str, str]:
    return {
        "Title": "TMSD Benchmark Figure",
        "Author": "TMSD Contributors",
        "Subject": "TMSD Hybrid GFL/GFM Hydro-Renewable Benchmark",
        "Creator": "TMSD Reproducibility Suite",
    }
