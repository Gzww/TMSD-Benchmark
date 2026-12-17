# =============================================================================
# TMSD Open Benchmark & Reproducibility Capsule
# Module : Hybrid GFL/GFM Hydro-Renewable Trajectory-Manifold Engine
# License: Academic Reproducibility License (see LICENSE)
# =============================================================================
"""Capsule purity audit: <45 total files for GitHub web upload, zero CJK, zero identity leaks."""

from __future__ import annotations

from pathlib import Path
import re

CAPSULE_ROOT = Path(__file__).resolve().parents[1]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")

FORBIDDEN_TERMS = (
    "ICF" + "-CVC",
    "37" + " Hz",
    "37" + "-Hz",
    "C:\\" + "Users\\",
    "/Users/" + "ziwen",
    "Applied" + " Energy",
    "Bidirectional" + " Dual-Extremum",
    "Fang" + " Zeng",
    "Zhang" + " Lan",
    "Lan" + " Zhang",
    "Hongchun" + " Shu",
    "Jieshan" + " Shan",
    "Ziwen" + " Gu",
    "Jun" + " Dong",
    "Xin" + " Wang",
    "Jian" + " Song",
    "Kun" + "ming",
    "Yun" + "nan",
    "3932" + "046",
    "73649" + "5310",
    "5233" + "7005",
    "202607" + "AB040001",
    "202402" + "AG050006",
)
TEXT_SUFFIXES = {".py", ".md", ".toml", ".cff", ".json", ".csv", ".m", ".tex", ""}
EXPECTED_ASSETS = (
    "fig1_workflow.png",
    "fig2_uf_dual_nadir.png",
    "fig3_of_dual_peak.png",
    "fig4_3d_uf_manifold.png",
    "fig5_3d_gscr_surface.png",
    "fig6_multiresource_wear.png",
)


def test_github_web_upload_file_count_and_zero_leaks() -> None:
    repo_files = [
        p for p in CAPSULE_ROOT.rglob("*")
        if p.is_file() and not any(part in {".git", "__pycache__", ".pytest_cache", "output", ".runtime_data"} for part in p.relative_to(CAPSULE_ROOT).parts)
    ]
    # Must stay strictly under GitHub Web UI's 100-file limit (target ~34 files)
    assert len(repo_files) <= 45, f"Too many files for GitHub web drag-and-drop: {len(repo_files)}"

    checked = 0
    for path in sorted(repo_files):
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"LICENSE", "NOTICE", ".gitignore"}:
            continue
        text = path.read_text(encoding="utf-8")
        checked += 1
        assert not CJK_RE.search(text), f"Found non-English CJK characters in {path.relative_to(CAPSULE_ROOT)}"
        for term in FORBIDDEN_TERMS:
            assert term.lower() not in text.lower(), f"Forbidden term '{term}' found in {path.relative_to(CAPSULE_ROOT)}"
    assert checked >= 20


def test_showcase_result_figures_bundled_and_clean() -> None:
    assets_dir = CAPSULE_ROOT / "assets"
    assert assets_dir.is_dir()
    for fname in EXPECTED_ASSETS:
        fpath = assets_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 20_000, f"Missing or empty showcase figure {fname}"
        raw = fpath.read_bytes()
        for term in FORBIDDEN_TERMS:
            assert term.encode("utf-8").lower() not in raw.lower(), f"Metadata leak in {fname}"
