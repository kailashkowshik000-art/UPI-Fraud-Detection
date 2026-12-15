"""
tests/conftest.py — Pytest configuration and test-only fixture resolution.
=============================================================================
Provides a test-only helper that resolves legacy Phase 1–8 artifact paths.

On a fresh GitHub clone the archived legacy datasets under archive/ are not
present (that directory is intentionally git-ignored, see .gitignore). Prefer
the tracked copy under tests/fixtures/, then fall back to the production
resolver src.config.get_legacy_artifact_path() which checks dataset/ and
archive/legacy_datasets/.
"""

from pathlib import Path

from src.config import get_legacy_artifact_path

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def legacy_fixture_path(filename: str) -> Path:
    """Resolve a legacy test artifact path.

    Resolution order:
      1. tests/fixtures/<filename>  (tracked copy, present on fresh clone)
      2. src.config.get_legacy_artifact_path(filename)
         (dataset/ then archive/legacy_datasets/)
    """
    fixture = FIXTURES_DIR / filename
    if fixture.is_file():
        return fixture
    return get_legacy_artifact_path(filename)
