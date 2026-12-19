# Minimal integration tests against the real Google APIs.

# Run with: uv run pytest -m integration tests/test_google_integration.py

import importlib
import os
import pytest

pytestmark = pytest.mark.integration

CANDIDATE_MODULE = "app.benchmark.c_cascade_google"
TEXT_EN = "Good morning. This is a short test."


def _has_credentials() -> bool:
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
        return True
    try:
        import google.auth

        google.auth.default()
        return True
    except Exception:
        return False

@pytest.fixture(autouse=True, scope="module")
def _require_credentials():
    if not _has_credentials():
        pytest.skip("no Google credentials (ADC / GOOGLE_APPLICATION_CREDENTIALS)")

