"""Shared pytest fixtures for AlphaVision test suite."""

from __future__ import annotations

import pytest

from alphavision.config import DEFAULT_CALIBRATION_PATH, DEFAULT_CHECKPOINT_PATH


@pytest.fixture(scope="session")
def trained_artifacts_available() -> bool:
    """Return True when trained model and calibration artifacts exist on disk."""
    return DEFAULT_CHECKPOINT_PATH.exists() and DEFAULT_CALIBRATION_PATH.exists()
