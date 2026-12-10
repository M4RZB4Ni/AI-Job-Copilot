import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("raw,expected", [("section", "SECTION"), (" BULLET ", "BULLET")])
def test_environment_is_converted_to_enum(raw, expected):
    result = subprocess.run(
        [sys.executable, "-c", "from app.config import CHUNK_STRATEGY; print(CHUNK_STRATEGY.name)"],
        env={**os.environ, "CHUNK_STRATEGY": raw}, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected


def test_unknown_environment_strategy_fails_before_ingestion():
    result = subprocess.run(
        [sys.executable, "-c", "import app.config"],
        env={**os.environ, "CHUNK_STRATEGY": "bulet"}, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "ConfigurationError: CHUNK_STRATEGY must be 'section' or 'bullet'." in result.stderr
