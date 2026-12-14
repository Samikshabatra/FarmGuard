from __future__ import annotations

import pytest

from farmguard.config import PROJECT_ROOT, load_config


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
