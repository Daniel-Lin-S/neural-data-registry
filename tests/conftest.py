"""Keep isolated registry tests independent of deployment storage settings."""

import pytest


@pytest.fixture(autouse=True)
def isolate_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent developer environment and dotenv paths reaching real disks."""
    monkeypatch.setenv("NDR_PRIVILEGED_SOURCE_ROOTS", "")
    monkeypatch.setenv("NDR_STORAGE_ROOTS", "")
    monkeypatch.setenv("NDR_STORAGE_MOUNT", "")
