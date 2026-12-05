import pytest


@pytest.fixture(autouse=True)
def no_web_detectors(monkeypatch):
    """Tests never open the real detector websites unless they opt in."""
    monkeypatch.setenv("DESLOPIFY_DETECTORS", "")
