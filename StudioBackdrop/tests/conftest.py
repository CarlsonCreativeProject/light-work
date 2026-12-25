"""Keep workspace preferences for all window tests in pytest's temporary directory."""

import pytest
from PySide6.QtCore import QSettings

from StudioBackdrop.app import preferences


@pytest.fixture(autouse=True)
def isolate_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(
        preferences, "QSettings",
        lambda *_: QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat),
    )
