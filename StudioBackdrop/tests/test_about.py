from PySide6.QtGui import QAction
from PySide6.QtWidgets import QMessageBox

from StudioBackdrop.app.version import BUILD, VERSION
from StudioBackdrop.tests.test_window import open_review


def test_about_menu_reports_version_and_build(tmp_path, qtbot, monkeypatch):
    window = open_review(tmp_path, qtbot, monkeypatch)
    help_menu = next(action.menu() for action in window.menuBar().actions()
                     if action.text() == "Help")
    about = next(action for action in help_menu.actions() if action.text() == "About Light Work")
    assert about.menuRole() == QAction.MenuRole.AboutRole

    shown = []
    monkeypatch.setattr(QMessageBox, "about", lambda *args: shown.append(args))
    about.trigger()
    assert len(shown) == 1
    parent, title, message = shown[0]
    assert parent is window
    assert title == "About Light Work"
    assert message.startswith(f"Light Work {VERSION} (build {BUILD})\n")
    assert "GNU Affero General Public License, version 3 only" in message
    assert "redistribute Light Work under the terms" in message
    assert "no warranty" in message
    assert "https://github.com/CarlsonCreativeProject/light-work" in message
    assert "<" not in message and ">" not in message
