import pytest
from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMainWindow

from StudioBackdrop.app import updates
from StudioBackdrop.app.version import VERSION
from StudioBackdrop.tests.test_window import open_review


class FakeFeed(QObject):
    finished = Signal(object, str)

    def __init__(self, parent):
        super().__init__(parent)
        self.checks = 0
        self.cancelled = False
        self.patch_available = False

    def check(self):
        self.checks += 1

    def cancel(self):
        self.cancelled = True


@pytest.fixture(autouse=True)
def fake_feed(monkeypatch):
    monkeypatch.setattr(updates, "UpdateFeed", FakeFeed)
    monkeypatch.setattr(updates, "is_supported", lambda: True)
    monkeypatch.setattr(updates, "can_rollback", lambda: False)
    monkeypatch.setattr(updates, "take_result", lambda: "")
    queued = []
    monkeypatch.setattr(updates, "queue_update", queued.append)
    return queued


@pytest.fixture
def checker(tmp_path, qtbot):
    window = QMainWindow()
    qtbot.addWidget(window)
    settings = QSettings(str(tmp_path / "updates.ini"), QSettings.Format.IniFormat)
    yield updates.Updates(window, window.menuBar().addMenu("Help"), settings)


def test_manual_install_requires_patch_and_queues_once(checker, fake_feed):
    checker.show()
    assert not checker.auto_install.isEnabled()
    checker.feed.finished.emit("2.0.0", "")
    assert checker.install.isHidden()
    assert checker.releases.isVisible()
    checker.retry.click()
    checker.feed.patch_available = True
    checker.feed.finished.emit("2.0.0", "")
    assert checker.install.isVisible()
    assert fake_feed == []
    checker.install.click()
    checker.install.click()
    assert fake_feed == ["2.0.0"]
    assert "queued" in checker.status.text()
    assert not checker.retry.isEnabled()
    checker.dialog.close()
    checker.show()
    assert checker.feed.checks == 2


def test_auto_install_requires_separate_opt_in(checker, fake_feed):
    checker.show()
    checker.automatic.click()
    assert checker.auto_install.isEnabled()
    assert not checker.auto_install.isChecked()
    checker.feed.patch_available = True
    checker.feed.finished.emit(VERSION, "")
    checker.dialog.close()
    checker.settings.remove(updates.LAST_CHECK)
    checker.check_on_open()
    checker.feed.finished.emit("2.0.0", "")
    assert fake_feed == []
    checker.show()
    checker.auto_install.click()
    assert checker.settings.value(updates.AUTO_INSTALL, type=bool)
    checker.automatic.click()
    assert not checker.auto_install.isChecked()
    assert not checker.settings.value(updates.AUTO_INSTALL, type=bool)


@pytest.mark.parametrize("supported, patch", [(True, True), (False, True), (True, False)])
def test_background_install(checker, fake_feed, monkeypatch, supported, patch):
    monkeypatch.setattr(updates, "is_supported", lambda: supported)
    checker.settings.setValue(updates.AUTOMATIC, True)
    checker.settings.setValue(updates.AUTO_INSTALL, True)
    checker.check_on_open()
    checker.feed.patch_available = patch
    checker.feed.finished.emit("2.0.0", "")
    checker.feed.finished.emit("2.0.0", "")
    assert fake_feed == (["2.0.0"] if supported and patch else [])
    checker.show()
    assert checker.install.isHidden()
    assert checker.releases.isVisible()


def test_rollback_disables_auto_install(checker, fake_feed, monkeypatch):
    monkeypatch.setattr(updates, "can_rollback", lambda: True)
    checker.settings.setValue(updates.AUTOMATIC, True)
    checker.settings.setValue(updates.AUTO_INSTALL, True)
    checker.show()
    checker.feed.finished.emit(VERSION, "")
    assert checker.rollback.isVisible()
    checker.rollback.click()
    assert fake_feed == ["rollback"]
    assert not checker.settings.value(updates.AUTO_INSTALL, type=bool)
    assert not checker.auto_install.isChecked()


def test_install_failure_and_retry(checker, monkeypatch):
    def fail(target):
        raise OSError("No space left")

    monkeypatch.setattr(updates, "queue_update", fail)
    checker.show()
    checker.feed.patch_available = True
    checker.feed.finished.emit("2.0.0", "")
    checker.install.click()
    assert "No space left" in checker.result.text()
    assert checker.install.isVisible()
    monkeypatch.setattr(updates, "queue_update", lambda target: None)
    checker.install.click()
    monkeypatch.setattr(updates, "take_result", lambda: "Installation timed out")
    checker._result_timer.timeout.emit()
    assert "timed out" in checker.result.text()
    assert checker.retry.isEnabled()


def test_previous_install_result_visible_without_opt_in(checker, monkeypatch):
    monkeypatch.setattr(updates, "take_result", lambda: "Restored previous version")
    checker.check_on_open()
    assert checker.feed.checks == 0
    assert "Installation status" in checker.action.text()
    checker.show()
    checker.feed.finished.emit(None, "Offline")
    assert checker.result.text() == "Restored previous version"
    assert checker.status.text() == "Offline"


def test_help_menu_checks_only_on_request(tmp_path, qtbot, monkeypatch):
    window = open_review(tmp_path, qtbot, monkeypatch)
    checker = window.updates
    assert checker.feed.checks == 0
    help_menu = next(action.menu() for action in window.menuBar().actions()
                     if action.text() == "Help")
    action = next(item for item in help_menu.actions() if item.text() == "Check for Updates…")
    action.trigger()
    action.trigger()
    assert checker.feed.checks == 1
    assert checker.dialog.isVisible()
    assert not checker.automatic.isChecked()
    assert not checker.retry.isEnabled()
    checker.feed.finished.emit(VERSION, "")
    assert checker.status.text() == "Light Work is up to date"
    assert not checker.releases.isVisible()
    checker.retry.click()
    assert checker.feed.checks == 2
    checker.feed.finished.emit(None, "Could not reach GitHub.")
    assert checker.status.text() == "Could not reach GitHub."
    assert checker.retry.isEnabled()


def test_automatic_checks_persist_and_run_once_daily(tmp_path, qtbot, monkeypatch):
    now = 1_800_000_000
    monkeypatch.setattr(updates.time, "time", lambda: now)
    windows = []

    def launch():
        window = QMainWindow()
        windows.append(window)
        qtbot.addWidget(window)
        settings = QSettings(str(tmp_path / "updates.ini"), QSettings.Format.IniFormat)
        checker = updates.Updates(window, window.menuBar().addMenu("Help"), settings)
        checker.check_on_open()
        return checker

    first = launch()
    assert first.feed.checks == 0
    first.show()
    first.automatic.click()
    first.feed.finished.emit(VERSION, "")
    first.close()
    now += updates.DAY - 1
    assert launch().feed.checks == 0
    now += 1
    second = launch()
    assert second.feed.checks == 1
    second.check_on_open()
    assert second.feed.checks == 1
    second.feed.finished.emit(None, "Offline")
    assert second.dialog is None
    assert second.action.text() == updates.CHECK
    assert launch().feed.checks == 0
    now += updates.DAY
    third = launch()
    assert third.feed.checks == 1
    third.show()
    assert third.automatic.isChecked()
    assert third.feed.checks == 1
    third.automatic.click()
    third.close()
    assert third.feed.cancelled
    third.feed.finished.emit("99.0.0", "")
    assert third.action.text() == updates.CHECK
    now += updates.DAY
    assert launch().feed.checks == 0


def test_background_update_only_opens_github_on_click(tmp_path, qtbot, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url.toString()) or True)
    window = QMainWindow()
    qtbot.addWidget(window)
    settings = QSettings(str(tmp_path / "updates.ini"), QSettings.Format.IniFormat)
    settings.setValue(updates.AUTOMATIC, True)
    checker = updates.Updates(window, window.menuBar().addMenu("Help"), settings)
    checker.check_on_open()
    checker.feed.finished.emit("99.0.0", "")
    assert checker.dialog is None
    assert "99.0.0 available" in checker.action.text()
    checker.action.trigger()
    assert checker.feed.checks == 1
    assert checker.releases.isVisible()
    assert "99.0.0" in checker.status.text()
    assert opened == []
    checker.releases.click()
    assert opened == ["https://github.com/CarlsonCreativeProject/light-work/releases/tag/v99.0.0"]
    checker.retry.click()
    checker.feed.finished.emit(None, "Offline")
    assert checker.action.text() == updates.CHECK
    assert checker.releases.isHidden()
    assert checker.status.text() == "Offline"


def test_grid_defers_notice_until_import_status_clears(tmp_path, qtbot, monkeypatch):
    settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    settings.setValue(updates.AUTOMATIC, True)
    window = open_review(tmp_path, qtbot, monkeypatch)
    checker = window.updates
    assert checker.feed.checks == 1
    window.views["Grid"].trigger()
    window.statusBar().showMessage("Importing photos")
    focus = QApplication.focusWidget()
    checker.feed.finished.emit("99.0.0", "")
    assert window._footer_status.text() == "Importing photos"
    assert not settings.contains(updates.NOTIFIED)
    window.statusBar().clearMessage()
    assert window._footer_status.isVisible()
    assert "99.0.0 available" in window._footer_status.text()
    assert QApplication.focusWidget() is focus
    assert checker.dialog is None
    assert settings.value(updates.NOTIFIED) == "99.0.0"
    window._clear_update_notice()
    settings.remove(updates.LAST_CHECK)
    again = updates.Updates(window, window.menuBar().addMenu("Help"), settings)
    again.available.connect(window._announce_update)
    again.check_on_open()
    again.feed.finished.emit("99.0.0", "")
    assert window._footer_status.isHidden()
