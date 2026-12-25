"""Check for Light Work releases without interrupting an editing session."""

import time

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .theme import ThemeCheckBox, style_dialog
from .update_download import is_supported, queue_update, take_result
from .update_feed import UpdateFeed, is_newer
from .update_install import can_rollback
from .version import VERSION

RELEASES = "https://github.com/CarlsonCreativeProject/light-work/releases"
AUTOMATIC = "updates/automatic"
AUTO_INSTALL = "updates/autoInstall"
LAST_CHECK = "updates/lastCheck"
NOTIFIED = "updates/notifiedVersion"
DAY = 24 * 60 * 60
CHECK = "Check for Updates…"


class Updates(QObject):
    available = Signal(str)

    def __init__(self, window, menu, settings):
        super().__init__(window)
        self.settings = settings
        self.feed = UpdateFeed(self)
        self.feed.finished.connect(self._finished)
        self.action = QAction(CHECK, self)
        self.action.setMenuRole(QAction.MenuRole.NoRole)
        self.action.triggered.connect(self.show)
        menu.addAction(self.action)
        self.dialog = None
        self._opened = False
        self._checking = False
        self._background = False
        self._available = None
        self._queued = False
        self._result = ""
        self._result_timer = QTimer(self, interval=2000)
        self._result_timer.timeout.connect(self._read_result)

    def check_on_open(self):
        if self._opened:
            return
        self._opened = True
        self._read_result()
        if not self.settings.value(AUTOMATIC, False, type=bool):
            return
        last = self.settings.value(LAST_CHECK, 0, type=int)
        if time.time() - last >= DAY:
            self._check(background=True)

    def show(self):
        if self.dialog is None:
            self._build_dialog()
        if self.dialog.isVisible():
            self.dialog.raise_()
            self.dialog.activateWindow()
            return
        checks = self.settings.value(AUTOMATIC, False, type=bool)
        self.automatic.setChecked(checks)
        self.auto_install.setChecked(checks and self.settings.value(AUTO_INSTALL, False, type=bool))
        if self._queued:
            self._show_status(self._result)
        elif self._checking:
            self._show_status("Checking for updates…")
        elif self._available:
            self._show_status(f"Light Work {self._available} is available")
        else:
            self._check()
        self.dialog.show()

    def _build_dialog(self):
        self.dialog = QDialog(self.parent())
        self.dialog.setWindowTitle("Light Work Updates")
        self.dialog.setFixedWidth(440)
        style_dialog(self.dialog, "workspace")
        layout = QVBoxLayout(self.dialog)
        layout.setContentsMargins(24, 24, 24, 20)
        layout.setSpacing(8)
        self.status = QLabel(objectName="dialogTitle")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addWidget(QLabel(f"Installed version {VERSION}", objectName="muted"))
        self.result = QLabel(objectName="muted")
        self.result.setTextFormat(Qt.TextFormat.PlainText)
        self.result.setWordWrap(True)
        layout.addWidget(self.result)
        layout.addSpacing(12)
        self.automatic = ThemeCheckBox("Check automatically when Light Work opens")
        self.automatic.clicked.connect(self._set_automatic)
        layout.addWidget(self.automatic)
        layout.addWidget(QLabel("Checks GitHub at most once every 24 hours.", objectName="muted"))
        layout.addSpacing(6)
        self.auto_install = ThemeCheckBox("Install signed updates automatically")
        self.auto_install.clicked.connect(self._set_auto_install)
        layout.addWidget(self.auto_install)
        self.instructions = QLabel(objectName="muted")
        self.instructions.setWordWrap(True)
        layout.addWidget(self.instructions)
        self.install = QPushButton("Install on Quit")
        self.install.setProperty("primary", True)
        self.install.clicked.connect(lambda: self._queue(self._available))
        self.rollback = QPushButton("Restore Previous Version")
        self.rollback.clicked.connect(lambda: self._queue("rollback"))
        actions = QHBoxLayout()
        actions.addWidget(self.install)
        actions.addWidget(self.rollback)
        layout.addLayout(actions)
        layout.addSpacing(12)
        buttons = QHBoxLayout()
        self.retry = QPushButton("Check Again")
        self.retry.clicked.connect(lambda: self._check())
        self.releases = QPushButton("View on GitHub")
        self.releases.clicked.connect(self._open_releases)
        close = QPushButton("Close")
        close.clicked.connect(self.dialog.close)
        buttons.addWidget(self.retry)
        buttons.addStretch()
        buttons.addWidget(self.releases)
        buttons.addWidget(close)
        layout.addLayout(buttons)

    def _set_automatic(self, enabled):
        self.settings.setValue(AUTOMATIC, enabled)
        self.auto_install.setEnabled(enabled and is_supported() and not self._queued)
        if not enabled:
            self.auto_install.setChecked(False)
            self.settings.setValue(AUTO_INSTALL, False)
        self.settings.sync()

    def _set_auto_install(self, enabled):
        self.settings.setValue(AUTO_INSTALL, enabled and self.automatic.isChecked())
        self.settings.sync()

    def _check(self, *, background=False):
        if self._checking or self._queued:
            return
        self._checking = True
        self._background = background
        self._available = None
        self.action.setText(f"{CHECK}  ·  Installation status" if self._result else CHECK)
        self.settings.setValue(LAST_CHECK, int(time.time()))
        self.settings.sync()
        if self.dialog:
            self._show_status("Checking for updates…")
        self.feed.check()

    def _finished(self, latest, error):
        if not self._checking:
            return
        self._checking = False
        if error or not latest:
            message = error or "Could not check for updates."
        else:
            self._available = latest if is_newer(latest, VERSION) else None
            if self._available:
                message = f"Light Work {latest} is available"
                self.action.setText(f"{CHECK}  ·  {latest} available")
                if (self._background and self._can_install()
                        and self.settings.value(AUTOMATIC, False, type=bool)
                        and self.settings.value(AUTO_INSTALL, False, type=bool)):
                    self._queue(latest)
                    if self._queued:
                        return
            else:
                message = "Light Work is up to date"
                if not self._result:
                    self.action.setText(CHECK)
        if self.dialog and self.dialog.isVisible():
            self._show_status(message)
        elif (self._background and self._available and not error
              and self.settings.value(AUTOMATIC, False, type=bool)
              and self.settings.value(NOTIFIED) != self._available):
            self.available.emit(self._available)

    def _can_install(self):
        return bool(self._available and self.feed.patch_available and is_supported())

    def _queue(self, target):
        if self._checking or self._queued or not is_supported():
            return
        if target == "rollback":
            if not can_rollback():
                return
            self.settings.setValue(AUTO_INSTALL, False)
            self.settings.sync()
            if self.dialog:
                self.auto_install.setChecked(False)
        elif target != self._available or not self._can_install():
            return
        try:
            queue_update(target)
        except (ValueError, OSError) as error:
            self._result = f"Could not schedule installation. {error}"
            self.action.setText(f"{CHECK}  ·  Installation failed")
        else:
            self._queued = True
            self._result_timer.start()
            self._result = ("Previous version queued" if target == "rollback"
                            else f"Light Work {target} queued")
            self.action.setText(f"{CHECK}  ·  {self._result}")
        if self.dialog:
            self._show_status(self._result if self._queued else "Installation failed")

    def _read_result(self):
        result = take_result()
        if not result:
            return
        self._result_timer.stop()
        self._queued = False
        self._result = result
        self.action.setText(f"{CHECK}  ·  Installation status")
        if self.dialog:
            self._show_status("Installation status")

    def mark_notified(self, version):
        self.settings.setValue(NOTIFIED, version)
        self.settings.sync()

    def _show_status(self, message):
        self.status.setText(message)
        self.result.setText(self._result)
        self.result.setVisible(bool(self._result and self._result != message))
        self.retry.setEnabled(not self._checking and not self._queued)
        supported = is_supported()
        self.auto_install.setEnabled(self.automatic.isChecked() and supported and not self._queued)
        self.install.setVisible(self._can_install() and not self._queued)
        self.rollback.setVisible(supported and can_rollback() and not self._queued)
        self.rollback.setEnabled(not self._checking)
        self.instructions.setText(
            "Finish your sessions, then quit Light Work and Lightroom Classic."
            if supported else "Install updates from GitHub for this copy of Light Work."
        )
        self.releases.setVisible(bool(self._available))
        self.dialog.layout().activate()
        self.dialog.adjustSize()

    def _open_releases(self):
        if not self._available or not is_newer(self._available, VERSION):
            return
        if not QDesktopServices.openUrl(QUrl(f"{RELEASES}/tag/v{self._available}")):
            self._show_status("Could not open GitHub in your browser.")

    def close(self):
        self._result_timer.stop()
        if self.dialog:
            self.dialog.close()
        if self._checking:
            self._checking = False
            self.feed.cancel()
