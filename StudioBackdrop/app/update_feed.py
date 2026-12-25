"""Read public GitHub release metadata through Qt's event loop."""

import json
import re

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from .version import VERSION

_FEED = "https://api.github.com/repos/CarlsonCreativeProject/light-work/releases?per_page=100"
_MAX_BYTES = 4 * 1024 * 1024
_TIMEOUT_MS = 10_000
_VERSION = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")


def _parts(version: str) -> tuple[int, ...]:
    if not _VERSION.fullmatch(version):
        raise ValueError("Invalid release version")
    return tuple(map(int, version.split(".")))


def is_newer(candidate: str, current: str) -> bool:
    return _parts(candidate) > _parts(current)


def _latest_version(payload: bytes) -> str | None:
    return _latest_release(payload)[0]


def _latest_release(payload: bytes) -> tuple[str | None, bool]:
    releases = json.loads(payload)
    if not isinstance(releases, list):
        return None, False
    latest = None
    patch_available = False
    for release in releases:
        if not isinstance(release, dict) or release.get("draft") is not False:
            continue
        if not isinstance(release.get("published_at"), str) or not release["published_at"]:
            continue
        tag = release.get("tag_name")
        assets = release.get("assets")
        if not isinstance(tag, str) or not tag.startswith("v") or not isinstance(assets, list):
            continue
        version = tag[1:]
        try:
            _parts(version)
        except ValueError:
            continue
        uploaded = {
            asset["name"]
            for asset in assets
            if isinstance(asset, dict) and asset.get("state") == "uploaded"
            and isinstance(asset.get("name"), str)
        }
        if (f"Light-Work-{version}.dmg" in uploaded
                and (latest is None or is_newer(version, latest))):
            latest = version
            patch = f"Light-Work-{VERSION}-to-{version}.zip"
            patch_available = patch in uploaded and f"{patch}.sig" in uploaded
    return latest, patch_available


class UpdateFeed(QObject):
    """One request at a time. Cancellation suppresses completion."""

    finished = Signal(object, str)

    def __init__(self, parent: QObject):
        super().__init__(parent)
        self.patch_available = False
        self._network = QNetworkAccessManager(self)
        self._reply = None
        self._timeout = QTimer(self)
        self._timeout.setSingleShot(True)
        self._timeout.timeout.connect(self._timed_out)

    def check(self) -> None:
        if self._reply is not None:
            return
        self.patch_available = False
        request = QNetworkRequest(QUrl(_FEED))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", b"Light-Work")
        attr = QNetworkRequest.Attribute
        request.setAttribute(attr.RedirectPolicyAttribute, QNetworkRequest.RedirectPolicy.ManualRedirectPolicy)
        for policy in (attr.CookieLoadControlAttribute, attr.CookieSaveControlAttribute,
                       attr.AuthenticationReuseAttribute):
            request.setAttribute(policy, QNetworkRequest.LoadControl.Manual)
        reply = self._network.get(request)
        self._reply = reply
        reply.setReadBufferSize(_MAX_BYTES + 1)
        reply.readyRead.connect(self._check_size)
        reply.finished.connect(self._completed)
        self._timeout.start(_TIMEOUT_MS)

    def cancel(self) -> None:
        reply = self._reply
        if reply is not None:
            self._reply = None
            self._timeout.stop()
            reply.readyRead.disconnect(self._check_size)
            reply.finished.disconnect(self._completed)
            reply.abort()
            reply.deleteLater()

    def _timed_out(self) -> None:
        self.cancel()
        self.finished.emit(None, "The update check timed out.")

    def _check_size(self) -> None:
        if self._reply is not None and self._reply.bytesAvailable() > _MAX_BYTES:
            self.cancel()
            self.finished.emit(None, "The release list is too large.")

    def _completed(self) -> None:
        reply = self._reply
        if reply is None:
            return
        self._reply = None
        self._timeout.stop()
        reply.deleteLater()
        if (reply.error() != QNetworkReply.NetworkError.NoError
                or reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute) != 200):
            self.finished.emit(None, "Could not reach GitHub to check for updates.")
            return
        payload = bytes(reply.read(_MAX_BYTES + 1))
        if len(payload) > _MAX_BYTES:
            self.finished.emit(None, "The release list is too large.")
            return
        try:
            latest, self.patch_available = _latest_release(payload)
        except (ValueError, RecursionError):
            latest = None
        if latest is None:
            self.finished.emit(None, "GitHub returned no usable Light Work releases.")
            return
        self.finished.emit(latest, "")
