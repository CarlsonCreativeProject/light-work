import json

import pytest
from PySide6.QtCore import QObject, Signal
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest

from StudioBackdrop.app import update_feed
from StudioBackdrop.app.version import VERSION


def release(version, **fields):
    return {
        "tag_name": f"v{version}",
        "draft": False,
        "prerelease": True,
        "published_at": "2026-12-24T00:00:00Z",
        "assets": [{"name": f"Light-Work-{version}.dmg", "state": "uploaded"}],
        **fields,
    }


def test_latest_published_dmg_includes_beta():
    releases = [
        release("0.9.9"),
        release("0.10.0"),
        release("0.2.0", prerelease=False),
        release("3.0.0", draft=True),
        release("4.0.0", published_at=None),
        release("5.0.0", assets=release("4.0.0")["assets"]),
        release("6.0.0", assets=[{"name": "Light-Work-6.0.0.dmg", "state": "open"}]),
        release("7.0.0", tag_name="7.0.0"),
        release("8.0.0-beta"),
        release("9.01.0"),
        release("10.0"),
        None,
    ]
    assert update_feed._latest_version(json.dumps(releases).encode()) == "0.10.0"
    assert update_feed.is_newer("0.10.0", "0.9.9")
    assert not update_feed.is_newer("0.10.0", "0.10.0")
    assert not update_feed.is_newer("0.10.0", "1.0.0")


class Reply(QObject):
    readyRead = Signal()
    finished = Signal()
    status = 200
    failure = QNetworkReply.NetworkError.NoError
    payload = b""
    aborted = False

    def setReadBufferSize(self, limit):
        self.limit = limit

    def bytesAvailable(self):
        return len(self.payload)

    def read(self, limit):
        return self.payload[:limit]

    def attribute(self, attribute):
        assert attribute == QNetworkRequest.Attribute.HttpStatusCodeAttribute
        return self.status

    def error(self):
        return self.failure

    def abort(self):
        self.aborted = True
        self.finished.emit()


@pytest.fixture
def request_check(qtbot, monkeypatch):
    parent = QObject()
    feed = update_feed.UpdateFeed(parent)
    requests = []
    reply = Reply(parent)

    def get(request):
        requests.append(request)
        return reply

    monkeypatch.setattr(feed._network, "get", get)
    results = []
    feed.finished.connect(lambda version, error: results.append((version, error)))
    feed.check()
    feed.check()
    assert len(requests) == 1
    yield feed, requests[0], reply, results
    feed.cancel()


def test_check_public_metadata(request_check):
    feed, request, reply, results = request_check
    assert request.url().toString() == (
        "https://api.github.com/repos/CarlsonCreativeProject/light-work/releases?per_page=100"
    )
    assert not request.hasRawHeader("Authorization")
    assert request.attribute(QNetworkRequest.Attribute.RedirectPolicyAttribute) == (
        QNetworkRequest.RedirectPolicy.ManualRedirectPolicy
    )
    assert feed._timeout.isActive()
    assert not results
    reply.payload = json.dumps([release("0.1.0")]).encode()
    reply.finished.emit()
    assert results == [("0.1.0", "")]
    assert not feed._timeout.isActive()


@pytest.mark.parametrize("archive, signature, expected", [
    ("uploaded", "uploaded", True),
    ("uploaded", None, False),
    (None, "uploaded", False),
    ("uploaded", "open", False),
    ("open", "uploaded", False),
])
def test_patch_requires_matching_uploaded_pair_on_latest_release(
    request_check, archive, signature, expected,
):
    feed, _, reply, results = request_check
    latest = release("2.0.0")
    for extension, state in ((".zip", archive), (".zip.sig", signature)):
        if state:
            name = f"Light-Work-{VERSION}-to-2.0.0{extension}"
            latest["assets"].append({"name": name, "state": state})
    older = release("1.0.0")
    for extension in (".zip", ".zip.sig"):
        older["assets"].append({
            "name": f"Light-Work-{VERSION}-to-1.0.0{extension}", "state": "uploaded"
        })
    reply.payload = json.dumps([older, latest]).encode()
    reply.finished.emit()
    assert results == [("2.0.0", "")]
    assert feed.patch_available is expected


@pytest.mark.parametrize("status, failure, payload", [
    (302, QNetworkReply.NetworkError.NoError, b"[]"),
    (403, QNetworkReply.NetworkError.NoError, b"[]"),
    (200, QNetworkReply.NetworkError.HostNotFoundError, b"[]"),
    (200, QNetworkReply.NetworkError.NoError, b"invalid"),
    (200, QNetworkReply.NetworkError.NoError, b"{}"),
    (200, QNetworkReply.NetworkError.NoError, b"[]"),
])
def test_failed_check(request_check, status, failure, payload):
    _, _, reply, results = request_check
    reply.status = status
    reply.failure = failure
    reply.payload = payload
    reply.finished.emit()
    [(version, error)] = results
    assert version is None and error


@pytest.mark.parametrize("cause", ["timeout", "size", "cancel"])
def test_abort(request_check, cause):
    feed, _, reply, results = request_check
    if cause == "timeout":
        feed._timeout.timeout.emit()
    elif cause == "size":
        reply.payload = b"x" * reply.limit
        reply.readyRead.emit()
    else:
        feed.cancel()
    assert reply.aborted
    assert not feed._timeout.isActive()
    if cause == "cancel":
        assert not results
    else:
        [(version, error)] = results
        assert version is None and error
