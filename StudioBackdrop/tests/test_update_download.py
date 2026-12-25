from io import BytesIO
from types import SimpleNamespace

import pytest

from StudioBackdrop.app import update_download as transfer


@pytest.fixture
def network(monkeypatch):
    connections = []
    replies = []

    class Http:
        def __init__(self, host, timeout):
            connections.append(host)

        def request(self, method, path, headers):
            assert method == "GET"
            assert headers == {"User-Agent": "Light-Work"}

        def getresponse(self):
            status, headers, body = replies.pop(0)
            return SimpleNamespace(status=status, getheader=headers.get, read=BytesIO(body).read)

        def close(self):
            pass

    monkeypatch.setattr(transfer.http.client, "HTTPSConnection", Http)
    return replies, connections


def test_only_signed_pair(tmp_path, network):
    replies, hosts = network
    for value in (b"sig", b"patch"):
        replies.extend([(302, {"Location": "https://release-assets.githubusercontent.com/f?x=1"}, b""),
                        (200, {"Content-Length": str(len(value))}, value)])
    patch, signature = transfer.download("0.2.0", tmp_path)
    assert hosts == ["github.com", "release-assets.githubusercontent.com"] * 2
    assert patch.read_bytes() == b"patch" and signature.read_bytes() == b"sig"
    assert patch.name == f"Light-Work-{transfer.VERSION}-to-0.2.0.zip"
    assert signature.name == patch.name + ".sig"


@pytest.mark.parametrize("reply", [
    (302, {"Location": "https://example.com/patch"}, b""),
    (302, {"Location": "http://release-assets.githubusercontent.com/patch"}, b""),
    (404, {}, b""), (200, {"Content-Length": "4097"}, b""),
    (200, {"Content-Length": "4"}, b"abc"), (200, {"Content-Length": "2"}, b"abc"),
])
def test_failed_download_stops_before_archive(tmp_path, network, reply):
    replies, hosts = network
    replies.append(reply)
    with pytest.raises((OSError, ValueError)):
        transfer.download("0.2.0", tmp_path)
    assert hosts == ["github.com"]


def test_result_read_once(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "_result", lambda: tmp_path / "result")
    transfer.record_result("Restored")
    assert transfer.take_result() == "Restored"
    assert transfer.take_result() == ""
