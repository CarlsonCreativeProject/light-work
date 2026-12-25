"""Exercise the signed updater with disposable RSA keys and install trees."""

import json
import shutil
import subprocess
from zipfile import ZipFile

import pytest

from StudioBackdrop.app import delta
from StudioBackdrop.packaging import make_delta


@pytest.fixture
def update(tmp_path):
    private = tmp_path / "private.pem"
    subprocess.run([delta.OPENSSL, "genrsa", "-out", str(private), "2048"], check=True)
    public = subprocess.check_output([delta.OPENSSL, "rsa", "-in", str(private), "-pubout"])
    old = tmp_path / "old"
    old.mkdir()
    (old / "model").write_bytes(b"unchanged")
    (old / "tool").write_bytes(b"old")
    (old / "gone").mkdir()
    (old / "gone/.DS_Store").touch()
    (old / "link").symlink_to("model")
    new = tmp_path / "new"
    shutil.copytree(old, new, symlinks=True)
    (new / "tool").write_bytes(b"new")
    (new / "tool").chmod(0o755)
    shutil.rmtree(new / "gone")
    (new / "link").unlink()
    (new / "link").symlink_to("tool")
    (new / "empty").mkdir()
    (old / "Icon\r").write_bytes(b"custom")
    versions = ("0.0.39", "0.0.40")
    archive, signature = make_delta.make(old, new, *versions, private, tmp_path / "out")
    return old, tmp_path / "staged", archive, signature, public, *versions


def test_update(update):
    old, staged, archive, *_ = update
    before = delta.fingerprint(old)
    with ZipFile(archive) as bundle:
        assert len(bundle.namelist()) == 2
    delta.stage(*update)
    assert delta.fingerprint(staged) == delta.fingerprint(old.parent / "new")
    assert delta.fingerprint(old) == before
    assert (staged / "Icon\r").read_bytes() == b"custom"
    with pytest.raises(ValueError, match="destination"):
        delta.stage(*update)


@pytest.mark.parametrize("index", [2, 3])
def test_tampering(update, index):
    with update[index].open("ab") as stream:
        stream.write(b"tampering")
    with pytest.raises(ValueError, match="signature"):
        delta.stage(*update)
    assert not update[1].exists()


@pytest.mark.parametrize("change", ["contents", "mode", "link", "extra"])
def test_baseline_mismatch(update, change):
    old = update[0]
    if change == "contents":
        (old / "model").write_bytes(b"modified")
    elif change == "mode":
        (old / "model").chmod(0o700)
    elif change == "link":
        (old / "link").unlink()
        (old / "link").symlink_to("tool")
    else:
        (old / "extra").touch()
    with pytest.raises(ValueError, match="baseline"):
        delta.stage(*update)
    assert not update[1].exists()


def test_wrong_version(update):
    with pytest.raises(ValueError, match="versions"):
        delta.stage(*update[:-1], "0.0.41")


@pytest.mark.parametrize("fault", ["path", "link", "content", "member"])
def test_signed_invalid_patch(update, fault):
    old, staged, archive, signature, *_ = update
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read(delta.MANIFEST))
        member = next(name for name in bundle.namelist() if name != delta.MANIFEST)
    if fault == "path":
        manifest["after"]["../escaped"] = ["dir", 0o755, None]
    if fault == "link":
        manifest["after"]["link"][2] = "../old"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(delta.MANIFEST, json.dumps(manifest))
        bundle.writestr(member, b"wrong" if fault == "content" else b"new")
        if fault == "member":
            bundle.writestr("../escaped", b"bad")
    subprocess.run([delta.OPENSSL, "dgst", "-sha256", "-sign", str(old.parent / "private.pem"),
                    "-out", str(signature), str(archive)], check=True)
    with pytest.raises(ValueError):
        delta.stage(*update)
    assert not staged.exists()
    assert (old / "tool").read_bytes() == b"old"
