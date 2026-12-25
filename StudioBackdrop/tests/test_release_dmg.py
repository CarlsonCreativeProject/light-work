"""Isolated tests for the release gate and disk-image verification sequence."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from StudioBackdrop.packaging import release_dmg, rehearsal_dmg


@pytest.fixture
def paths(tmp_path):
    build = tmp_path / "build"
    install = build / "install"
    install.mkdir(parents=True)
    (install / "sample").write_bytes(b"fixture")
    fingerprint = release_dmg.verify_install.fingerprint(install)
    (build / "fingerprint.json").write_text(json.dumps(fingerprint))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    return build, artifacts, tmp_path / "new"


def test_rehearsal_and_uncleared_inputs_are_blocked(paths, monkeypatch):
    build, artifacts, output = paths
    monkeypatch.setattr(rehearsal_dmg, "make_image", lambda *args: pytest.fail("Unexpected image"))
    marker = build / "NOT FOR DISTRIBUTION.txt"
    marker.touch()
    with pytest.raises(ValueError, match="Internal rehearsals"):
        release_dmg.prepare(*paths)
    marker.unlink()
    manifest = {"core": {"redistribution": {"cleared": False}}}
    monkeypatch.setattr(release_dmg.models, "load_components", lambda: manifest)
    with pytest.raises(ValueError, match="clearance"):
        release_dmg.prepare(*paths)
    assert not output.exists()


def test_fresh_output_and_recorded_build_are_required(paths, monkeypatch):
    build, artifacts, output = paths
    monkeypatch.setattr(release_dmg.release_inputs, "verified_inputs", lambda *args: None)
    monkeypatch.setattr(rehearsal_dmg, "make_image", lambda *args: pytest.fail("Unexpected image"))
    output.mkdir()
    with pytest.raises(ValueError, match="new output"):
        release_dmg.prepare(*paths)
    output.rmdir()
    (build / "install/sample").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        release_dmg.prepare(*paths)
    assert not output.exists()


@pytest.mark.parametrize("case", ["success", "read-write", "changed-extraction"])
def test_cli_with_simulated_image_tools(paths, monkeypatch, case, capsys):
    build, artifacts, output = paths
    verified = []
    calls = []
    monkeypatch.setattr(release_dmg.release_inputs, "verified_inputs", lambda *args: None)
    monkeypatch.setattr(release_dmg.release_inputs, "verify_freezer_sources", lambda *args: None)

    def verify(root, *, release):
        assert release
        verified.append(root)
        result = release_dmg.verify_install.fingerprint(root, folder_icon=len(verified) == 2)
        if case == "changed-extraction" and len(verified) == 2:
            result["sample"]["mode"] = 0
        return result

    def fake_run(tool, *args):
        if tool == "/usr/bin/ditto":
            # Preserve resource forks and Finder flags when simulating the disk image.
            subprocess.run([tool, *args], check=True)
            return
        assert tool == "/usr/bin/hdiutil"
        action = args[0]
        calls.append(action)
        if action == "create":
            assert args[args.index("-volname") + 1] == release_dmg.BETA.volume
            args[-1].write_bytes(b"simulated image")
        if action == "attach":
            assert "-readonly" in args
            mount = args[args.index("-mountpoint") + 1]
            subprocess.run(["/usr/bin/ditto", output / "verification/image", mount], check=True)

    monkeypatch.setattr(release_dmg.verify_install, "verify", verify)
    monkeypatch.setattr(rehearsal_dmg, "run", fake_run)
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(
        f_flag=0 if case == "read-write" else os.ST_RDONLY,
    ))
    monkeypatch.setattr("sys.argv", [
        "release_dmg", "--build", str(build), "--artifacts", str(artifacts), "--output", str(output),
    ])
    image = output / "Light-Work-0.1.1.dmg"
    checksum = image.with_suffix(".dmg.sha256")
    if case == "success":
        release_dmg.main()
        assert verified == [build / "install", output / "verification/Extracted Light Work"]
        digest = hashlib.sha256(b"simulated image").hexdigest()
        assert checksum.read_text() == f"{digest}  {image.name}\n"
        assert digest in capsys.readouterr().out
        assert image.read_bytes() == b"simulated image"
    else:
        with pytest.raises(SystemExit) as error:
            release_dmg.main()
        assert error.value.code == 1
        assert not image.exists() and not checksum.exists()
    assert calls == ["create", "verify", "attach", "detach"]


def test_layout_keeps_internal_default_and_uses_beta_branding():
    assert b"Light Work INTERNAL" in rehearsal_dmg.background_alias()
    public = rehearsal_dmg.background_alias(release_dmg.BETA)
    assert b"/Volumes/Light Work 0.1.1" in public
    assert b"INTERNAL" not in public
    assert rehearsal_dmg.background(1).tobytes() != rehearsal_dmg.background(1, release_dmg.BETA).tobytes()
