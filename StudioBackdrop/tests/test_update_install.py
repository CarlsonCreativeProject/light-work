import os
from pathlib import Path
import plistlib

import pytest

from StudioBackdrop.app import delta, update_download, update_install as installer


def _folder(path: Path, version: str):
    launcher = path / installer._LAUNCHER
    launcher.parent.mkdir(parents=True)
    launcher.write_text(version)
    launcher.chmod(0o755)
    (launcher.parents[1] / "Info.plist").write_bytes(plistlib.dumps({
        "CFBundleIdentifier": installer.DESKTOP_IDENTIFIER,
        "CFBundleExecutable": launcher.name,
        "CFBundleShortVersionString": version,
    }))


@pytest.fixture
def install(tmp_path, monkeypatch):
    current = tmp_path / "Light Work"
    _folder(current, installer.VERSION)
    monkeypatch.setattr(installer, "installation", lambda: current)
    monkeypatch.setattr(installer, "_busy", lambda pid: False)
    monkeypatch.setattr(installer, "_verify", lambda folder, version: None)
    monkeypatch.setattr(update_download, "download", lambda target, directory: (None, None))
    monkeypatch.setattr(delta, "stage", lambda old, dest, *args: _folder(dest, args[-1]))
    return current


def test_atomic_update_and_rollback(install, monkeypatch):
    original = delta.fingerprint(install)
    installer._run(["install", "42", "0.2.0"])
    assert installer._metadata(install) == "0.2.0"
    monkeypatch.setattr(installer, "VERSION", "0.2.0")
    assert installer.can_rollback()
    installer._run(["rollback", "42"])
    assert delta.fingerprint(install) == original
    assert not installer.can_rollback()


def test_repeated_install_preserves_latest_rollback(install, monkeypatch):
    installer._run(["install", "42", "0.2.0"])
    monkeypatch.setattr(installer, "VERSION", "0.2.0")
    installer._run(["install", "42", "0.10.0"])
    monkeypatch.setattr(installer, "VERSION", "0.10.0")
    installer._run(["rollback", "42"])
    assert installer._metadata(install) == "0.2.0"


def test_changed_backup_never_executes(install, monkeypatch):
    installer._run(["install", "42", "0.2.0"])
    monkeypatch.setattr(installer, "VERSION", "0.2.0")
    previous = installer.backup_path(install)
    (previous / "unexpected.lua").write_text("changed")
    monkeypatch.setattr(installer, "_verify", lambda *args: pytest.fail("Executed backup"))
    with pytest.raises(ValueError, match="changed"):
        installer._run(["rollback", "42"])
    assert installer._metadata(install) == "0.2.0"


@pytest.mark.parametrize("postflight", [False, True])
def test_verification_failure_restores_original(install, monkeypatch, postflight):
    original = delta.fingerprint(install)

    def verify(folder, version):
        if (folder == install) == postflight:
            raise RuntimeError("Failed verification")

    monkeypatch.setattr(installer, "_verify", verify)
    with pytest.raises(RuntimeError):
        installer._run(["install", "42", "0.2.0"])
    assert delta.fingerprint(install) == original


def test_running_app_blocks_update(install, monkeypatch):
    monkeypatch.setattr(installer, "_busy", lambda pid: True)
    monkeypatch.setattr(installer, "_TIMEOUT", 0)
    monkeypatch.setattr(delta, "stage", lambda *args: pytest.fail("Staged while busy"))
    with pytest.raises(TimeoutError):
        installer._run(["install", "42", "0.2.0"])


def test_process_detection(monkeypatch):
    processes = [f"{os.getpid()} /Light Work.app/Contents/MacOS/Lightwork".encode()]
    monkeypatch.setattr(installer.subprocess, "check_output", lambda *a, **kw: b"\n".join(processes))
    assert not installer._busy(42)
    for command in (b"42 unknown", b"43 /another/Lightwork", b"44 /Adobe Lightroom Classic"):
        processes.append(command)
        assert installer._busy(42)
        processes.pop()


def test_reject_unsafe_parent(install):
    install.parent.chmod(0o777)
    try:
        with pytest.raises(ValueError, match="Unsafe"):
            installer._run(["install", "42", "0.2.0"])
    finally:
        install.parent.chmod(0o700)


@pytest.mark.parametrize("changed", [False, True])
def test_prune_only_recorded_backup(install, monkeypatch, changed):
    installer._run(["install", "42", "0.2.0"])
    previous = installer.backup_path(install)
    if changed:
        (previous / "extra").write_text("keep")
    monkeypatch.setattr(installer, "VERSION", "0.2.0")
    installer._run(["install", "42", "0.3.0"])
    assert len(list(previous.parent.glob("*/older"))) == int(changed)
    assert installer._metadata(previous) == "0.2.0"


def test_invalid_version_never_downloads(install, monkeypatch):
    monkeypatch.setattr(update_download, "download", lambda *args: pytest.fail("Downloaded"))
    for version in (installer.VERSION, "0.0.9", "1.0.0/../", "1.0.00"):
        with pytest.raises(ValueError):
            installer._run(["install", "42", version])


def test_app_reopens_before_swap(install, monkeypatch):
    calls = iter([False, True])
    monkeypatch.setattr(installer, "_busy", lambda pid: next(calls))
    with pytest.raises(RuntimeError, match="reopened"):
        installer._run(["install", "42", "0.2.0"])
    assert installer._metadata(install) == installer.VERSION


@pytest.mark.parametrize("failure", ["codesign", "preflight"])
def test_verification_order(tmp_path, monkeypatch, failure):
    _folder(tmp_path, installer.VERSION)
    helper = tmp_path / "LightworkVision/LightworkVision"
    helper.parent.mkdir()
    helper.touch()
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if failure == "codesign" and command[-1] == str(helper):
            raise installer.subprocess.CalledProcessError(1, command)
        return installer.subprocess.CompletedProcess(command, 0, stdout=b'{"ok":false}')

    monkeypatch.setattr(installer.subprocess, "run", run)
    error = installer.subprocess.CalledProcessError if failure == "codesign" else ValueError
    with pytest.raises(error):
        installer._verify(tmp_path, installer.VERSION)
    assert [call[-1] for call in calls[:2]] == [str(tmp_path / installer._APP), str(helper)]
    assert all(call[:4] == ["/usr/bin/codesign", "--verify", "--deep", "--strict"]
               for call in calls[:2])
    assert calls[2:] == ([] if failure == "codesign" else [
        [str(tmp_path / installer._LAUNCHER), "--preflight"]
    ])


def test_concurrent_request_blocks_second_download(install, monkeypatch):
    def download(target, directory):
        with pytest.raises(RuntimeError, match="already running"):
            installer._run(["install", "43", target])
        return None, None

    monkeypatch.setattr(update_download, "download", download)
    installer._run(["install", "42", "0.2.0"])


def test_failed_stage_reports_failure(install, monkeypatch):
    messages = []
    monkeypatch.setattr(update_download, "record_result", messages.append)

    def fail(*args):
        raise ValueError("Invalid signature")

    monkeypatch.setattr(delta, "stage", fail)
    monkeypatch.setattr(installer, "_verify", lambda *args: pytest.fail("Executed invalid update"))
    assert installer.main(["install", "42", "0.2.0"]) == 1
    assert "Invalid signature" in messages[0]
    assert installer._metadata(install) == installer.VERSION
