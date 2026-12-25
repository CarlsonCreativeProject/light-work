"""Hold the public gate closed and check the rehearsal inventory boundaries."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from StudioBackdrop.packaging import release_inputs, verify_install
from StudioBackdrop.app import models


def test_provisioning_refuses_current_inventory_before_creating_output(tmp_path):
    target = tmp_path / "build"
    with pytest.raises(ValueError, match="redistribution"):
        release_inputs.provision(tmp_path, target)
    assert not target.exists()


def test_product_gate_requires_every_model_and_both_build_toolchains(tmp_path, monkeypatch):
    # Synthetic clearance records exercise the gate without installing anything.
    manifest = json.loads(models.COMPONENTS.read_text())
    clearance = {"cleared": True, "evidence": "fixture"}
    manifest["studio_select"]["redistribution"] = clearance
    manifest["lama"] = {**release_inputs.LAMA, "redistribution": clearance}
    for pack in manifest["packs"].values():
        for item in pack["releases"][pack["default"]]:
            item["redistribution"] = clearance
    manifest["dependencies"] = []
    monkeypatch.setattr(models, "base_build_files", lambda *args, **kwargs: ())
    monkeypatch.setattr(models, "_verified", lambda *args: True)
    manifest["packs"]["pose"]["releases"]["a7b7ac1"][0]["redistribution"] = {}
    with pytest.raises(ValueError, match="yolo11n"):
        release_inputs.verified_inputs(manifest, tmp_path)
    manifest["packs"]["pose"]["releases"]["a7b7ac1"][0]["redistribution"] = clearance
    manifest.pop("lama")
    with pytest.raises(ValueError, match="LaMa"):
        release_inputs.verified_inputs(manifest, tmp_path)
    manifest["lama"] = {**release_inputs.LAMA, "redistribution": clearance}
    with pytest.raises(ValueError, match="build lock"):
        release_inputs.verified_inputs(manifest, tmp_path)
    manifest["build"] = {release_inputs.TARGET: {"desktop": [], "vision": []}}
    with pytest.raises(ValueError, match="notices"):
        release_inputs.verified_inputs(manifest, tmp_path)


def test_source_identity_covers_the_complete_engine_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(release_inputs, "ENGINE", tmp_path)
    engine = tmp_path / "src/studio_backdrop"
    engine.mkdir(parents=True)
    source = engine / "core.py"
    source.write_text("version = 1")
    artifact = tmp_path / "source.json"
    artifact.write_text(json.dumps({
        "src/studio_backdrop/core.py": hashlib.sha256(source.read_bytes()).hexdigest(),
    }))
    release_inputs.verify_engine(artifact)
    source.write_text("version = 2")
    with pytest.raises(ValueError, match="differs"):
        release_inputs.verify_engine(artifact)
    source.write_text("version = 1")
    (engine / "extra.py").touch()
    with pytest.raises(ValueError, match="differs"):
        release_inputs.verify_engine(artifact)


def test_notice_hashes_are_verified(tmp_path):
    notice = tmp_path / "NOTICE.txt"
    notice.write_text("license")
    lock = {"notices": {notice.name: hashlib.sha256(notice.read_bytes()).hexdigest()}}
    release_inputs.verify_notices(lock, tmp_path)
    notice.write_text("changed")
    with pytest.raises(ValueError, match="invalid reviewed notice"):
        release_inputs.verify_notices(lock, tmp_path)


def test_cross_runtime_freezer_inputs_are_rejected(tmp_path):
    toc = tmp_path / "build/LightworkVision/Analysis-00.toc"
    toc.parent.mkdir(parents=True)
    desktop = tmp_path / "desktop/cv2.so"
    desktop.parent.mkdir()
    desktop.touch()
    toc.write_text(repr(([("cv2.so", str(desktop), "BINARY")],)))
    with pytest.raises(ValueError, match="Unexpected vision freezer input"):
        release_inputs.verify_freezer_sources(tmp_path, "vision", "LightworkVision")


@pytest.mark.parametrize("role,name", [("desktop", "desktop"), ("vision", "LightworkVision")])
def test_only_generated_base_library_is_allowed(tmp_path, role, name):
    toc = tmp_path / "build" / name / "Analysis-00.toc"
    toc.parent.mkdir(parents=True)
    library = toc.with_name("base_library.zip")
    library.touch()
    bridge = release_inputs.ENGINE / "src/studio_backdrop/vision_bridge.py"
    entries = [("vision_bridge", str(bridge), "PYSOURCE"),
               ("base_library.zip", str(library), "DATA")]
    toc.write_text(repr((entries,)))
    release_inputs.verify_freezer_sources(tmp_path, role, name)
    entries[1] = ("base_library.zip", str(library), "BINARY")
    toc.write_text(repr((entries,)))
    with pytest.raises(ValueError, match="Unexpected"):
        release_inputs.verify_freezer_sources(tmp_path, role, name)
    external = tmp_path / "base_library.zip"
    external.touch()
    entries[1] = ("base_library.zip", str(external), "DATA")
    toc.write_text(repr((entries,)))
    with pytest.raises(ValueError, match="Unexpected"):
        release_inputs.verify_freezer_sources(tmp_path, role, name)


def test_build_uses_distinct_interpreters_and_copies_only_reviewed_inputs(tmp_path, monkeypatch):
    # The freeze and verification subprocesses are simulated, without executing wheels.
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    engine = tmp_path / "engine"
    (engine / "models").mkdir(parents=True)
    monkeypatch.setattr(release_inputs, "ENGINE", engine)
    manifest = json.loads(models.COMPONENTS.read_text())
    manifest["build"] = {release_inputs.TARGET: {"notices": {"NOTICE.txt": "fixture"}}}
    (artifacts / "NOTICE.txt").write_text("reviewed")
    (artifacts / "private.txt").write_text("private")
    for pack in manifest["packs"].values():
        for item in pack["releases"][pack["default"]]:
            (engine / "models" / item["filename"]).touch()
    monkeypatch.setattr(models, "load_components", lambda: manifest)
    monkeypatch.setattr(release_inputs, "provision", lambda artifacts, output: (output / "install").mkdir(parents=True))
    monkeypatch.setattr(release_inputs, "verify_freezer_sources", lambda *args: None)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kwargs: calls.append((command, kwargs)))
    output = tmp_path / "build"
    release_inputs.build(artifacts, output)
    assert calls[0][0][0] == output / "desktop/bin/python"
    assert calls[1][0][-1] == output / "vision/bin/python"
    assert calls[2][0][0] == output / "desktop/bin/python"
    assert calls[2][0][-1] == "--release"
    for command, options in calls:
        assert ".venv" not in str(command)
        assert options["env"]["STUDIO_BUILD_MODE"] == "release"
        assert options["check"]
    assert (output / "install/Notices/NOTICE.txt").read_text() == "reviewed"
    assert not (output / "install/Notices/private.txt").exists()
    assert len(list((output / "install/models").iterdir())) == 4
    assert len(list((output / "install/Lightwork.lrplugin").iterdir())) == 6


def test_release_shell_fails_before_creating_output(tmp_path):
    destination = tmp_path / "release"
    result = subprocess.run(
        ["bash", "StudioBackdrop/packaging/macos.sh", destination],
        env={"PATH": "/usr/bin:/bin", "STUDIO_RELEASE_ARTIFACTS": str(tmp_path),
             "STUDIO_RELEASE_BOOTSTRAP": sys.executable},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "redistribution" in result.stderr
    assert not destination.exists()


def test_rehearsal_refuses_existing_destination(tmp_path):
    destination = tmp_path / "old installation"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("keep")
    result = subprocess.run(
        ["bash", "StudioBackdrop/packaging/macos.sh", destination],
        env={"PATH": "/usr/bin:/bin", "STUDIO_BUILD_MODE": "rehearsal"},
        capture_output=True,
    )
    assert result.returncode != 0
    assert list(destination.iterdir()) == [sentinel]
    assert sentinel.read_text() == "keep"


@pytest.mark.parametrize("forbidden", ["private-model-directory.txt", "private-developer-build", ".DS_Store"])
def test_fingerprint_rejects_private_payload(tmp_path, forbidden):
    (tmp_path / forbidden).touch()
    with pytest.raises(ValueError, match="Forbidden file"):
        verify_install.fingerprint(tmp_path)


def test_fingerprint_records_relative_links_and_rejects_escapes(tmp_path):
    root = tmp_path / "payload"
    root.mkdir()
    inside = root / "model"
    inside.write_bytes(b"offline")
    (root / "alias").symlink_to("model")
    entries = verify_install.fingerprint(root)
    assert entries["model"]["sha256"] == hashlib.sha256(b"offline").hexdigest()
    assert entries["alias"]["link"] == "model"
    (root / "outside").symlink_to("..")
    with pytest.raises(ValueError, match="External link"):
        verify_install.fingerprint(root)


def test_wheels_are_provisioned_offline_with_hashes(tmp_path, monkeypatch):
    calls = []

    def record(command, **options):
        calls.append(command)
        if "venv" in command:
            Path(command[-1]).mkdir()

    monkeypatch.setattr(subprocess, "run", record)
    destination = tmp_path / "venv"
    wheels = {"pip-1-py3-none-any.whl": "a" * 64, "dependency-1-py3-none-any.whl": "b" * 64}
    release_inputs.install_wheels("python", tmp_path, wheels, destination, {})
    assert "--without-pip" in calls[0]
    assert {"--no-index", "--no-deps", "--only-binary=:all:", "--require-hashes"} <= set(calls[1])
    assert calls[2][-1] == "check"
    assert (destination / "requirements.lock").read_text().splitlines() == [
        f"{(tmp_path / filename).as_uri()} --hash=sha256:{digest}"
        for filename, digest in wheels.items()
    ]
