"""Hold the public gate closed and check the rehearsal inventory boundaries."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from StudioBackdrop.packaging import check_codecs, release_inputs, verify_install
from StudioBackdrop.app import models


def test_desktop_manifest_uses_system_heic_and_retains_avif():
    manifest = json.loads(models.COMPONENTS.read_text())
    assert "AVIF" in manifest["encoders"]
    assert manifest["encoders"]["HEIC"] == ["macOS ImageIO"]
    for providers in manifest["encoders"].values():
        for provider in providers:
            check_codecs.check_codec_name(provider)
    for item in manifest["dependencies"]:
        check_codecs.check_codec_name(item["name"])
    requirements = models.COMPONENTS.parents[1] / "requirements-desktop.txt"
    for line in requirements.read_text().splitlines():
        check_codecs.check_codec_name(line.partition("==")[0])


@pytest.mark.parametrize("name", [
    "Light Work.app/Contents/Frameworks/pillow_heif/_pillow_heif.so",
    "Light Work.app/Contents/Frameworks/libheif.1.dylib",
    "LightworkVision/_internal/libde265.0.dylib",
    "LightworkVision/_internal/libx265.217.dylib",
    "LightworkVision/_internal/imagecodecs/_heif.so",
    "Light Work.app/Contents/Frameworks/PySide6/Qt/plugins/imageformats/libqmacheif.dylib",
    "Light Work.app/Contents/Frameworks/PySide6/Qt/plugins/imageformats/libqheif.dylib",
    "Light Work.app/Contents/Frameworks/PySide6/Qt/plugins/imageformats/libqmacheic.dylib",
])
def test_reject_stale_codec_in_either_bundle(tmp_path, name):
    avif = tmp_path / "Light Work.app/Contents/Frameworks/libavif.dylib"
    avif.parent.mkdir(parents=True)
    avif.touch()
    check_codecs.check_payload(tmp_path)
    stale = tmp_path / name
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.touch()
    with pytest.raises(ValueError, match="Forbidden codec"):
        check_codecs.check_payload(tmp_path)


@pytest.mark.parametrize("name", [
    "Light Work.app/Contents/Frameworks/libavcodec.63.1.102.dylib",
    "LightworkVision/_internal/libavformat.63.dylib",
])
def test_reject_ffmpeg_files_and_native_dependencies(tmp_path, name):
    library = tmp_path / name
    library.parent.mkdir(parents=True)
    library.touch()
    with pytest.raises(ValueError, match="still-image-only OpenCV"):
        check_codecs.check_payload(tmp_path)
    with pytest.raises(ValueError, match="still-image-only OpenCV"):
        check_codecs.check_codec_name(f"@rpath/{library.name}")


@pytest.fixture
def uncleared_manifest():
    manifest = json.loads(models.COMPONENTS.read_text())
    manifest["core"]["redistribution"] = {}
    return manifest


def test_provisioning_refuses_uncleared_inventory_before_creating_output(
    tmp_path, monkeypatch, uncleared_manifest
):
    monkeypatch.setattr(models, "load_components", lambda: uncleared_manifest)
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
    manifest.pop("build", None)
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


def test_release_shell_fails_before_creating_output(tmp_path, uncleared_manifest):
    # The isolated bootstrap reads its own manifest beside the copied scripts.
    studio = tmp_path / "StudioBackdrop"
    for name in ("packaging/macos.sh", "packaging/release_inputs.py",
                 "app/models.py", "app/version.py", "app/general_remove.py"):
        target = studio / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(release_inputs.STUDIO / name, target)
    (studio / "packaging/components.json").write_text(json.dumps(uncleared_manifest))
    destination = tmp_path / "release"
    result = subprocess.run(
        ["bash", "StudioBackdrop/packaging/macos.sh", destination],
        cwd=tmp_path,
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
        cwd=release_inputs.STUDIO.parent,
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


@pytest.mark.parametrize("bundle", ["Light Work.app/Contents/Resources", "LightworkVision/_internal"])
def test_fingerprint_rejects_local_wheel_metadata(tmp_path, bundle):
    metadata = tmp_path / bundle / "numpy-2.5.5.dist-info/direct_url.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps({"url": (tmp_path / "wheel.whl").as_uri()}))
    assert metadata.relative_to(tmp_path).as_posix() in verify_install.fingerprint(tmp_path)
    with pytest.raises(ValueError, match="Forbidden file: .*direct_url.json"):
        verify_install.fingerprint(tmp_path, release=True)


def test_wheels_are_provisioned_offline_with_hashes(tmp_path, monkeypatch):
    calls = []

    def record(command, **options):
        calls.append(command)
        if "venv" in command:
            Path(command[-1]).mkdir()
        if "--find-links" in command:
            links = command[command.index("--find-links") + 1]
            assert links != tmp_path
            assert {path.name for path in links.iterdir()} == set(wheels)
            assert command[5] == links / pip.name
            for path in links.iterdir():
                assert not path.is_symlink()
                assert path.read_bytes() == (tmp_path / path.name).read_bytes()

    monkeypatch.setattr(subprocess, "run", record)
    destination = tmp_path / "venv"
    pip = tmp_path / "pip-1-py3-none-any.whl"
    pip.write_bytes(b"fixture")
    digest = hashlib.sha256(pip.read_bytes()).hexdigest()
    locked = tmp_path / "opencv_contrib_python-1+local.3-cp312-cp312-macosx_15_0_arm64.whl"
    locked.write_bytes(b"locked")
    sibling = tmp_path / locked.name.replace("macosx_15", "macosx_27")
    sibling.write_bytes(b"unpinned")
    locked_digest = hashlib.sha256(locked.read_bytes()).hexdigest()
    wheels = {pip.name: digest, locked.name: locked_digest}
    release_inputs.install_wheels("python", tmp_path, wheels, destination, {})
    assert "--without-pip" in calls[0]
    assert {"--no-index", "--no-deps", "--only-binary=:all:", "--require-hashes"} <= set(calls[1])
    assert not calls[1][calls[1].index("--find-links") + 1].exists()
    assert calls[2][-1] == "check"
    assert (destination / "requirements.lock").read_text().splitlines() == [
        f"pip==1 --hash=sha256:{digest}",
        f"opencv_contrib_python==1+local.3 --hash=sha256:{locked_digest}",
    ]
    assert sibling.read_bytes() == b"unpinned"
    pip.write_bytes(b"changed")
    with pytest.raises(ValueError, match="bootstrap pip wheel SHA-256"):
        release_inputs.install_wheels("python", tmp_path, wheels, tmp_path / "second", {})
    assert len(calls) == 4


@pytest.mark.parametrize("unsafe", ["symlink", "traversal"])
def test_wheel_staging_rejects_escapes(tmp_path, monkeypatch, unsafe):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    outside = tmp_path / "pip-1-py3-none-any.whl"
    outside.write_bytes(b"fixture")
    name = outside.name
    if unsafe == "symlink":
        (artifacts / name).symlink_to(outside)
    else:
        name = "../" + name
    destination = tmp_path / "venv"
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: destination.mkdir())
    with pytest.raises(ValueError, match="filename|regular wheel"):
        release_inputs.install_wheels(
            "python", artifacts, {name: hashlib.sha256(outside.read_bytes()).hexdigest()},
            destination, {},
        )
    if destination.exists():
        assert list(destination.iterdir()) == [destination / "requirements.lock"]
