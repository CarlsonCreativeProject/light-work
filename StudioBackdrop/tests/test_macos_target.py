"""Check the release deployment floor against arm64 load commands and Info.plist."""

import plistlib

import pytest

from StudioBackdrop.packaging import verify_install
from StudioBackdrop.packaging.verify_install import verify_macos_target, verify_release_minimum


BUILD = "Load command 9\n      cmd LC_BUILD_VERSION\n platform 1\n    minos 15.0\n      sdk 27.2\n"
LEGACY = "Load command 7\n      cmd LC_VERSION_MIN_MACOSX\n  version 10.9\n      sdk 15.0\n"


@pytest.mark.parametrize("commands", [
    BUILD, BUILD.replace("15.0", "15.0.0"), BUILD.replace("platform 1", "platform MACOS"),
    LEGACY,
])
def test_accept_supported_macos_minimum(commands):
    verify_macos_target("library", commands)


@pytest.mark.parametrize("commands", [
    "", BUILD + LEGACY, BUILD.replace("15.0", "15.0.1"), BUILD.replace("15.0", "26.0"),
    BUILD.replace("15.0", "unknown"), BUILD.replace("platform 1", "platform 2"),
    BUILD.replace("platform 1", ""), BUILD.replace("minos 15.0", ""),
    LEGACY.replace("MACOSX", "IPHONEOS"), LEGACY.replace("10.9", "15.1"),
])
def test_reject_unsupported_or_missing_target(commands):
    with pytest.raises(ValueError, match="library"):
        verify_macos_target("library", commands)


@pytest.mark.parametrize("info", [{}, {"LSMinimumSystemVersion": "26.0"},
                                  {"LSMinimumSystemVersion": 15}])
def test_invalid_release_plist(tmp_path, info):
    contents = tmp_path / "Contents"
    contents.mkdir()
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    with pytest.raises(ValueError, match="LSMinimumSystemVersion"):
        verify_release_minimum(tmp_path)


def test_release_plist(tmp_path):
    contents = tmp_path / "Contents"
    contents.mkdir()
    (contents / "Info.plist").write_bytes(plistlib.dumps({"LSMinimumSystemVersion": "15.0"}))
    verify_release_minimum(tmp_path)


def test_missing_mlx_library(tmp_path):
    with pytest.raises(ValueError, match="Missing MLX Metal"):
        verify_install.verify_mlx_metal(tmp_path)


@pytest.mark.parametrize("data", [
    b"MTLB", b"air64_v27-apple-macosx15.0.0", b"MTLBair64-apple-ios15.0.0",
    b"MTLBair64_v27-apple-macosx15.0.0\0air64_v27-apple-macosx27.0.0",
    b"MTLBair64_v27-apple-macosx15.0.1",
])
def test_invalid_metal_target(tmp_path, data):
    library = tmp_path / "Contents/Resources/mlx/lib/mlx.metallib"
    library.parent.mkdir(parents=True)
    library.write_bytes(data)
    with pytest.raises(ValueError, match="mlx.metallib"):
        verify_install.verify_mlx_metal(tmp_path)


def test_supported_metal_target(tmp_path):
    library = tmp_path / "Contents/Resources/mlx/lib/mlx.metallib"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"MTLBair64_v27-apple-macosx15.0.0")
    verify_install.verify_mlx_metal(tmp_path)


def test_only_release_enforces_native_target(monkeypatch):
    monkeypatch.setattr(verify_install.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(verify_install.subprocess, "check_output",
                        lambda *args, **kwargs: BUILD.replace("15.0", "27.0"))
    verify_install.verify_native("library")
    with pytest.raises(ValueError, match="27.0"):
        verify_install.verify_native("library", release=True)
