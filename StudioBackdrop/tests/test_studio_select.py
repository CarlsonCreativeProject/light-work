"""Regression checks for the single automatic provider and cache boundary."""
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from StudioBackdrop.app import analysis, preflight, studio_select


@pytest.mark.parametrize("failure", [None, "missing", "refused"])
def test_frozen_mac_detector_requires_network_denial(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(studio_select.sys, "platform", "darwin")
    monkeypatch.setattr(studio_select.sys, "frozen", True, raising=False)
    monkeypatch.setattr(preflight, "frozen_installation", lambda: tmp_path)
    root, command = studio_select.resources()
    helper = tmp_path / "LightworkVision/LightworkVision"
    assert command == (helper,)
    calls = []

    def launch(args, **kwargs):
        calls.append(args)
        if failure == "missing":
            raise FileNotFoundError("sandbox-exec")
        return SimpleNamespace(
            stdout=BytesIO(b"" if failure else b'"1.4.0"\n'),
            poll=lambda: 71 if failure else 0,
        )

    monkeypatch.setattr(studio_select.subprocess, "Popen", launch)
    if failure:
        with pytest.raises(RuntimeError, match="network access blocked"):
            studio_select.Detector(root, command, tmp_path)
    else:
        detector = studio_select.Detector(root, command, tmp_path)
        assert detector.version == "1.4.0"
        detector.close()
    assert calls == [[
        "/usr/bin/sandbox-exec", "-p",
        '(version 1)\n(allow default)\n(deny network*)\n'
        '(deny mach-lookup (global-name "com.apple.nsurlsessiond"))\n'
        '(deny mach-lookup (global-name "com.apple.nsurlsessiond.privileged"))\n',
        helper, tmp_path / "models",
    ]]


def test_frozen_detector_identity_checks_helper_only(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_select.sys, "platform", "darwin")
    monkeypatch.setattr(studio_select.sys, "frozen", True, raising=False)
    monkeypatch.setattr(preflight, "frozen_installation", lambda: tmp_path)
    monkeypatch.setattr(studio_select, "assets", lambda root, manifest: {})
    helper = tmp_path / "LightworkVision/LightworkVision"
    with pytest.raises(ValueError, match="detector unavailable"):
        studio_select.identity()
    helper.parent.mkdir()
    helper.write_bytes(b"detector")
    _, identity = studio_select.identity()
    assert dict(identity) == {helper.name: sha256(b"detector").hexdigest()}


def test_selector_cache_namespace_and_override(tmp_path, monkeypatch):
    monkeypatch.setattr(studio_select.sys, "platform", "darwin")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("STUDIO_SELECT_CACHE", raising=False)
    parent = tmp_path / "Library" / "Caches"
    assert studio_select.cache_locations() == (parent / "Lightwork/v011", parent / "StudioBackdrop/v011")
    monkeypatch.setenv("STUDIO_SELECT_CACHE", str(tmp_path / "override"))
    assert studio_select.cache_locations() == (tmp_path / "override/v011", None)


def test_matte_preserves_steps_and_ignores_study_flags(monkeypatch):
    expected = np.arange(1024, dtype=np.uint16).reshape(32, 32) * 64
    expected[-1, -1] = 65535
    key = studio_select.VERSION, ((studio_select.PORTRAIT, "model"), (studio_select.POSE, "pose"))

    class Fake:
        def __init__(self, identity):
            self.key = identity

        def select(self, rgb, stats, metrics):
            assert rgb.dtype == np.uint8 and rgb.flags.c_contiguous
            assert tuple(rgb[0, 0]) == (0, 128, 255)
            return expected

    monkeypatch.setattr(studio_select, "_worker", None)
    monkeypatch.setattr(studio_select, "Selector", Fake)
    monkeypatch.setenv("STUDIO_SELECT_HANDS", "0")
    rgb = np.broadcast_to(np.float32([-1, .5, 2]), (32, 32, 3))
    for warm in (False, True):
        metrics = {}
        mask = studio_select.infer(rgb, key, metrics)
        assert metrics["studio_select"]["warm"] is warm
        assert mask.dtype == np.float32
        np.testing.assert_array_equal(np.rint(mask * 65535), expected)
    expected.fill(65535)
    with pytest.raises(ValueError, match="invalid or empty"):
        studio_select.infer(rgb, key, {})
    with pytest.raises(ValueError, match="finite RGB"):
        studio_select.infer(np.full_like(rgb, np.nan), key, {})


def test_unavailable_detector_no_legacy_or_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDIO_VISION_PYTHON", str(tmp_path / "missing"))
    session = analysis.RenderAnalysis({"input": str(tmp_path / "test.tif")})
    monkeypatch.setattr(analysis.matting, "matte", lambda *args: pytest.fail("legacy inference"))
    with pytest.raises(ValueError, match="detector unavailable"):
        session.matte(np.ones((64, 64, 3)), session.config, None, {"warnings": []})


def test_incomplete_detection_retries_and_complete_mask_caches(tmp_path, monkeypatch):
    photo = tmp_path / "input/0.tif"
    photo.parent.mkdir()
    job = dict(input=str(photo), index=0, session_id=tmp_path.name, sha256="rendition")
    proxy = np.zeros((32, 32, 3), np.float32)
    prior = np.linspace(0, 1, 1024, dtype="f").reshape(32, 32)
    calls = []
    def select(rgb, key, evidence):
        calls.append(key)
        evidence["studio_select"] = {"incomplete": len(calls) == 1}
        return prior
    monkeypatch.setattr(studio_select, "infer", select)
    monkeypatch.setattr(studio_select, "identity", lambda: ("provider", "v011"))
    for cached in (False, False, True):
        a = analysis.RenderAnalysis(job)
        metrics = {"warnings": []}
        np.testing.assert_array_equal(a.matte(proxy, a.config, None, metrics), prior)
        assert bool(metrics["studio_select"].get("cache_hit")) == cached
    assert len(calls) == 2
    monkeypatch.setattr(studio_select, "identity", lambda: ("provider", "changed"))
    a.matte(proxy, a.config, None, {"warnings": []})
    assert len(calls) == 3


def test_no_portrait_allows_retouch_and_flags_incomplete(monkeypatch):
    key = studio_select.VERSION, ((studio_select.PORTRAIT, "model"), (studio_select.POSE, "pose"))

    class Empty:
        def __init__(self, identity):
            self.key = identity

        def select(self, rgb, stats, metrics):
            return np.zeros(rgb.shape[:2], np.uint16)

    monkeypatch.setattr(studio_select, "_worker", None)
    monkeypatch.setattr(studio_select, "Selector", Empty)
    metrics = {}
    mask = studio_select.infer(np.zeros((48, 56, 3)), key, metrics)
    assert not mask.any()
    assert metrics["studio_select"]["incomplete"]
    assert metrics["studio_select"]["no_subject"]
    assert "No subject" in metrics["warnings"][0]
