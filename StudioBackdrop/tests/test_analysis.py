import json
import subprocess
import sys
from pathlib import Path

import cv2 as cv
import imagecodecs
import numpy as np
import pytest
from studio_backdrop import image_io
from StudioBackdrop.app import studio_select

from StudioBackdrop.app.worker import render
from test_worker import make_job, rotated_scene  # noqa: F401


@pytest.mark.parametrize("quality", ["Fast", "Balanced", "Maximum"])
def test_crossing(tmp_path, monkeypatch, quality):
    from StudioBackdrop.app.analysis import analyze
    from StudioBackdrop.app.views import review_points

    rgb = np.full((96, 144, 3), 6500, np.uint16)
    rgb[:, :88] = 36000
    hand = np.zeros(rgb.shape[:2], dtype=np.uint8)
    hand[36:63, 62:100] = 1
    for y in (34, 41, 48, 55):
        hand[y:y + 4, 98:111] = 1
    rgb[hand > 0] = [55800, 42500, 34300]
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("srgb"))
    job.update(backdrop_box=[0, 0, 87, 95], floor_start=0.72, quality=quality)

    # Pin the primary prediction to the labeled hand and leave every downstream
    # operation live. Exclude the optional devices and model files explicitly.
    def labeled_matte(proxy, key, metrics):
        calls.append(key)
        return hand.astype(np.float32)

    calls = []
    monkeypatch.setattr(studio_select, "infer", labeled_matte)
    observed = analyze(job, quality)
    result = render(job, tmp_path / "attempt")
    diagnostics = json.loads(Path(result["diagnostics"]).read_text())
    metadata = diagnostics["analysis"]
    crossing_box_checked = any(
        issue["kind"] == "backdrop_crossing"
        and issue["box"][0] <= 87 < issue["box"][2]
        and issue["checked"]
        for issue in metadata["issues"]
    )
    warnings = metadata["fallbacks"]
    checks_complete = metadata["checks_complete"]
    source_shape = rgb.shape[:2]
    output_shapes = [
        field.shape for field in observed["masks"].values()
    ] + [
        image_io.read(result["master"]).rgb.shape[:2],
        image_io.mask(result["alpha"], source_shape).shape,
    ]
    assert all(shape == source_shape for shape in output_shapes)
    assert crossing_box_checked and "fallback" in warnings and not checks_complete
    assert len(review_points(diagnostics)) >= 1
    assert metadata == {key: value for key, value in observed.items() if key != "masks"}
    for issue in metadata["issues"]:
        if issue["kind"] == "backdrop_crossing":
            assert set(issue["measurements"]) == (
                {"native"}
            )
    assert all(
        field.dtype == np.float32 and field.min() >= 0 and field.max() <= 1
        for field in observed["masks"].values()
    )
    assert np.allclose(image_io.mask(result["alpha"], source_shape), observed["masks"]["subject"], atol=1 / 65535)
    assert any("limited" in warning.casefold() for warning in result["warnings"])
    assert len(calls) == 1
    assert calls[0] == studio_select.identity()
    assert metadata["quality"] == studio_select.NAME
    np.testing.assert_array_equal(observed["masks"]["subject"], hand)


def test_manual_matte_preserves_subject_and_exposes_analysis(tmp_path, rotated_scene):
    rgb, subject, shadow = rotated_scene
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    path = tmp_path / "foreground.png"
    cv.imencode(".png", subject.astype(np.uint8) * 255)[1].tofile(path)
    job.update(foreground_mask=str(path), backdrop_box=[0, 0, 269, 219], floor_start=0.7)
    result = render(job, tmp_path / "attempt")
    assert result["analysis"]["quality"] == "Manual"
    assert result["analysis"]["checks_complete"]
    assert np.array_equal(image_io.read(result["master"]).rgb[subject], rgb[subject])


def test_large_matte_reused_by_fresh_worker(tmp_path, monkeypatch):
    from StudioBackdrop.app.analysis import RenderAnalysis
    from StudioBackdrop.app.recovery import release_input

    size = (4500, 4100)  # Two float32 masks occupy over 128 MiB.
    rgb = np.zeros((48, 48, 3), dtype=np.uint16)
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("srgb"))
    analysis = RenderAnalysis(job, "Balanced")
    proxy = np.broadcast_to(np.float32(0), (*size, 3))

    def matte(proxy, key, metrics):
        metrics["_uncertainty"] = np.broadcast_to(np.float32(0.5), size)
        alpha = np.full(size, .25, np.float32)
        alpha[0, 0] = 1
        return alpha

    monkeypatch.setattr(studio_select, "infer", matte)
    analysis.matte(proxy, analysis.config, None, {"warnings": []})
    worker = """
import json
import sys
import numpy as np
from StudioBackdrop.app import studio_select
from StudioBackdrop.app.analysis import RenderAnalysis

def fail(*args):
    raise AssertionError("Repeated inference for cached source")

studio_select.infer = fail
analysis = RenderAnalysis(json.loads(sys.argv[1]), "Balanced")
size = (4500, 4100)
proxy = np.broadcast_to(np.float32(0), (*size, 3))
metrics = {"warnings": []}
alpha = analysis.matte(proxy, analysis.config, None, metrics)
assert alpha.shape == size and alpha[-1, -1] == 0.25
assert metrics["_uncertainty"][-1, -1] == 0.5
"""
    subprocess.run([sys.executable, "-c", worker, json.dumps(job)], check=True)
    rendition = Path(job["input"])
    release_input(rendition.parent.parent, job["index"])
    assert not rendition.with_suffix(".analysis").exists()


@pytest.mark.parametrize("landmarks", [[], [[20, 10]], [[89, 44]]])
def test_crossing_with_no_usable_local_evidence_stays_unresolved(tmp_path, landmarks):
    from StudioBackdrop.app.analysis import RenderAnalysis

    rgb = np.full((96, 144, 3), 36000, np.uint16)
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("srgb"))
    analysis = RenderAnalysis(job, "Balanced")
    paper = np.zeros(rgb.shape[:2], bool)
    paper[:, :88] = True
    alpha = np.zeros(rgb.shape[:2], np.float32)
    alpha[36:63, 62:110] = 1
    metrics = {
        "mediapipe": {"hands": 4, "located": len(landmarks)},
        "hand_landmark_centers": landmarks,
        "warnings": [],
    }
    analysis.inspect(rgb.astype(np.float32) / 65535, alpha, paper, None, metrics)
    assert metrics["analysis"]["issues"]
    assert all(not issue["checked"] and not issue["resolved"] for issue in metrics["analysis"]["issues"])
    assert not metrics["analysis"]["checks_complete"]
    assert any("crossing" in warning.casefold() for warning in metrics["warnings"])
