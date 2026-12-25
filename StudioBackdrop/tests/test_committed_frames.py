"""Enter promotes the rendered composition into the coordinate space for further edits."""

import numpy as np
import pytest
import tifffile

from StudioBackdrop.app import worker
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.quick_render import render_revision
from StudioBackdrop.tests.test_quick_render import _fixture
from StudioBackdrop.tests.test_worker import rotated_scene  # noqa: F401


def test_first_commit_bakes_pixels_and_matte_without_analysis(tmp_path, rotated_scene, monkeypatch):
    job = _fixture(tmp_path, rotated_scene)
    initial = render_revision(job, tmp_path / "initial", None)
    settings = {"left": 34, "top": 19, "angle": 5, "extension_version": 2}
    committed = {**job, "revision": 2, "frame_settings": {},
                 "committed_frames": [{"settings": settings, "edit_count": 0}]}
    source = tifffile.imread(initial["master"])
    alpha = tifffile.imread(initial["alpha"])
    frame = Frame.from_settings(settings, source.shape)
    expected_pixels = frame.render(source, alpha)
    expected_alpha = frame.matte(alpha)

    def unexpected(*args, **kwargs):
        pytest.fail("Enter reran scene analysis")

    monkeypatch.setattr(worker.pipeline, "process", unexpected)
    baked = render_revision(committed, tmp_path / "commit", None, initial)
    assert baked["exportable"]
    assert "frame" not in baked and "source_master" not in baked
    assert (baked["input"], baked["sha256"]) == (job["input"], job["sha256"])
    np.testing.assert_array_equal(tifffile.imread(baked["master"]), expected_pixels)
    np.testing.assert_array_equal(tifffile.imread(baked["alpha"]), expected_alpha)
    original = tifffile.imread(initial["local_base"]["original"])
    expected_original = frame.render(original, np.zeros_like(alpha))
    valid = tifffile.imread(baked["local_base"]["original_coverage"]) == 65535
    np.testing.assert_allclose(tifffile.imread(baked["local_base"]["original"])[valid],
                               expected_original[valid], atol=1, rtol=0)


def test_followup_edits_use_committed_coordinates_and_replay_after_second_crop(tmp_path, rotated_scene):
    job = _fixture(tmp_path, rotated_scene)
    start = render_revision(job, tmp_path / "initial", None)
    lasso = {"kind": "lasso", "combine": "add",
             "points": [[5, 40], [22, 40], [22, 66], [5, 66]]}
    before_job = {**job, "revision": 2, "edit_stack": [lasso]}
    before = render_revision(before_job, tmp_path / "before-crop", None, start)
    settings = {"left": 46, "extension_version": 2}
    record = {"settings": settings, "edit_count": 1}
    first_job = {**before_job, "revision": 3, "frame_settings": {}, "committed_frames": [record]}
    first = render_revision(first_job, tmp_path / "first", None, before)
    initial_alpha = tifffile.imread(before["alpha"])
    first_alpha = tifffile.imread(first["alpha"])
    np.testing.assert_array_equal(first_alpha[:, 46:], initial_alpha)
    assert not first_alpha[:, :46].any()
    add_margin = {**lasso, "points": [[7, 71], [32, 71], [32, 105], [7, 105]]}
    paint_job = {**first_job, "revision": 4, "edit_stack": [lasso, add_margin]}
    painted = render_revision(paint_job, tmp_path / "paint-margin", None, first)
    assert tifffile.imread(painted["alpha"])[82, 20] == 65535

    next_record = {"settings": {"left": -6, "right": 20, "angle": -8}, "edit_count": 2}
    second_job = {**paint_job, "revision": 5, "committed_frames": [record, next_record]}
    warm = render_revision(second_job, tmp_path / "second-warm", None, painted)
    cold = render_revision(second_job, tmp_path / "second-cold", None)
    for key in ("master", "alpha"):
        np.testing.assert_array_equal(tifffile.imread(warm[key]), tifffile.imread(cold[key]))
    for key in ("original", "plate", "original_coverage"):
        np.testing.assert_array_equal(tifffile.imread(warm["local_base"][key]),
                                      tifffile.imread(cold["local_base"][key]))
    assert tifffile.imread(warm["master"]).shape == (220, 330, 3)


def test_commit_of_preview_keeps_the_rendered_frame_exactly(tmp_path, rotated_scene, monkeypatch):
    job = _fixture(tmp_path, rotated_scene)
    settings = {"left": 35, "angle": 6, "extension_version": 2}
    pre = render_revision(job, tmp_path / "initial", None)
    brush = {"kind": "eraser", "strokes": [{"points": [[62, 122]], "radius": 15,
                                          "softness": 0, "strength": 100}]}
    preview_job = {**job, "revision": 2, "edit_stack": [brush], "frame_settings": settings}
    preview = render_revision(preview_job, tmp_path / "preview", None, pre)
    committed_job = {**preview_job, "revision": 3, "frame_settings": {}, "committed_frames": [
        {"settings": settings, "edit_count": 1, "use_rendered_frame": True},
    ]}
    cold = render_revision(committed_job, tmp_path / "second", None)
    # A checkpoint from the previous app version has only its original base signature.
    preview.pop("render_input_signature")

    def unexpected(*args, **kwargs):
        pytest.fail("Enter reran scene analysis for a cached preview")

    monkeypatch.setattr(worker.pipeline, "process", unexpected)
    warm = render_revision(committed_job, tmp_path / "first", None, preview)
    assert warm["approved_master_sha256"] == preview["approved_master_sha256"]
    for key in ("master", "alpha"):
        np.testing.assert_array_equal(tifffile.imread(warm[key]), tifffile.imread(cold[key]))


def test_eraser_after_commit_restores_aligned_original_pixels(tmp_path, rotated_scene):
    job = _fixture(tmp_path, rotated_scene)
    committed_job = {**job, "revision": 2, "committed_frames": [
        {"settings": {"left": 57, "angle": 9}, "edit_count": 0},
    ]}
    start = render_revision(committed_job, tmp_path / "committed", None)
    original = tifffile.imread(start["local_base"]["original"])
    coverage = tifffile.imread(start["local_base"]["original_coverage"])
    pixels = tifffile.imread(start["master"])
    diff = np.max(np.abs(original.astype(np.int32) - pixels), axis=-1)
    diff[coverage == 0] = 0
    y, x = np.unravel_index(diff.argmax(), diff.shape)
    assert diff[y, x] > 100
    smooth = {"kind": "smooth_background", "smooth_algorithm": 3, "strokes": [
        {"points": [[41, 165]], "radius": 35, "softness": 30, "strength": 100},
    ]}
    paint_job = {**committed_job, "revision": 3, "edit_stack": [smooth]}
    painted = render_revision(paint_job, tmp_path / "smoothed", None, start)
    painted_pixels = tifffile.imread(painted["master"])
    modified = np.any(painted_pixels != pixels, axis=2) & (coverage == 0)
    changed = np.argwhere(modified)
    assert changed.size
    gy, gx = changed[len(changed) // 2]
    eraser = {"kind": "eraser", "eraser_frame": None,
              "strokes": [{"points": [[float(px), float(py)]], "radius": 11,
                           "softness": 0, "strength": 100} for px, py in [(x, y), (gx, gy)]]}
    after = render_revision({**committed_job, "revision": 4, "edit_stack": [smooth, eraser]},
                            tmp_path / "erased", None, painted)
    restored = tifffile.imread(after["master"])
    np.testing.assert_array_equal(restored[y, x], original[y, x])
    np.testing.assert_array_equal(restored[coverage == 0], painted_pixels[coverage == 0])


def test_later_framing_preserves_baked_anatomy_warning_and_post_commit_stroke(tmp_path, rotated_scene):
    job = _fixture(tmp_path, rotated_scene)
    warning = worker.FRAME_CLIP_WARNING
    original = render_revision(job, tmp_path / "initial", None)
    clip = {"left": -125}
    live = render_revision({**job, "revision": 2, "frame_settings": clip},
                           tmp_path / "live-clip", None, original)
    assert warning in live["warnings"]
    reset = render_revision({**job, "revision": 3, "frame_settings": {}},
                            tmp_path / "live-reset", None, live)
    assert warning not in reset["warnings"]

    committed_job = {**job, "revision": 4, "committed_frames": [
        {"settings": clip, "edit_count": 0},
    ]}
    baked = render_revision(committed_job, tmp_path / "baked", None, original)
    assert warning in baked["warnings"]
    stroke = {"kind": "lasso", "combine": "add",
              "points": [[30, 45], [49, 45], [49, 68], [30, 68]]}
    retouch_job = {**committed_job, "revision": 5, "edit_stack": [stroke]}
    retouched = render_revision(retouch_job, tmp_path / "retouched", None, baked)
    settings = {"top": 20, "right": 10}
    framed_job = {**retouch_job, "revision": 6, "frame_settings": settings}
    framed = render_revision(framed_job, tmp_path / "new-live", None, retouched)
    assert framed["warnings"].count(warning) == 1
    np.testing.assert_array_equal(tifffile.imread(framed["source_alpha"]),
                                  tifffile.imread(retouched["alpha"]))
    returned_job = {**retouch_job, "revision": 7, "frame_settings": {}}
    returned = render_revision(returned_job, tmp_path / "back-to-baked", None, framed)
    assert returned["warnings"].count(warning) == 1
    np.testing.assert_array_equal(tifffile.imread(returned["master"]),
                                  tifffile.imread(retouched["master"]))
