"""Local revisions reuse analysis and publish review pixels before full assembly."""

from pathlib import Path
import hashlib
import json

import cv2 as cv
import numpy as np
import pytest
import tifffile
from studio_backdrop import image_io

from StudioBackdrop.app import quick_render, refine, worker
from StudioBackdrop.app.history import update_job
from StudioBackdrop.tests.test_quick_render import _fixture
from StudioBackdrop.tests.test_worker import rotated_scene  # noqa: F401


@pytest.mark.parametrize("tool", ["lasso", "polygonal_lasso"])
def test_lasso_keeps_fit_on_the_canonical_preview_until_commit(tmp_path, rotated_scene, tool):
    job = _fixture(tmp_path, rotated_scene)
    base = quick_render.render_revision(job, tmp_path / "base", None)
    edit = {"kind": tool, "combine": "subtract", "lasso_version": 2,
            "points": [[117, 85], [150, 88], [135, 113]]}
    previews = []
    result = quick_render.render_revision(
        {**job, "mask_edits": [edit], "revision": 2}, tmp_path / "next", None,
        base, preview_callback=previews.append,
    )
    assert not previews
    assert Path(result["local_preview"]["preview"]).is_file()
    assert np.any(tifffile.imread(result["alpha"]) != tifffile.imread(base["alpha"]))


def test_polygonal_replace_replays_with_the_same_coverage_after_saving(tmp_path, rotated_scene):
    job = _fixture(tmp_path, rotated_scene)
    base = quick_render.render_revision(job, tmp_path / "base", None)
    prior = tifffile.imread(base["alpha"])
    edit = {
        "kind": "polygonal_lasso", "combine": "replace", "lasso_version": 3,
        "antialias": True, "feather": 0,
        "points": [[120.3, 52.4], [132.9, 54.2], [132.1, 71.2], [118.3, 73.4]],
    }
    revision = update_job({**job, "revision": 2}, [edit])
    committed = quick_render.render_revision(revision, tmp_path / "committed", None, base)
    matte = tifffile.imread(committed["alpha"])
    assert np.any(matte > prior) and np.all(matte >= prior)

    restored_job = json.loads(json.dumps(revision))
    replayed = quick_render.render_revision(restored_job, tmp_path / "replayed", None)
    np.testing.assert_array_equal(tifffile.imread(replayed["alpha"]), matte)
    np.testing.assert_array_equal(tifffile.imread(replayed["master"]), tifffile.imread(committed["master"]))


@pytest.mark.parametrize("shared_cache_exists", [False, True])
def test_editing_recovered_shared_preview_uses_its_own_cached_rgb_and_matte(
    tmp_path, rotated_scene, monkeypatch, shared_cache_exists,
):
    job = {**_fixture(tmp_path, rotated_scene), "original_only": True}
    base = quick_render.render_revision(job, tmp_path / "base", None)
    edit = {"kind": "polygonal_lasso", "combine": "add", "lasso_version": 2,
            "points": [[118.1, 52], [135.8, 53], [135.2, 70], [117.8, 71]]}
    first = quick_render.render_revision(update_job({**job, "revision": 2}, [edit]),
                                        tmp_path / "first", None, base)
    thumb = first["local_base"]["pyramid"]["1024"]
    local = first["local_preview"]
    shared = Path(job["input"]).parent
    rgb = np.zeros_like(tifffile.imread(first["master"]))
    wrong_matte = np.full(rgb.shape[:2], 31000, np.uint16)
    profile = worker._tiff_format(Path(first["master"]))[1]
    for paths in (thumb, local):
        rgb_path = shared / "preview-1024.tif" if paths is thumb else tmp_path / "stale-preview.tif"
        mask_path = shared / "preview-mask-1024.png" if paths is thumb else tmp_path / "stale-preview.png"
        tifffile.imwrite(rgb_path, rgb, photometric="rgb", iccprofile=profile)
        assert cv.imwrite(str(mask_path), wrong_matte)
        paths.update(preview=str(rgb_path), preview_mask=str(mask_path))
    for key, path in thumb.items():
        first["local_base"]["file_state"][key] = quick_render._file_state(Path(path))
        if not shared_cache_exists:
            Path(path).unlink()

    # Restored history arrives from JSON. It still has the original edit recipe.
    restored = json.loads(json.dumps(first))
    second_edit = {**edit, "points": [[118.1, 126], [135.8, 126], [135.2, 147], [117.8, 148]]}
    revised = update_job({**job, "revision": 3}, [edit, second_edit])

    def unexpected_analysis(*_args, **_kwargs):
        pytest.fail("The native base is intact and should not need reanalysis.")

    monkeypatch.setattr(worker, "render", unexpected_analysis)
    result = quick_render.render_revision(revised, tmp_path / "continued", None, restored)
    matte = tifffile.imread(result["alpha"])
    assert matte[55, 125] == matte[143, 125] == 65535
    np.testing.assert_array_equal(tifffile.imread(result["local_preview"]["preview"]),
                                  tifffile.imread(result["master"]))
    np.testing.assert_array_equal(cv.imread(result["local_preview"]["preview_mask"], cv.IMREAD_UNCHANGED), matte)


@pytest.mark.parametrize("quality,frame", [
    ("Fast", {}), ("Balanced", {"left": 15}), ("Maximum", {"bottom": -8}),
])
def test_local_revision_reuses_analysis(tmp_path, rotated_scene, monkeypatch, quality, frame):
    job = {**_fixture(tmp_path, rotated_scene), "quality": quality, "frame_settings": frame}
    # The hook stands in for the subject tool and produces a deterministic local edit.
    def refine_at_point(matte, source, edit):
        x, y = map(round, edit["strokes"][0]["points"][0])
        result = matte.copy()
        result[y-1:y+2, x-1:x+2] = 0
        return result

    monkeypatch.setattr(refine, "refine_regions", refine_at_point, raising=False)
    base = quick_render.render_revision(job, tmp_path / "base", None)
    assert Path(base["local_base"]["plate"]).is_file()
    edits = [{"kind": "refine_mask", "strokes": [{"radius": 4, "points": [[127, 98]]}]}]
    revised = {**job, "repair_edits": edits, "revision": 2}

    def fail(*args, **kwargs):
        pytest.fail("Analysis ran on a local revision")

    monkeypatch.setattr(worker.pipeline, "process", fail)
    previews = []

    def preview(event):
        assert Path(event["preview"]).is_file()
        assert Path(event["preview_mask"]).is_file()
        assert not (tmp_path / "next" / "master.tif").exists()
        previews.append(event)

    result = quick_render.render_revision(revised, tmp_path / "next", None, base, preview_callback=preview)
    assert len(previews) == 1
    original = image_io.read(base.get("source_master", base["master"])).rgb
    updated = image_io.read(result.get("source_master", result["master"])).rgb
    different = np.any(original != updated, axis=-1)
    assert different.any()
    different[97:100, 126:129] = False
    assert not different.any()
    undo = quick_render.render_revision({**job, "revision": 3}, tmp_path / "undo", None, result)
    np.testing.assert_array_equal(image_io.read(undo["master"]).rgb, image_io.read(base["master"]).rgb)


def test_source_digest_change_rebuilds_analysis(tmp_path, rotated_scene, monkeypatch):
    job = _fixture(tmp_path, rotated_scene)
    rendered = worker.pipeline.process
    calls = []

    def count(*args, **kwargs):
        calls.append(args[0])
        return rendered(*args, **kwargs)

    monkeypatch.setattr(worker.pipeline, "process", count)
    first = quick_render.render_revision(job, tmp_path / "base", None)
    photo = image_io.read(job["input"])
    photo.rgb[20:80, 20:80] = 42000
    image_io.write(job["input"], photo.rgb, photo.icc, photo, compression="none")
    with Path(job["input"]).open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    monkeypatch.setattr(refine, "refine_regions", lambda matte, source, edit: matte, raising=False)
    edit = {"kind": "smooth_mask", "strokes": [{"points": [[125, 70]], "radius": 12}]}
    new = {**job, "sha256": sha256, "revision": 2, "repair_edits": [edit]}
    result = quick_render.render_revision(new, tmp_path / "second", None, first)
    assert len(calls) == 2
    assert first["local_base"]["signature"] != result["local_base"]["signature"]
    assert tifffile.memmap(result["local_base"]["original"], mode="r")[45, 45, 0] == 42000


def test_region_tiles_preserve_whole_operation_at_storage_seams(monkeypatch):
    shape = (510, 520)
    rgb = np.full((*shape, 3), 1000, np.uint16)
    source = np.full_like(rgb, 4000)
    matte = np.zeros(shape, np.uint16)
    geometry = {"kind": "lasso", "points": [[240, 240], [280, 240], [280, 280], [240, 280]]}

    def lasso(field, source, operation):
        from cv2 import fillPoly

        refined = field.copy()
        fillPoly(refined, [np.asarray(operation["points"], np.int32)], 65535)
        return refined

    monkeypatch.setattr(refine, "refine_regions", lasso, raising=False)
    cache = {"rgb": rgb, "matte": matte, "original": source, "plate": rgb}
    patches = quick_render.render_regions(cache, geometry, 4)["patches"]
    assert len(patches) == 4
    actual = rgb.copy()
    for (left, top, right, bottom), (pixels, _) in patches.items():
        actual[top:bottom, left:right] = pixels
    expected = np.where(lasso(matte, source, geometry)[..., None], source, rgb)
    np.testing.assert_array_equal(actual, expected)


def test_reopened_local_base_reuses_analysis_after_scratch_mount_rename(
    tmp_path, rotated_scene, monkeypatch,
):
    from uuid import uuid4

    from StudioBackdrop.app.history import RevisionStore
    from StudioBackdrop.app.scratch import ScratchStore

    job = _fixture(tmp_path, rotated_scene)
    root = Path(job["input"]).parent.parent
    volume = tmp_path / "scratch"
    volume.mkdir()
    scratch = ScratchStore(root, [volume])
    store = RevisionStore(root, scratch=scratch)
    directory = scratch.reserve(root.name, job["photo_id"], 0)
    attempt = directory / str(uuid4())
    attempt.mkdir(mode=0o700)
    result = quick_render.render_revision(job, attempt / "result", None)
    store.record(job["photo_id"], 1, "analysis", {"job": job, "result": result})
    scratch.release_reservation(directory)

    remount = tmp_path / "new-scratch-mount"
    volume.rename(remount)
    scratch = ScratchStore(root, [remount])
    reopened = RevisionStore(root, scratch=scratch).current(job["photo_id"])["result"]

    def fail(*args, **kwargs):
        pytest.fail("A relocated scratch base triggered new analysis")

    monkeypatch.setattr(worker.pipeline, "process", fail)
    edit = {"kind": "smooth_mask", "strokes": [{"points": [[125, 70]], "radius": 12}]}
    revised = {**job, "revision": 2, "repair_edits": [edit]}
    updated = quick_render.render_revision(revised, tmp_path / "local", None, reopened)
    assert Path(updated["local_base"]["plate"]).is_relative_to(remount)
    assert updated["local_operations"] == [edit]


@pytest.mark.parametrize("kind,version", [("smooth_mask", 2), ("smooth_mask", 4), ("soften_mask", 1)])
def test_selection_brush_tiles_match_whole_matte(kind, version, monkeypatch):
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 100000)
    y, x = np.indices((960, 320))
    distance = x - (160 + (y // 4) % 3)
    if version == 4:
        alpha = np.clip(.5 + distance / (9 + 2 * np.cos(y / 3)), 0, 1)
    else:
        alpha = distance > 0
    matte = np.rint(alpha * 65535).astype(np.uint16)
    rgb = np.full((*matte.shape, 3), 1000, np.uint16)
    base = {"rgb": rgb, "matte": matte, "original": rgb + 3000, "plate": rgb}
    edit = {"kind": kind, "strokes": [{"points": [[160, 40], [160, 930]],
                                       "radius": 18, "strength": 65}]}
    if kind == "smooth_mask":
        edit["smooth_algorithm"] = version
    patches = quick_render.render_regions(base, edit, 2)["patches"]
    actual = matte.copy()
    for (left, top, right, bottom), (_, coverage) in patches.items():
        actual[top:bottom, left:right] = coverage
    assert np.any(actual != matte)
    np.testing.assert_array_equal(actual, refine.refine_regions(matte, None, edit))


@pytest.mark.parametrize("version", [3, 4])
def test_shift_selection_edge_tiles_match_with_large_shift_and_feather(monkeypatch, version):
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 100000)
    matte = np.zeros((1024, 320), np.uint16)
    matte[:918] = 65535
    rgb = np.full((*matte.shape, 3), 1000, np.uint16)
    base = {"rgb": rgb, "matte": matte, "original": rgb + 3000, "plate": rgb}
    edit = {"kind": "soften_mask", "soften_algorithm": version, "strokes": [
        {"points": [[160, 40], [160, 950]], "radius": 32, "shift_edge": -100, "feather": 20},
    ]}
    rendered = quick_render.render_regions(base, edit, 2)
    actual = matte.copy()
    for (left, top, right, bottom), (_, coverage) in rendered["patches"].items():
        actual[top:bottom, left:right] = coverage
    assert 32768 < actual[767, 160] < 65535
    np.testing.assert_array_equal(actual, refine.refine_regions(matte, None, edit))


def test_shift_selection_edge_taper_matches_across_tile_boundaries(monkeypatch):
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 65_000)
    y, x = np.indices((920, 704))
    alpha = np.clip(.5 + (x - 112 - .46 * y) / 3, 0, 1)
    matte = np.rint(alpha * 65535).astype(np.uint16)
    rgb = np.full((*matte.shape, 3), 1000, np.uint16)
    base = {"rgb": rgb, "matte": matte, "original": rgb + 3000, "plate": rgb}
    edit = {"kind": "soften_mask", "soften_algorithm": 4, "strokes": [
        {"points": [[180.12, 150.07], [470.41, 780.14]],
         "radius": 24, "shift_edge": -6.5, "feather": 3},
        {"points": [[287.3, 379.2], [333.25, 480.5]], "radius": 13, "shift_edge": 3.5},
        {"points": [[382.6, 590.22]], "radius": 11, "strength": 100, "softness": 0,
         "erase": True, "weighted_subtract": True},
    ]}
    expected = refine.refine_regions(matte, None, edit)
    rendered = quick_render.render_regions(base, edit, 2)
    actual = matte.copy()
    for (left, top, right, bottom), (_, coverage) in rendered["patches"].items():
        actual[top:bottom, left:right] = coverage
    assert np.any(actual != matte)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_selection_edge_tiff_replay_and_undo(tmp_path, rotated_scene, version):
    job = _fixture(tmp_path, rotated_scene)
    base = quick_render.render_revision(job, tmp_path / "base", None)
    edit = {"kind": "soften_mask", "strokes": [
        {"points": [[107, 85], [107, 110]], "radius": 18, "strength": 65},
    ]}
    if version > 1:
        edit["soften_algorithm"] = version
    if version >= 3:
        edit["strokes"][0].update(strength=100, softness=0, shift_edge=-1.5, feather=3)
    changed = dict(job, revision=2, repair_edits=[edit])
    local = quick_render.render_revision(changed, tmp_path / "local", None, base)
    replay = quick_render.render_revision(changed, tmp_path / "replay", None)
    undo = quick_render.render_revision(dict(job, revision=3), tmp_path / "undo", None, local)
    before, after, full, restored = [
        image_io.read(result["master"]).rgb for result in (base, local, replay, undo)
    ]
    assert np.any(before != after)
    np.testing.assert_array_equal(after, full)
    np.testing.assert_array_equal(restored, before)


@pytest.mark.parametrize("crop", [False, True])
def test_fractional_fit_updates_follow_whole_image_sampling_grid(tmp_path, crop):
    import cv2 as cv
    from StudioBackdrop.app.composition import Frame
    from StudioBackdrop.app.display import preview_pixels, srgb_profile

    h, w = 1469, 1024
    frame = Frame(17, 23, w, h, w+28, h+30) if crop else None
    rgb = np.random.default_rng(27).integers(0, 65536, (h, w, 3), np.uint16)
    alpha = rgb[:, :, 1].copy()
    base = dict(master=str(tmp_path/'rgb.tif'), alpha=str(tmp_path/'alpha.tif'),
                frame=frame.record if frame else None, source_shape=(h, w))
    tifffile.imwrite(base["master"], rgb, photometric="rgb")
    tifffile.imwrite(base["alpha"], alpha)
    profile = srgb_profile()
    initial = quick_render._write_local_preview(tmp_path, None, base, {}, profile, None)
    output = tmp_path / "next"
    output.mkdir()
    expected, coverage = rgb.copy(), alpha.copy()
    patches = {}
    for left in (0, 256, 512):
        tile = left, 256, left+256, 512
        visible = quick_render._relative(tile, (17, 23)) if crop else tile
        a, b, c, d = visible
        pixels = np.zeros((256, 256, 3), np.uint16)
        matte = np.full((256, 256), 65535, np.uint16)
        patches[tile] = pixels, matte
        expected[b:d, max(a, 0):c] = 0
        coverage[b:d, max(a, 0):c] = 65535
    result = quick_render._write_local_preview(output, initial, base, patches, profile, None)
    np.testing.assert_array_equal(tifffile.imread(base["master"]), rgb)
    np.testing.assert_array_equal(tifffile.imread(base["alpha"]), alpha)
    np.testing.assert_array_equal(tifffile.imread(result["preview"]), preview_pixels(expected, 1024))
    np.testing.assert_array_equal(cv.imread(result["preview_mask"], -1), preview_pixels(coverage, 1024))
