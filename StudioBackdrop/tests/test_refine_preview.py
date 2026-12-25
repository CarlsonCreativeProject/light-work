"""The draft must match a normal commit and never alter source files."""

import json

import imagecodecs
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QPointF, QSize, Qt

from StudioBackdrop.app.canvas import MaskSource
from StudioBackdrop.app.display import DisplayTarget, srgb_profile
from StudioBackdrop.app.quick_render import _render_local, render_regions
from StudioBackdrop.app.refine import EDGE_ALGORITHM, GUIDED_ALGORITHM, PROGRESSIVE_ALGORITHM
from StudioBackdrop.app.refine_edge import LEGACY_ALGORITHM, RECONNECT_ALGORITHM, SPLINE_ALGORITHM
from StudioBackdrop.app.refine_preview import ScanCache, prepare_refine
from StudioBackdrop.app.strokes import Stroke
from StudioBackdrop.tests.test_strokes import click_source
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def _fixture(folder, shape):
    height, width = shape
    mid = width // 2
    rgb = np.full((height, width, 3), 52000, np.uint16)
    rgb[:, :mid] = [9000, 5000, 14000]
    matte = np.zeros(shape, np.uint16)
    matte[:, :mid] = 65535
    matte[height // 2 - 5 : height // 2 + 5, mid - 5 : mid + 5] = 31000

    def save(name, array):
        path = str(folder / (name + ".tif"))
        tifffile.imwrite(path, array)
        return path

    return {
        "revision": 1,
        "master": save("rgb", rgb),
        "native_masks": {"subject": save("mask", matte)},
        "local_base": {"original": save("original", rgb), "plate": save("plate", np.full_like(rgb, 52000))},
    }


def _replay_base(folder, result):
    native = result["native_masks"]
    matte = tifffile.imread(native["subject"])
    for kind in ("floor", "shadow"):
        path = folder / f"{kind}.tif"
        tifffile.imwrite(path, np.zeros_like(matte), photometric="minisblack")
        native[kind] = str(path)
    diagnostics = folder / "diagnostics.json"
    diagnostics.write_text(json.dumps({}))
    result.update(warnings=[], diagnostics=str(diagnostics), masks=native.copy(), alpha=native["subject"])
    pyramid = {"1024": {"preview": result["master"], "preview_mask": native["subject"]}}
    base = {**result["local_base"], "result": result, "pyramid": pyramid}
    result["local_base"] = base
    return base


@pytest.mark.parametrize("algorithm", [LEGACY_ALGORITHM, SPLINE_ALGORITHM, RECONNECT_ALGORITHM])
def test_draft_matches_native_commit_across_four_tiles_and_eraser(tmp_path, algorithm):
    result = _fixture(tmp_path, (512, 512))
    if algorithm == LEGACY_ALGORITHM:
        stroke = Stroke(((248, 245), (262, 266)), 25, 75, 50, 0)
        erase = Stroke(((254, 254),), 2, 100, 10, 0, True)
    else:
        stroke = Stroke(((256, 256),), 25, 75, 50, 0)
        erase = Stroke(((258, 254),), 1, 100, 10, 0, True)
    strokes = (stroke, erase)
    original = tifffile.imread(result["local_base"]["original"])
    matte = tifffile.imread(result["native_masks"]["subject"])
    base = {
        "rgb": original,
        "matte": matte,
        "original": original,
        "plate": np.full_like(original, 52000),
        "profile": srgb_profile(),
    }
    expected = render_regions(base, {"kind": "refine_mask", "refine_algorithm": algorithm, "strokes": [s.record() for s in strokes]}, 2)[
        "patches"
    ]
    patches = prepare_refine(result, strokes, srgb_profile(), DisplayTarget(), algorithm=algorithm)
    assert len(patches) == len(expected) == 4
    actual = np.rint(matte / 257).astype(np.uint8)
    for (x, y, w, h), (left, top), _, mask, _, clip in patches:
        for row in range(y, y + h):
            for col in range(x, x + w):
                if clip.contains(QPointF(col + 0.5, row + 0.5)):
                    actual[row, col] = mask.pixelColor(col - left, row - top).alpha()
    for (x, y, r, b), (_, selection) in expected.items():
        np.testing.assert_array_equal(actual[y:b, x:r], np.rint(selection / 257))
    erase_x, erase_y = erase.points[0]
    assert actual[erase_y, erase_x] == round(int(matte[erase_y, erase_x]) / 257)
    np.testing.assert_array_equal(tifffile.imread(result["native_masks"]["subject"]), matte)
    np.testing.assert_array_equal(tifffile.imread(result["master"]), original)
    assert prepare_refine(result, strokes * 33, srgb_profile(), DisplayTarget()) is None


@pytest.mark.parametrize("algorithm", [8, 9])
def test_cached_studio_draft_matches_commit_with_original_rendition(tmp_path, algorithm):
    result = _fixture(tmp_path, (512, 512))
    y, x = np.ogrid[:512, :512]
    hand = (x >= 140) & (x < 370) & (y >= 150) & (y < 360)
    opening = (x >= 250) & (x < 265) & (y >= 232) & (y < 280)
    plate = np.full((512, 512, 3), 52000, np.uint16)
    rgb = np.where((hand & ~opening)[..., None], [28000, 15000, 10000], plate).astype(np.uint16)
    prior = hand.astype(np.uint16) * 65535
    # The working composite differs from the original image used as evidence.
    tifffile.imwrite(result["master"], plate, photometric="rgb", iccprofile=srgb_profile())
    tifffile.imwrite(result["local_base"]["original"], rgb)
    tifffile.imwrite(result["native_masks"]["subject"], prior)
    strokes = (Stroke(((256, 244), (257, 270)), 22, 100, 0, 0),
               Stroke(((257, 245),), 3, 100, 0, 0, True))
    clip = (247, 210, 285, 296)
    edit = {"kind": "refine_mask", "refine_algorithm": algorithm, "edge_clip": clip,
            "strokes": [stroke.record() for stroke in strokes]}
    base = {"rgb": plate, "matte": prior, "original": rgb, "plate": plate, "profile": srgb_profile()}
    scan = ScanCache()
    options = {"algorithm": algorithm, "clip": clip, "scan": scan}
    profile, target = srgb_profile(), DisplayTarget()
    preview = prepare_refine(result, strokes, profile, target, **options)
    assert len(preview) == 4
    assert preview == prepare_refine(result, strokes, profile, target, **options)
    commit = render_regions(base, edit, 2)["patches"]
    cached = render_regions(base, edit, 2, scan=scan)["patches"]
    assert cached.keys() == commit.keys()
    actual = np.rint(prior / 257).astype(np.uint8)
    for (x, y, w, h), (left, top), _, mask, _, changed in preview:
        for row in range(y, y + h):
            for col in range(x, x + w):
                if changed.contains(QPointF(col + .5, row + .5)):
                    actual[row, col] = mask.pixelColor(col - left, row - top).alpha()
    for (x, y, r, b), (pixels, selection) in commit.items():
        np.testing.assert_array_equal(cached[x, y, r, b][0], pixels)
        np.testing.assert_array_equal(cached[x, y, r, b][1], selection)
        np.testing.assert_array_equal(actual[y:b, x:r], np.rint(selection / 257))
    assert actual[257, 257] < 128
    assert actual[245, 257] == 255

    replay_base = _replay_base(tmp_path, result)
    saved = _render_local({"revision": 2}, tmp_path / "saved", None, None, replay_base, [edit], None)
    applied = tifffile.imread(saved["alpha"])
    for (x, y, r, b), (_, selection) in commit.items():
        np.testing.assert_array_equal(applied[y:b, x:r], selection)
    undone = _render_local({"revision": 3}, tmp_path / "undo", None, None, replay_base, [], saved)
    np.testing.assert_array_equal(tifffile.imread(undone["alpha"]), prior)
    records = tmp_path / "edits.json"
    records.write_text(json.dumps([edit]))
    replayed = _render_local({"revision": 4}, tmp_path / "redo", None, None, replay_base,
                             json.loads(records.read_text()), undone)
    np.testing.assert_array_equal(tifffile.imread(replayed["alpha"]), applied)
    np.testing.assert_array_equal(tifffile.imread(replayed["master"]), tifffile.imread(saved["master"]))


def _render(job, attempt, stage_callback):
    result = render_review_fixture(job, attempt, stage_callback)
    files = _fixture(attempt, (48, 64))
    result.update(native_masks=files["native_masks"], local_base=files["local_base"])
    return result


def test_refine_keeps_paint_until_enter_and_clears_on_cancel(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_render)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("refine_mask")
    view.retouch.set_option("size", 18)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and bool(canvas.displayed_path))

    def prepared():
        qtbot.waitUntil(lambda: bool(view.smooth_preview.patches))
        assert canvas.refine_patches is None and canvas.pending_brush
        assert view.state["photos"]["B"]["job"]["revision"] == 1

    click_source(view, qtbot, 32, 24)
    prepared()
    view._selection_display_changed(1)
    qtbot.waitUntil(lambda: not canvas.overlay.isNull())
    prepared()
    view._undo_mask_or_workspace(redo=False)
    assert view.smooth_preview.token is None
    view._undo_mask_or_workspace(redo=True)
    prepared()
    view.retouch.set_tool("smooth_mask")
    assert view.smooth_preview.token is None
    view.retouch.set_tool("refine_mask")
    assert not canvas.pending_brush
    click_source(view, qtbot, 32, 24)
    prepared()
    qtbot.keyClick(canvas, Qt.Key.Key_Escape)
    assert canvas.refine_patches is None and not canvas.pending_brush
    assert view.smooth_preview.token is None
    click_source(view, qtbot, 32, 24)
    click_source(view, qtbot, 33, 24)
    prepared()
    assert len(canvas.pending_brush) == 2
    staged = view.smooth_preview.patches
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert not canvas.pending_brush
    assert canvas.refine_patches[1] is staged
    canvas.grab()
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 2)
    (edit,) = view.state["photos"]["B"]["job"]["repair_edits"]
    assert len(edit["strokes"]) == 2
    assert edit["refine_algorithm"] == EDGE_ALGORITHM == 9

    qtbot.waitUntil(lambda: view.state["photos"]["B"]["result"] is not None and "B" not in view._submitted_strokes)
    view._undo_mask_or_workspace(redo=False)
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 3)
    assert not view.state["photos"]["B"]["job"].get("repair_edits")
    qtbot.waitUntil(lambda: view._can_redo(view.state["photos"]["B"]))
    view._undo_mask_or_workspace(redo=True)
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 4)
    restored, = view.state["photos"]["B"]["job"]["repair_edits"]
    assert restored == edit


def test_red_patch_matches_native_display_and_omits_untouched_pixels(tmp_path):
    result = _fixture(tmp_path, (160, 160))
    target = DisplayTarget(profile=imagecodecs.cms_profile("adobergb"))
    original = tifffile.imread(result["native_masks"]["subject"])
    stroke = Stroke(((80, 80),), 22.5, 75, 54, 0)
    (patch,) = prepare_refine(result, (stroke,), srgb_profile(), target)
    (x, y, w, h), (left, top), _, mask, _, clip = patch
    base = {
        "rgb": tifffile.imread(result["master"]),
        "matte": original,
        "original": tifffile.imread(result["local_base"]["original"]),
        "plate": tifffile.imread(result["local_base"]["plate"]),
        "profile": srgb_profile(),
    }
    commit = render_regions(base, {"kind": "refine_mask", "refine_algorithm": EDGE_ALGORITHM, "strokes": [stroke.record()]}, 2)
    ((_, selection),) = commit["patches"].values()
    tifffile.imwrite(tmp_path / "final.tif", selection)
    native = MaskSource(str(tmp_path / "final.tif"), "subject", QSize(160, 160)).tile(0, 0, target)
    assert mask.colorSpace() == native.colorSpace()
    assert native.pixelColor(20, 20).getRgb() != (255, 32, 32, 255)
    for row in range(y - 2, y + h + 2):
        for col in range(x - 2, x + w + 2):
            assert clip.contains(QPointF(col + 0.5, row + 0.5)) == (selection[row, col] != original[row, col])
            assert mask.pixelColor(col - left, row - top) == native.pixelColor(col, row)


def test_preparing_the_next_stroke_reuses_only_identical_solver_inputs(tmp_path, monkeypatch):
    from StudioBackdrop.app import refine_edge
    from StudioBackdrop.app.refine_preview import ScanCache

    result = _fixture(tmp_path, (512, 512))
    strokes = (Stroke(((253, 254),), 22.5, 75, 54, 0), Stroke(((480, 266),), 22.5, 75, 54, 0))
    profile, target = srgb_profile(), DisplayTarget()
    scan = ScanCache()
    original = refine_edge.solve_repair
    calls = []

    def measure(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(refine_edge, "solve_repair", measure)
    prepare_refine(result, strokes[:1], profile, target, scan=scan)
    assert len(calls) == 1
    warm = prepare_refine(result, strokes, profile, target, scan=scan)
    assert len(calls) == 2
    cold = prepare_refine(result, strokes, profile, target)
    assert len(calls) == 4
    assert warm and warm == cold
    prepare_refine(result, strokes[:1], profile, target, scan=scan, algorithm=8)
    assert len(calls) == 5
    matte = tifffile.memmap(result["native_masks"]["subject"], mode="r+")
    matte[255, 255] = 0
    matte.flush()
    prepare_refine(result, strokes, profile, target, scan=scan)
    assert len(calls) == 6


def test_enter_while_preparing_shows_only_latest_batch(qtbot, monkeypatch):
    from threading import Event

    from StudioBackdrop.app import refine_preview
    from StudioBackdrop.app.smooth_preview import SmoothPreview
    from StudioBackdrop.app.strokes import DraftKey
    from StudioBackdrop.app.views import RetouchCanvas

    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._source = type("Source", (), {"profile": b"", "size": QSize(64, 48)})()
    worker = SmoothPreview(canvas)
    key = DraftKey(("session", "image"), 2, "refine", "refine_mask")
    result = {"master": "master", "native_masks": {"subject": "mask"}, "local_base": {"original": "raw"}}
    entered, release = Event(), Event()

    def delayed(result, strokes, *args, **kwargs):
        entered.set()
        assert release.wait(3)
        return [strokes]

    monkeypatch.setattr(refine_preview, "prepare_refine", delayed)
    try:
        worker.stage(key, (1,), result)
        assert entered.wait(2)
        worker.stage(key, (1, 2), result)
        worker.submit(key, (1, 2), result)
        assert canvas.refine_patches is None
        release.set()
        qtbot.waitUntil(lambda: bool(canvas.refine_patches))
        assert canvas.refine_patches[1] == [(1, 2)]
        assert canvas.smooth_patches is None
        worker.clear()
        assert canvas.refine_patches is None
    finally:
        release.set()
        worker.close()
        canvas._source = None


@pytest.mark.parametrize("legacy", [PROGRESSIVE_ALGORITHM, GUIDED_ALGORITHM])
def test_progressive_preview_and_replay_agree_across_returns(tmp_path, legacy):
    from pathlib import Path

    result = _fixture(tmp_path, (160, 160))
    native = result["native_masks"]
    rgb = tifffile.imread(result["master"])
    before = tifffile.imread(native["subject"])
    tifffile.imwrite(result["master"], rgb, photometric="rgb", iccprofile=srgb_profile())
    base = _replay_base(tmp_path, result)
    for shift in (0, 2.5):
        stamp = Stroke(((80, 80),), 22.5, 55, 54, shift)
        erase = Stroke(((80, 75),), 2, 100, 10, 0, True)
        edit = {"kind": "refine_mask", "refine_algorithm": legacy, "strokes": [stamp.record()]}
        suffix = {**edit, "strokes": [stamp.record(), erase.record()]}
        tag = str(shift)
        first = _render_local({"revision": 2}, tmp_path / f"first-{tag}", None, None, base, [edit], None)
        assert Path(first["refine_reference"]).is_file()
        np.testing.assert_array_equal(tifffile.imread(first["refine_reference"]), before)
        preview = prepare_refine(first, (stamp, erase), srgb_profile(), DisplayTarget(), algorithm=legacy)
        assert preview == prepare_refine(first, (stamp, erase), srgb_profile(), DisplayTarget(), algorithm=legacy)
        warm = _render_local({"revision": 3}, tmp_path / f"warm-{tag}", None, None, base, [edit, suffix], first)
        Path(first["refine_reference"]).unlink()
        cold = _render_local({"revision": 3}, tmp_path / f"cold-{tag}", None, None, base, [edit, suffix], first)
        reverted = _render_local({"revision": 4}, tmp_path / f"back-{tag}", None, None, base, [edit], warm)
        replayed = _render_local({"revision": 5}, tmp_path / f"redo-{tag}", None, None, base, [edit, suffix], reverted)
        expected = tifffile.imread(warm["alpha"])
        for candidate in (cold, replayed):
            np.testing.assert_array_equal(tifffile.imread(candidate["alpha"]), expected)
            np.testing.assert_array_equal(tifffile.imread(candidate["master"]), tifffile.imread(warm["master"]))
        np.testing.assert_array_equal(tifffile.imread(reverted["alpha"]), tifffile.imread(first["alpha"]))
        current = tifffile.imread(first["alpha"])
        assert np.any(expected != current)
        predicted = np.rint(current / 257).astype(np.uint8)
        for (x, y, width, height), (left, top), _, mask, _, clip in preview:
            for row in range(y, y + height):
                for column in range(x, x + width):
                    if clip.contains(QPointF(column + .5, row + .5)):
                        predicted[row, column] = mask.pixelColor(column - left, row - top).alpha()
        np.testing.assert_array_equal(predicted, np.rint(expected / 257))

        edge = {**edit, "refine_algorithm": EDGE_ALGORITHM, "strokes": [Stroke(((80, 80),), 26, 0, 99, -2).record()]}
        history = [edit, suffix, edge]
        extended = _render_local({"revision": 6}, tmp_path / f"extended-{tag}", None, None, base, history, warm)
        assert "refine_reference" not in extended
        Path(warm["refine_reference"]).unlink()
        reconstructed = _render_local({"revision": 6}, tmp_path / f"reconstructed-{tag}", None, None, base, history, warm)
        back = _render_local({"revision": 7}, tmp_path / f"extended-undo-{tag}", None, None, base, history[:-1], reconstructed)
        again = _render_local({"revision": 8}, tmp_path / f"extended-redo-{tag}", None, None, base, history, back)
        for candidate in (reconstructed, again):
            np.testing.assert_array_equal(tifffile.imread(extended["alpha"]), tifffile.imread(candidate["alpha"]))
            np.testing.assert_array_equal(tifffile.imread(extended["master"]), tifffile.imread(candidate["master"]))
        np.testing.assert_array_equal(tifffile.imread(back["alpha"]), expected)
