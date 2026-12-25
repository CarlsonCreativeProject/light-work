import json
from dataclasses import replace

import numpy as np
import pytest
import tifffile
from studio_backdrop import image_io

from StudioBackdrop.app import quick_render, smooth_preview, worker
from StudioBackdrop.app.display import DisplayTarget, srgb_profile, tile_image
from StudioBackdrop.app.repairs import paint_original
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke
from StudioBackdrop.tests.test_quick_render import _fixture
from StudioBackdrop.tests.test_worker import rotated_scene  # noqa: F401


def _stroke(points, radius=12, opacity=100, softness=0):
    return Stroke(tuple(points), radius, opacity, softness, 0)


def _operation(*strokes):
    drafts = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", "eraser")
    for stroke in strokes:
        assert drafts.add(key, stroke)
    return drafts.take(key)


def test_eraser_caps_opacity_within_stroke_and_stacks_separate_strokes():
    processed = np.full((80, 80, 3), 12000, np.uint16)
    original = np.full_like(processed, 44000)
    stroke = _stroke([(15, 32), (60, 32), (15, 32)], opacity=25, softness=50)
    single = paint_original(processed, original, _operation(stroke))
    double = paint_original(processed, original, _operation(stroke, stroke))
    assert (single[32, 15:61] == 20000).all()
    assert (double[32, 15:61] == 26000).all()
    assert 12000 < single[41, 40, 0] < 20000
    assert (double[46, :] == 12000).all()
    np.testing.assert_array_equal(processed, 12000)


def test_eraser_flow_builds_on_returns_independent_of_input_frequency():
    processed = np.full((80, 80, 3), 12000, np.uint16)
    original = np.full_like(processed, 44000)
    stroke = Stroke(((15, 32), (60, 32)), 12, 50, 50, 0, flow=25)
    returned = replace(stroke, points=(*stroke.points, stroke.points[0]))
    sampled = replace(returned, points=tuple(
        (x, 32) for x in (*range(15, 61), *range(60, 14, -1)) for _ in range(2)
    ))
    single = paint_original(processed, original, _operation(stroke))
    operation = _operation(returned)
    assert operation["strokes"][0]["flow"] == 25
    replay = paint_original(processed, original, json.loads(json.dumps(operation)))
    assert single[32, 40, 0] == 16000
    assert replay[32, 40, 0] == 19000
    assert replay.max() <= 28000
    np.testing.assert_array_equal(replay, paint_original(processed, original, _operation(sampled)))
    default = _operation(replace(returned, flow=100))
    assert "flow" not in default["strokes"][0]
    explicit = {**default, "strokes": [{**default["strokes"][0], "flow": 100}]}
    np.testing.assert_array_equal(paint_original(processed, original, default),
                                  paint_original(processed, original, explicit))


def test_eraser_flow_controls_weighted_subtraction_and_stationary_dabs():
    processed = np.full((80, 80, 3), 12000, np.uint16)
    original = np.full_like(processed, 44000)
    base = _stroke([(30, 32)], opacity=50)
    dab = replace(base, flow=25)
    paused = replace(dab, points=dab.points * 10)
    single = paint_original(processed, original, _operation(dab))
    assert single[32, 30, 0] == 16000
    np.testing.assert_array_equal(single, paint_original(processed, original, _operation(paused)))
    subtract = replace(dab, erase=True)
    operation = _operation(base, subtract)
    assert paint_original(processed, original, operation)[32, 30, 0] == 26000
    assert paint_original(processed, original, {**operation, "weighted_erase": False})[32, 30, 0] == 12000


def test_eraser_blends_a_bend_and_keeps_the_gesture_opacity_cap():
    processed = np.full((200, 180, 3), 12000, np.uint16)
    original = np.full_like(processed, 44000)
    stroke = _stroke([(20, 60), (135, 60), (135, 180)], radius=64, opacity=25, softness=100)
    operation = _operation(stroke)
    blended = paint_original(processed, original, operation)
    legacy = paint_original(processed, original, {**operation, "strokes": [
        stroke.record(radial_falloff=True)]})
    assert blended.max() == 20000
    assert blended[95, 100, 0] > legacy[95, 100, 0]
    samples = (np.arange(94, 97), np.arange(99, 102), 0)
    legacy_curvature = np.diff(legacy[samples].astype(int), n=2)[0]
    blended_curvature = np.diff(blended[samples].astype(int), n=2)[0]
    assert abs(blended_curvature) < .08 * abs(legacy_curvature)


def test_option_stroke_removes_draft_eraser_pixels_without_touching_the_base():
    processed = np.full((80, 80, 3), 12000, np.uint16)
    original = np.full_like(processed, 44000)
    first = _stroke([(15, 32), (60, 32)], opacity=25)
    subtract = Stroke(((30, 32),), 8, 25, 50, 0, erase=True)
    operation = _operation(first, subtract)
    output = paint_original(processed, original, operation)
    assert (output[32, 30] == 18000).all()
    assert (output[32, 30] < output[32, 36]).all()
    assert (output[32, 36] < output[32, 40]).all()
    assert (output[32, 40] == 20000).all()
    assert (output[32, 45] == 20000).all()
    legacy = {**operation, "strokes": [
        {key: value for key, value in stroke.items() if key != "radial_falloff"}
        for stroke in operation["strokes"]
    ]}
    assert (paint_original(processed, original, legacy)[32, 36] == 18750).all()
    assert (paint_original(processed, original, {**legacy, "weighted_erase": False})[32, 30] == 12000).all()
    drafts = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", "eraser")
    assert not drafts.add(key, subtract)
    drafts.add(key, _stroke([(30, 32)], radius=2))
    assert not drafts.add(key, Stroke(((30, 32),), 8, 0, 50, 0, erase=True))
    subtract = Stroke(((30, 32),), 8, 100, 0, 0, erase=True)
    assert drafts.add(key, subtract)
    assert drafts.take(key) is None


def test_eraser_tile_output_matches_native_brush_across_seams(monkeypatch):
    rng = np.random.default_rng(7)
    shape = (380, 400)
    processed = rng.integers(0, 65536, (*shape, 3), dtype=np.uint16)
    original = rng.integers(0, 65536, (*shape, 3), dtype=np.uint16)
    matte = rng.integers(0, 65536, shape, dtype=np.uint16)
    operation = _operation(_stroke([(180.25, 180.5), (310, 300)], 19, 73, 52),
                           _stroke([(256, 256)], 16, 100, 0))
    monkeypatch.setattr(quick_render, "_TILE", 64)
    context = dict(rgb=processed, original=original, matte=matte, bounds=(128, 90, 298, 299))
    patches = quick_render.render_regions(context, operation, 2)["patches"]
    actual = processed.copy()
    assert len(patches) > 1
    for tile, (pixels, coverage) in patches.items():
        region = quick_render._region(tile)
        actual[region] = pixels
        np.testing.assert_array_equal(coverage, matte[region])
    expected = paint_original(processed, original, operation, bounds=context["bounds"])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[256, 256], original[256, 256])


@pytest.mark.parametrize("flow", [100, 25])
def test_live_eraser_preview_paints_the_source_in_native_coordinates(tmp_path, flow):
    profile = srgb_profile()
    rgb = np.full((100, 100, 3), 60000, np.uint16)
    original = np.zeros_like(rgb)
    master, source = tmp_path / "master.tif", tmp_path / "source.tif"
    tifffile.imwrite(master, rgb, photometric="rgb", iccprofile=profile)
    tifffile.imwrite(source, original, photometric="rgb")
    stroke = replace(_stroke([(30, 50), (70, 50)], radius=22, softness=100), flow=flow)
    ((x, y, _, _), patch), = smooth_preview.prepare_eraser(
        {"master": str(master), "local_base": {"original": str(source)}},
        (stroke,), profile, DisplayTarget(),
    )
    applied = paint_original(rgb, original, _operation(stroke))
    expected = tile_image(applied, profile, DisplayTarget())
    assert np.unique(applied[50:72, 50, 0]).size == 22
    for row in range(50, 72):
        assert patch.pixelColor(50-x, row-y) == expected.pixelColor(50, row)
    assert patch.pixelColor(0, 0).alpha() == 0
    np.testing.assert_array_equal(tifffile.imread(master), rgb)


@pytest.mark.parametrize("framing", ({}, {"left": -18, "top": -12}, {"left": -18, "angle": 7}))
def test_eraser_revision_uses_original_rendition_and_supports_replay(
    tmp_path, rotated_scene, monkeypatch, framing,
):
    job = {**_fixture(tmp_path, rotated_scene), "frame_settings": framing}
    base = quick_render.render_revision(job, tmp_path / "base", None)
    original = image_io.read(job["input"]).rgb
    before = image_io.read(base.get("source_master", base["master"])).rgb
    y, x = np.unravel_index(np.abs(original.astype(float) - before).sum(2).argmax(), before.shape[:2])
    assert (original[y, x] != before[y, x]).any()
    operation = _operation(_stroke([(x, y)], radius=15))
    changed = {**job, "revision": 2, "repair_edits": [operation]}
    direct = worker.render(changed, tmp_path / "direct")

    def fail(*args, **kwargs):
        pytest.fail("An Eraser Brush revision reran analysis")

    monkeypatch.setattr(worker.pipeline, "process", fail)
    result = quick_render.render_revision(changed, tmp_path / "paint", None, base)
    after = image_io.read(result.get("source_master", result["master"])).rgb
    np.testing.assert_array_equal(after[y, x], original[y, x])
    np.testing.assert_array_equal(tifffile.imread(result["alpha"]), tifffile.imread(base["alpha"]))
    np.testing.assert_array_equal(tifffile.imread(result["master"]), tifffile.imread(direct["master"]))
    undone = quick_render.render_revision({**job, "revision": 3}, tmp_path / "undo", None, result)
    np.testing.assert_array_equal(tifffile.imread(undone["master"]), tifffile.imread(base["master"]))
    redone = quick_render.render_revision({**changed, "revision": 4}, tmp_path / "redo", None, undone)
    np.testing.assert_array_equal(tifffile.imread(redone["master"]), tifffile.imread(result["master"]))


def _paint_renderer(job, attempt, stage_callback):
    from StudioBackdrop.tests.test_window import render_review_fixture

    source = render_review_fixture(job, attempt.parent / "base", stage_callback)
    mask = str(attempt.parent / "mask.tif")
    tifffile.imwrite(mask, np.zeros((48, 64), np.uint16))
    masks = dict(subject=mask, floor=mask, shadow=mask)
    source.update(alpha=mask, native_masks=masks, masks=masks,
                  local_files={"original": job["input"], "plate": source["master"]})
    base = quick_render._local_base(source, "test", cache_dir=attempt.parent / "base")
    return quick_render._render_local(job, attempt, None, None, base, job.get("repair_edits", []), None)


def test_eraser_auto_commits_then_smooth_undo_redo(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_paint_renderer)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    row = lambda: view.state["photos"]["B"]

    def pixels(revision):
        def done():
            assert not row()["error"], row()["error"]
            return (row()["job"]["revision"] == revision and bool(row()["result"])
                    and not view._revision_requests and not view._submitted_strokes)
        qtbot.waitUntil(done, timeout=16000)
        return tifffile.imread(row()["result"]["master"])

    start = pixels(1)
    view.retouch.set_option("size", 8)
    view.retouch.set_option("opacity", 100)
    click_source(view, qtbot, 12, 18)
    click_source(view, qtbot, 48, 18)
    qtbot.keyClick(view.canvas, Qt.Key.Key_S)
    view.retouch.set_option("size", 16)
    view.retouch.set_option("strength", 100)
    click_source(view, qtbot, 48, 18)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    final = pixels(3)
    assert [edit["kind"] for edit in row()["job"]["repair_edits"]] == ["eraser", "smooth_background"]
    np.testing.assert_array_equal(final[18, 12], 8000)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    both = pixels(4)
    assert np.any(both != final)
    np.testing.assert_array_equal(both[18, [12, 48]], 8000)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    np.testing.assert_array_equal(pixels(5), start)
    for revision, expected in enumerate([both, final], start=6):
        qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        np.testing.assert_array_equal(pixels(revision), expected)


def test_option_after_eraser_release(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_paint_renderer)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    view.retouch.set_option("size", 12)
    view.retouch.set_option("hardness", 100)
    view.retouch.set_option("opacity", 100)
    click_source(view, qtbot, 24, 24)
    row = lambda: view.state["photos"]["B"]
    assert row()["job"]["revision"] == 1
    view.retouch.set_option("opacity", 50)
    click_source(view, qtbot, 24, 24, Qt.KeyboardModifier.AltModifier)
    qtbot.keyClick(view.canvas, Qt.Key.Key_S)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]))
    np.testing.assert_array_equal(tifffile.imread(row()["result"]["master"])[24, 24], 25000)


def test_immediate_undo_restores_whole_group_and_keeps_redo(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_paint_renderer)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    view.retouch.set_option("size", 8)
    view.retouch.set_option("opacity", 100)
    click_source(view, qtbot, 14, 14)
    click_source(view, qtbot, 46, 14)
    qtbot.keyClick(view.canvas, Qt.Key.Key_S)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    row = lambda: view.state["photos"]["B"]
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and view.redo_action.isEnabled(), timeout=12000)
    assert tifffile.imread(row()["result"]["master"])[14, [14, 46], 0].tolist() == [42000, 42000]
    view.redo_action.trigger()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 4)
    assert tifffile.imread(row()["result"]["master"])[14, [14, 46], 0].tolist() == [8000, 8000]


def test_eraser_failure_recovers_queued_paint(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.tests.test_strokes import click_source, render_brush_failure
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_brush_failure)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    click_source(view, qtbot, 14, 14)
    click_source(view, qtbot, 46, 14)
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] > 2, timeout=10000)
    view.retouch.set_tool("eraser")
    restored = view.pending_strokes.get(view._draft_key())
    assert [round(stroke.points[0][0]) for stroke in restored] == [14, 46]


def test_released_eraser_stays_visible_across_tools_and_images(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt, QPointF
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_paint_renderer)
    view._show_view("Retouch", start_id="B")
    canvas = view.canvas
    view.retouch.set_tool("eraser")
    row = lambda: view.state["photos"]["B"]
    initial_master = row()["result"]["master"]
    qtbot.waitUntil(lambda: canvas.input_enabled and canvas.displayed_path == initial_master)

    def sample():
        point = canvas.source_transform.map(QPointF(24, 24)).toPoint()
        return canvas.grab().toImage().pixelColor(point).red()

    before = sample()
    view.retouch.set_option("size", 14)
    view.retouch.set_option("opacity", 100)
    click_source(view, qtbot, 24, 24)
    qtbot.keyClick(canvas, Qt.Key.Key_S)
    assert view.retouch.tool == "smooth"
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"])
                    and canvas.displayed_path == row()["result"]["master"], timeout=10000)
    restored = sample()
    assert restored < before - 40
    qtbot.keyClick(canvas, Qt.Key.Key_Right)
    qtbot.waitUntil(lambda: view.active_id == "C" and canvas.displayed_path ==
                    view.state["photos"]["C"]["result"]["master"])
    assert abs(sample()-before) <= 1
    qtbot.keyClick(canvas, Qt.Key.Key_Left)
    qtbot.waitUntil(lambda: view.active_id == "B" and canvas.displayed_path == row()["result"]["master"])
    assert sample() == restored
    view.detail_reset.click()
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and canvas.displayed_path == row()["result"]["master"])
    assert sample() == before


@pytest.mark.parametrize("exit_key", ["Right", "G", "R", "S", "Return"])
def test_eraser_group_commit_on_exit(tmp_path, qtbot, monkeypatch, exit_key):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from StudioBackdrop.app.crop import CropEditor
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=_paint_renderer)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    view.retouch.set_option("opacity", 100)
    view.retouch.set_option("size", 8)
    key = view._draft_key()
    row = lambda: view.state["photos"]["B"]
    click_source(view, qtbot, 14, 14)
    click_source(view, qtbot, 46, 14)
    view.undo_action.trigger()
    assert len(view.pending_strokes.get(key)) == 1
    view.redo_action.trigger()
    assert len(view.pending_strokes.get(key)) == 2
    assert not view._submitted_strokes and row()["job"]["revision"] == 1
    qtbot.keyClick(view.canvas, getattr(Qt.Key, "Key_" + exit_key))
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]), timeout=12000)
    assert not view.pending_strokes.get(key)
    assert tifffile.imread(row()["result"]["master"])[14, [14, 46], 0].tolist() == [8000, 8000]
    assert view.state["photos"]["C"]["job"]["revision"] == 1
    if exit_key == "R":
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
        QApplication.activeModalWidget().reject()
    elif exit_key == "Right":
        assert view.active_id == "C"
    elif exit_key == "G":
        assert view.current_view == "Grid"
    elif exit_key == "S":
        assert view.retouch.tool == "smooth"
    else:
        view.retouch.set_tool("smooth")
        assert not view._submitted_strokes and not view._revision_requests


def test_cancelled_eraser_does_not_commit_on_switch(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_strokes import click_source
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    view.retouch.set_tool("eraser")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    click_source(view, qtbot, 24, 24)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    view.retouch.set_tool("smooth")
    assert not view._submitted_strokes and not view._revision_requests
    assert view.state["photos"][view.active_id]["job"]["revision"] == 1


@pytest.mark.parametrize("angle", [0, 20, -28])
def test_eraser_keeps_original_visible_centers_across_reframe(angle):
    import json
    from StudioBackdrop.app.composition import Frame

    frame = Frame(111, 49, 290, 278, 512, 384, angle)
    original = np.full((384, 512, 3), 50000, np.uint16)
    before = np.zeros_like(original)
    edit = _operation(_stroke([frame.source_point(4, 131)], radius=95))
    edit["eraser_frame"] = frame.record
    edit = json.loads(json.dumps(edit))
    full = paint_original(before, original, edit)
    y, x = np.indices(before.shape[:2])
    a, b = frame.matrix()
    u = a[0]*(x+.5) + a[1]*(y+.5) + a[2]
    v = b[0]*(x+.5) + b[1]*(y+.5) + b[2]
    outside = (u < 0) | (u >= frame.width) | (v < 0) | (v >= frame.height)
    assert full.any() and not full[outside].any()
    assert paint_original(before, original, _operation(_stroke([frame.source_point(4, 131)], radius=95)))[outside].any()
    for bounds in (frame.intersection, (200, 100, 255, 200), None):
        context = dict(rgb=before, original=original, matte=np.zeros(before.shape[:2], np.uint16), bounds=bounds)
        patches = quick_render.render_regions(context, edit, 2)["patches"]
        actual, _ = quick_render._read_working(context, patches, (0, 0, 512, 384))
        np.testing.assert_array_equal(actual, full)


def test_preview_does_not_restore_generated_margin_after_enter(tmp_path):
    profile = srgb_profile()
    rgb = np.full((80, 96, 3), 50000, np.uint16)
    original = np.zeros_like(rgb)
    coverage = np.zeros(rgb.shape[:2], np.uint16)
    coverage[:, 32:] = 65535
    for name, field in (("master", rgb), ("original", original), ("valid", coverage)):
        tifffile.imwrite(tmp_path / f"{name}.tif", field)
    result = {"master": str(tmp_path / "master.tif"), "local_base": {
        "original": str(tmp_path / "original.tif"), "original_coverage": str(tmp_path / "valid.tif")}}
    ((x, y, _, _), patch), = smooth_preview.prepare_eraser(
        result, (_stroke([(20, 40), (45, 40)]),), profile, DisplayTarget())
    assert patch.pixelColor(24-x, 40-y).alpha() == 0
    assert patch.pixelColor(40-x, 40-y).alpha() == 255
