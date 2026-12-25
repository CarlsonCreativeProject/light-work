from threading import Event

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QImage

from StudioBackdrop.app import quick_render, smooth_preview
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.display import DisplayTarget, preview_pixels, srgb_profile, tile_image
from StudioBackdrop.app.quick_render import _region, _render_local, render_regions
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke
from StudioBackdrop.app.views import RetouchCanvas
from StudioBackdrop.tests.test_window import open_review, render_review_fixture
from StudioBackdrop.tests.test_strokes import click_source


def test_new_remove_protection_and_history(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_mode("clean")
    view.retouch.set_tool("remove")
    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    button = view.retouch.protect_remove
    assert button.isVisible() and not button.isChecked()
    button.click()
    click_source(view, qtbot, 15, 23)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: bool(view.state["photos"]["B"]["job"].get("repair_edits")))
    button.click()
    saved, = view.state["photos"]["B"]["job"]["repair_edits"]
    assert saved["protect_subject"] is True and saved["remove_engine"].startswith("adaptive-")
    view.retouch.set_tool("smooth")
    assert not button.isVisible()


def render_protected_fixture(job, attempt, stage):
    result = render_review_fixture(job, attempt, stage)
    path = attempt / "subject.tif"
    subject = np.zeros((48, 64), np.uint16)
    subject[:, :26] = 65535
    subject[:, 26:30] = 1
    tifffile.imwrite(path, subject)
    return {**result, "native_masks": {"subject": str(path)}}


def test_remove_draft_protection_repaints_and_matches_the_applied_mask(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app import general_remove, remove_reconstruct
    from StudioBackdrop.app.masks import remove_coverage

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_protected_fixture)
    result = view.state["photos"]["B"]["result"]
    rgb = tifffile.imread(result["master"])
    subject = tifffile.imread(result["native_masks"]["subject"])
    qtbot.keyClick(view.grid, Qt.Key.Key_J)
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.input_enabled and canvas._brush_subject is not None
                    and not canvas._brush_subject.isNull() and canvas.displayed_path is not None)
    canvas.zoom_at(QPointF(canvas.rect().center()), 8)
    qtbot.waitUntil(lambda: canvas.displayed_path is not None and canvas.input_enabled)
    baseline = canvas.grab().toImage()
    button = view.retouch.protect_remove

    def viewport(x):
        return canvas.source_transform.map(QPointF(x + .5, 23.5)).toPoint()

    def read(image, x):
        return image.pixelColor((QPointF(viewport(x)) * image.devicePixelRatio()).toPoint())

    start = viewport(30)
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    live = canvas.grab().toImage()
    assert read(live, 21) != read(baseline, 21)
    button.click()
    protected = canvas.grab().toImage()
    assert read(protected, 21) == read(baseline, 21)
    assert read(protected, 28) == read(baseline, 28)
    assert read(protected, 36) != read(baseline, 36)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start)
    key = view._draft_key()
    strokes = view.pending_strokes.get(key)
    assert len(strokes) == 1
    button.click()
    assert read(canvas.grab().toImage(), 28) != read(baseline, 28)
    button.click()
    assert view.pending_strokes.get(key) == strokes
    assert read(canvas.grab().toImage(), 28) == read(baseline, 28)
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: bool(view.state["photos"]["B"]["job"].get("repair_edits")))
    edit, = view.state["photos"]["B"]["job"]["repair_edits"]
    assert edit["protect_subject"] is True

    # Keep the repair deterministic while exercising the real protection gate.
    def recolor(image, painted, *_args, **_kwargs):
        result = image.copy()
        result[painted] = 48000
        return result

    monkeypatch.setattr(remove_reconstruct, "reconstruct", recolor)
    weight = remove_coverage(subject.shape, edit["strokes"])
    result = general_remove.apply(rgb, subject, {}, edit, weight)
    for x in (21, 28, 36):
        assert bool(np.any(result[23, x] != rgb[23, x])) == (read(protected, x) != read(baseline, x))


def test_new_strokes_version_only_new_edits():
    drafts = PendingStrokes()
    for tool in ("smooth", "remove"):
        key = DraftKey(("s", "p"), 2, "clean", tool)
        drafts.add(key, Stroke(((30, 31),), 18, 65, 40, 0))
        edit = drafts.take(key)
        if tool == "smooth":
            from StudioBackdrop.app.soften_background import ALGORITHM

            assert edit["adaptive_smooth"] and edit["smooth_algorithm"] == ALGORITHM
            assert "protect_subject" not in edit
        else:
            assert edit["protect_subject"] is False


def test_native_preview_respects_subject_eraser_and_source(tmp_path):
    image = np.full((500, 720, 3), 50000, np.uint16)
    image[202:300, 282:450] = 8000
    mask = np.zeros(image.shape[:2], np.uint16)
    mask[:, 335:337] = 1
    p, m = map(lambda name: str(tmp_path/name), ("rgb.tif", "mask.tif"))
    tifffile.imwrite(p, image, photometric="rgb", iccprofile=srgb_profile())
    tifffile.imwrite(m, mask)
    strokes = (Stroke(((290, 250), (430, 250)), 150, 65, 40, 0),
               Stroke(((310, 250),), 10, 100, 0, 0, True))
    ((left, top, w, h), preview), = smooth_preview.prepare(
        {"master": p, "native_masks": {"subject": m}}, strokes, srgb_profile(), DisplayTarget())
    assert preview.width() == w and preview.height() == h
    assert preview.pixelColor(335-left, 250-top).alpha() == 0
    assert preview.pixelColor(310-left, 250-top).alpha() == 0
    assert preview.pixelColor(401-left, 250-top).alpha() == 255
    assert np.array_equal(image, tifffile.imread(p))


@pytest.mark.parametrize("crop", [False, True])
def test_large_smooth_preview_matches_committed_native_pixels(tmp_path, crop, monkeypatch):
    y, x = np.indices((640, 1160))
    light = 45000 + 4*x - 3*y - 10000*np.exp(-((y - 330)/30)**2 - ((x - 760)/90)**2)
    rgb = np.rint(light[..., None] + [0, 350, 700]).astype(np.uint16)
    matte = np.zeros(light.shape, np.uint16)
    profile, target = srgb_profile(), DisplayTarget()
    p, m = (str(tmp_path / name) for name in ("rgb.tif", "matte.tif"))
    tifffile.imwrite(p, rgb, photometric="rgb", iccprofile=profile)
    tifffile.imwrite(m, matte)
    native = {"subject": m}
    result = {"master": p, "native_masks": native}
    frame = Frame.from_settings({"left": -120, "right": -100}, rgb.shape) if crop else None
    if frame:
        framed = str(tmp_path / "framed.tif")
        tifffile.imwrite(framed, frame.render(rgb, matte), photometric="rgb", iccprofile=profile)
        result.update(master=framed, source_master=p, source_native_masks=native, frame=frame.record)
    strokes = (Stroke(((550, 315), (648, 322), (806, 330), (756, 320), (940, 330)), 156, 85, 70, 0),)
    draft = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", "smooth")
    assert draft.add(key, strokes[0])
    base = {"rgb": rgb, "matte": matte, "surfaces": {}}
    edit = draft.take(key)
    full = render_regions(base, edit, 2)["patches"]
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 100_000)
    updates = render_regions(base, edit, 2)["patches"]
    committed = rgb.copy()
    for tile in updates.keys() | full.keys():
        region = _region(tile)
        committed[region] = updates[tile][0] if tile in updates else rgb[region]
        expected = full[tile][0] if tile in full else rgb[region]
        np.testing.assert_allclose(committed[region], expected, atol=1, rtol=0)
    patches = smooth_preview.prepare(result, strokes, profile, target)
    assert len(patches) > 1
    _assert_native_preview(patches, rgb, committed, profile, target)


def _assert_native_preview(patches, rgb, committed, profile, target, origin=(0, 0)):
    alpha = np.zeros(rgb.shape[:2], np.uint8)
    for (left, top, width, height), image in patches:
        left -= origin[0]
        top -= origin[1]
        region = np.s_[top:top+height, left:left+width]
        assert (image.width(), image.height()) == (width, height)
        actual = np.frombuffer(image.constBits(), np.uint8).reshape(height, width, 4)
        expected_image = tile_image(committed[region], profile, target).convertToFormat(QImage.Format.Format_RGBA8888)
        expected = np.frombuffer(expected_image.constBits(), np.uint8).reshape(height, width, 4)
        changed = actual[..., 3] != 0
        np.testing.assert_array_equal(actual[changed, :3], expected[changed, :3])
        alpha[region] = actual[..., 3]
    assert alpha.any()
    np.testing.assert_array_equal(alpha != 0, np.any(committed != rgb, axis=2))


@pytest.mark.parametrize("angle", [0, 5])
def test_legacy_smooth_rebuilds_expanded_margins_from_original_edge(tmp_path, angle):
    y, x = np.indices((300, 420))
    light = 44000 + 7*x - 3*y - 9000*np.exp(-((y - 235)/15)**2 - (x/95)**2)
    rgb = np.rint(light[..., None] + [0, 250, 500]).astype(np.uint16)
    matte = np.zeros(x.shape, np.uint16)
    frame = Frame.from_settings({"left": 60, "angle": angle}, rgb.shape)
    framed = frame.render(rgb, matte)
    profile = srgb_profile()

    def save(name, data):
        path = tmp_path / f"{name}.tif"
        options = (dict(photometric="rgb", iccprofile=profile) if data.ndim == 3
                   else dict(photometric="minisblack"))
        tifffile.imwrite(path, data, **options)
        return str(path)

    master = save("source", rgb)
    mask = save("matte", matte)
    framed_mask = save("framed-matte", frame.matte(matte))
    diagnostics = tmp_path / "metrics.json"
    diagnostics.write_text("{}")
    layers = dict(subject=mask, floor=mask, shadow=mask)
    result = {
        "frame": frame.record, "master": save("framed", framed), "source_master": master,
        "source_native_masks": layers, "source_masks": layers, "alpha": framed_mask,
        "native_masks": {key: framed_mask for key in layers},
        "masks": {key: framed_mask for key in layers}, "warnings": [],
        "diagnostics": str(diagnostics), "fixed_extension": True,
    }
    stroke = Stroke(((105, 235), (0, 235)), 37, 65, 85, 0)
    edit = dict(kind="smooth_background", adaptive_smooth=True, strokes=[stroke.record()])
    previews = []
    base = {"result": result, "original": master, "plate": master, "pyramid": {}}
    revised = _render_local({"revision": 2}, tmp_path / "smooth", None, previews.append, base, [edit], None)
    output = tifffile.imread(revised["master"])
    updated_source = tifffile.imread(revised["source_master"])
    assert np.any(rgb[235, 0] != updated_source[235, 0])
    expected = frame.render(updated_source, matte)
    np.testing.assert_array_equal(output, expected)
    assert np.any(output[:, :24] != framed[:, :24])
    preview, = previews
    np.testing.assert_array_equal(tifffile.imread(preview["preview"]), preview_pixels(expected, 1024))


@pytest.mark.parametrize("angle", [0, 5])
@pytest.mark.parametrize("tool", ["smooth", "remove"])
def test_paint_in_expanded_margin(tmp_path, qtbot, angle, tool):
    y, x = np.indices((220, 300))
    light = 43000 + 9*x - 3*y - 11000*np.exp(-((y - 166)/13)**2 - (x/75)**2)
    rgb = np.rint(light[..., None] + [0, 250, 500]).astype(np.uint16)
    matte = np.zeros(x.shape, np.uint16)
    frame = Frame.from_settings({"left": 80, "angle": angle}, rgb.shape)
    framed = frame.render(rgb, matte)
    profile = srgb_profile()

    def save(name, data):
        path = tmp_path / f"{name}.tif"
        if data.ndim == 3:
            tifffile.imwrite(path, data, photometric="rgb", iccprofile=profile)
        else:
            tifffile.imwrite(path, data, photometric="minisblack")
        return str(path)

    source = save("source", rgb)
    alpha = save("matte", matte)
    framed_alpha = save("framed-matte", frame.matte(matte))
    diagnostics = tmp_path / "metrics.json"
    diagnostics.write_text("{}")
    layers = dict(subject=alpha, floor=alpha, shadow=alpha)
    framed_layers = {key: framed_alpha for key in layers}
    result = {
        "frame": frame.record, "master": save("framed", framed), "source_master": source,
        "source_native_masks": layers, "source_masks": layers, "alpha": framed_alpha,
        "native_masks": framed_layers, "masks": framed_layers, "warnings": [],
        "diagnostics": str(diagnostics), "fixed_extension": True,
    }
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(650, 450)
    canvas.brush_enabled = True
    canvas.set_brush_options(dict(size=50, strength=100, softness=65), tool=tool)
    canvas.set_source(("session", "photo"), 1, result["master"],
                      tile_image(framed, profile, DisplayTarget()), QImage(), frame=frame, use_tiles=False)
    canvas.show()
    start = canvas.source_transform.map(canvas.framed_point(QPointF(-40, 166))).toPoint()
    finish = canvas.source_transform.map(canvas.framed_point(QPointF(12, 166))).toPoint()
    with qtbot.waitSignal(canvas.brush_finished) as signal:
        qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
        qtbot.mouseMove(canvas, pos=finish)
        qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=finish)
    stroke, = signal.args
    assert stroke.points[0][0] == pytest.approx(-40, abs=1)
    assert stroke.points[-1][0] == pytest.approx(12, abs=1)
    if tool == "smooth":
        speculative = smooth_preview.prepare(result, (stroke,), profile, DisplayTarget())
        assert speculative
    probe = start + QPoint(0, -8)
    unpainted = canvas.grab().toImage().pixelColor(probe)
    canvas.set_pending_brush((stroke,))
    assert canvas.grab().toImage().pixelColor(probe) != unpainted
    with qtbot.waitSignal(canvas.brush_finished) as signal:
        qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier, pos=start)
    eraser, = signal.args
    draft = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", tool)
    assert draft.add(key, stroke, clip=canvas.brush_bounds)
    assert draft.add(key, eraser, clip=canvas.brush_bounds)
    canvas.set_pending_brush(draft.get(key))
    assert canvas.grab().toImage().pixelColor(probe) == unpainted

    assert draft.undo(key)
    edit = draft.take(key)
    edit[f"{tool}_extension"] = True
    previews = []
    base = {"result": result, "original": source, "plate": source, "pyramid": {}}
    revised = _render_local({"revision": 2}, tmp_path / "painted", None, previews.append, base, [edit], None)
    output = tifffile.imread(revised["master"])
    if tool == "smooth" and not angle:
        _assert_native_preview(speculative, framed, output, profile, DisplayTarget(), (frame.x, frame.y))
    # The brush crosses the true photo boundary. Both sides change and the
    # unaffected top of the generated canvas retains its exact original pixels.
    for sample in (QPointF(-40, 166), QPointF(5, 166)):
        displayed = canvas.framed_point(sample).toPoint()
        assert np.any(output[displayed.y(), displayed.x()] != framed[displayed.y(), displayed.x()])
    np.testing.assert_array_equal(output[:120], framed[:120])
    if tool == "remove" and not angle:
        from StudioBackdrop.app.masks import remove_coverage

        translated = {**stroke.record(), "points": np.asarray(stroke.points) - (frame.x, frame.y)}
        footprint = remove_coverage(output.shape[:2], [translated], explicit_closure=True)
        np.testing.assert_array_equal(output[footprint == 0], framed[footprint == 0])
    assert np.any(tifffile.imread(revised["source_master"])[166, 5] != rgb[166, 5])
    preview, = previews
    np.testing.assert_array_equal(tifffile.imread(preview["preview"]), preview_pixels(output, 1024))

    second = dict(edit, strokes=[Stroke(((-40, 176),), 25, 80, 65, 0).record()])
    increment = _render_local({"revision": 3}, tmp_path / "increment", None, None, base,
                              [edit, second], revised)
    replay = _render_local({"revision": 3}, tmp_path / "replayed", None, None, base,
                           [edit, second], None)
    assert np.any(tifffile.imread(increment["master"]) != output)
    np.testing.assert_array_equal(tifffile.imread(increment["master"]), tifffile.imread(replay["master"]))
    if angle:
        # A prior source-only retouch keeps the existing generated margin.
        # Opening that snapshot before Smooth must match replaying both edits.
        original = rgb.copy()
        original[136:187, :10] += 1600
        base["original"] = save("original", original)
        erase = dict(kind="eraser", weighted_erase=True,
                     strokes=[Stroke(((0, 165),), 18, 100, 0, 0).record()])
        for fixed in (True, False):
            result["fixed_extension"] = fixed
            group = tmp_path / str(fixed)
            erased = _render_local({"revision": 2}, group / "eraser", None, None, base, [erase], None)
            increment = _render_local({"revision": 3}, group / "eraser-increment", None, None, base,
                                      [erase, edit], erased)
            replay = _render_local({"revision": 3}, group / "eraser-replay", None, None, base,
                                   [erase, edit], None)
            np.testing.assert_array_equal(tifffile.imread(increment["master"]), tifffile.imread(replay["master"]))


@pytest.mark.parametrize("angle", [0, 5])
@pytest.mark.parametrize("tool", ["smooth", "remove"])
def test_margin_only_paint_survives_crop_reset_and_undo(tmp_path, angle, tool):
    from StudioBackdrop.app.history import update_job
    from StudioBackdrop.app.quick_render import render_revision
    from StudioBackdrop.tests.test_worker import make_job

    y, x = np.indices((170, 230))
    light = 43300 + 9*x - 2*y - 11900*np.exp(-((y - 122)/15)**2 - (x/60)**2)
    rgb = np.rint(light[..., None] + [0, 250, 500]).astype(np.uint16)
    profile = srgb_profile()
    job = make_job(tmp_path, rgb, profile=profile)
    mask = tmp_path / "subject.tif"
    tifffile.imwrite(mask, np.zeros(x.shape, np.uint16))
    job.update(foreground_mask=str(mask), floor_start=.8, backdrop_box=[0, 0, 229, 169],
               frame_settings=dict(left=76, angle=angle))
    baseline = render_revision(job, tmp_path / "baseline", None)
    source = tifffile.imread(baseline["source_master"])
    stroke = Stroke(((-40, 122),), 24, 90, 40, 0)
    draft = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", tool)
    assert draft.add(key, stroke)
    edit = draft.take(key)
    edit[f"{tool}_extension"] = True
    painted_job = update_job(dict(job, revision=2), [edit])
    painted = render_revision(painted_job, tmp_path / "painted", None, baseline)
    output = tifffile.imread(painted["master"])
    assert np.any(output != tifffile.imread(baseline["master"]))
    np.testing.assert_array_equal(tifffile.imread(painted["source_master"]), source)
    reset_job = dict(painted_job, revision=3)
    del reset_job["frame_settings"]
    reset = render_revision(reset_job, tmp_path / "frame-reset" / "reset", None, painted)
    np.testing.assert_array_equal(tifffile.imread(reset["master"]), source)
    restored = render_revision(dict(painted_job, revision=4), tmp_path / "frame-undo" / "restored", None, reset)
    np.testing.assert_array_equal(tifffile.imread(restored["master"]), output)


def test_preview_hidden_until_enter_and_stale_results_discarded(qtbot, monkeypatch):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._source = type("Fixture", (), {"profile": b""})()
    worker = smooth_preview.SmoothPreview(canvas)
    entered, release = Event(), Event()

    def prepare(result, strokes, *_, cancel):
        entered.set()
        assert release.wait(4)
        assert cancel.is_set() == (strokes == (1,))
        return [(strokes, QImage())]

    monkeypatch.setattr(smooth_preview, "prepare", prepare)
    key = DraftKey(("session", "photo"), 1, "clean", "smooth")
    base = {"master": "fixture", "native_masks": {"subject": "mask"}}
    try:
        worker.stage(key, (1,), base)
        assert entered.wait(2)
        worker.stage(key, (1, 2), base)
        release.set()
        qtbot.waitUntil(lambda: bool(worker.patches))
        assert not canvas.smooth_patches
        worker.submit(key, (1, 2), base)
        assert canvas.smooth_patches[1][0][0] == (1, 2)
        worker.clear()
        assert not canvas.smooth_patches
    finally:
        release.set()
        worker.close()
        canvas._source = None
