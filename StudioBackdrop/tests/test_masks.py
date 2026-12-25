import numpy as np

from StudioBackdrop.app.masks import apply_mask
from StudioBackdrop.app.review import reduce


def test_feather():
    before = np.ones((24, 32), np.float32)
    edit = {
        "kind": "brush", "mask": "subject", "operation": "subtract",
        "points": [[4, 12, 1], [28, 12, 1]], "size": 8, "softness": .5,
        "opacity": .5, "flow": 1,
        "selection": {"points": [[8, 7], [23, 7], [23, 17], [8, 17]], "feather": 3},
    }
    job = {"session_id": "s", "catalog_id": "c", "photo_id": "a", "revision": 1}
    state = reduce({}, {"type": "initialize", "jobs": [job]})

    def dispatch(state, action, **fields):
        job = state["photos"]["a"]["job"]
        return reduce(state, {**job, **fields, "type": action})

    def matte(state):
        matte = before
        for item in state["photos"]["a"]["job"].get("mask_edits", ()):
            if item["visible"]:
                matte = apply_mask(matte, item)
        return matte

    edited = dispatch(state, "edit", mask_change={"action": "add", "edit": edit})
    after = matte(edited)
    outside = np.ones(before.shape, bool)
    outside[7:18, 8:24] = False
    assert np.array_equal(after[outside], before[outside]) and 0 < after[12, 15] < 1
    assert after[12, 8] > after[12, 15]
    undone = dispatch(edited, "undo", mask_history=True)
    redone = dispatch(undone, "edit", mask_change={"action": "redo"})
    assert np.array_equal(matte(undone), before) and np.array_equal(matte(redone), after)
    assert redone["photos"]["a"]["job"]["revision"] == 4


def test_render_revision_changes_the_rotated_master(tmp_path):
    import cv2 as cv
    import imagecodecs
    from studio_backdrop import image_io

    from StudioBackdrop.app.worker import render
    from StudioBackdrop.tests.test_worker import make_job

    y, x = np.mgrid[:96, :112]
    subject = (x - 50)**2 + (y - 45)**2 < 14**2
    rgb = np.full((96, 112, 3), 48000, np.uint16)
    rgb[subject] = [59000, 11000, 15000]
    rgb[68:79, 12:29] = [38000, 42000, 45000]
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    mask = tmp_path / "subject.png"
    cv.imencode(".png", subject.astype(np.uint8) * 255)[1].tofile(mask)
    job.update(foreground_mask=str(mask), floor_start=.65, backdrop_box=[0, 0, 111, 95])
    original = render(job, tmp_path / "original")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": original})
    state = reduce(state, {**job, "type": "approve"})
    edit = {
        "kind": "lasso", "mask": "subject", "operation": "subtract",
        "points": [(44, 40), (56, 40), (56, 50), (44, 50)], "feather": 2,
    }
    state = reduce(state, {**job, "type": "edit", "mask_change": {"action": "add", "edit": edit}})
    assert not state["approvals"]
    state = reduce(state, {"type": "complete", "result": original})
    assert state["photos"]["42"]["status"] == "Pending"
    edited_job = state["photos"]["42"]["job"]
    result = render(edited_job, tmp_path / "edited")
    alpha = image_io.mask(result["alpha"], subject.shape)
    changes = image_io.mask(result["masks"]["changes"], subject.shape)
    master = image_io.read(result["master"]).rgb
    assert 0 < alpha[45, 44] < 1
    assert alpha[45, 50] == 0 and changes[45, 50] == 1
    assert changes[35, 50] == 0
    assert set(result["masks"]) == {
        "subject", "backdrop", "floor", "transition", "exterior", "shadow", "changes",
    }
    unmodified = subject & (changes == 0)
    assert np.array_equal(master[unmodified], rgb[unmodified])
    assert np.array_equal(image_io.read(original["master"]).rgb[45, 50], rgb[45, 50])
    assert not np.array_equal(master[45, 50], rgb[45, 50])


def test_retouch_brush_uses_source_coordinates(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from StudioBackdrop.tests.test_window import open_review

    window = open_review(tmp_path, qtbot, monkeypatch)
    window.resize(960, 650)
    window.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: window.state["photos"]["B"]["result"] is not None)
    qtbot.waitUntil(lambda: window.canvas._source is not None)
    window.retouch.set_mode("refine")
    window.retouch.set_tool("smooth_mask")
    start = window.canvas.source_transform.map(QPointF(11, 12)).toPoint()
    end = window.canvas.source_transform.map(QPointF(35, 28)).toPoint()
    size = window.retouch.tool_values()["size"]
    qtbot.keyClick(window.canvas, Qt.Key.Key_BracketRight)
    assert window.retouch.tool_values()["size"] > size
    qtbot.mousePress(window.canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseRelease(window.canvas, Qt.MouseButton.LeftButton, pos=end)
    assert window.state["photos"]["B"]["job"]["revision"] == 1
    qtbot.keyClick(window.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: window.state["photos"]["B"]["job"]["revision"] == 2)
    edit, = window.state["photos"]["B"]["job"]["repair_edits"]
    assert edit["kind"] == "smooth_mask"
    samples = edit["strokes"][0]["points"]
    assert np.allclose([samples[0], samples[-1]], [(11, 12), (35, 28)], atol=.4)
    qtbot.keyClick(window.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: window.state["photos"]["B"]["job"]["revision"] == 3)
    assert not window.state["photos"]["B"]["job"].get("repair_edits")
    assert window.width() <= 960 and window.height() <= 650


def test_pressure_flow_and_history_replacement():
    from StudioBackdrop.app.history import change

    before = np.zeros((30, 60), np.float32)
    edit = {
        "kind": "brush", "mask": "shadow", "operation": "add",
        "points": [[10, 15, .3], [50, 15, 1]], "size": 10, "softness": .2,
        "opacity": .6, "flow": .25,
    }
    edits, history = change([], {}, {"action": "add", "edit": edit})
    painted = apply_mask(before, edits[0])
    assert painted[15, 10] < painted[15, 50] < .6
    assert painted[12, 10] == 0 < painted[12, 50]
    replaced, history = change(edits, history, {
        "action": "replace", "edit": {**edits[0], "flow": 1}, "index": 0,
    })
    assert apply_mask(before, replaced[0])[15, 50] > painted[15, 50]
    deleted, history = change(replaced, history, {"action": "delete", "index": 0})
    assert deleted == []
    recovered, history = change(deleted, history, {"action": "undo"})
    redone, _ = change(recovered, history, {"action": "redo"})
    assert recovered == replaced and redone == deleted


def test_refine_outline_preserves_loaded_photo_tiles(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from StudioBackdrop.tests.test_window import open_review

    window = open_review(tmp_path, qtbot, monkeypatch)
    window.views["Retouch"].trigger()
    window.retouch.set_mode("refine")
    canvas = window.canvas
    qtbot.waitUntil(lambda: not canvas.image.isNull() and canvas._ants_timer.isActive())
    phase = canvas._ants_phase
    qtbot.waitUntil(lambda: canvas._ants_phase != phase)
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: bool(canvas._tiles) and canvas.displayed_revision == 1)
    pixel = canvas.source_transform.map(QPointF(32, 24)).toPoint()
    before = canvas.grab().toImage().pixelColor(pixel)
    qtbot.keyClick(canvas, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert not canvas._ants_timer.isActive()
    assert canvas.grab().toImage().pixelColor(pixel) == before
    window.retouch.set_mode("clean")
    window.retouch.set_mode("refine")
    assert canvas._ants_timer.isActive()


def test_low_pressure_interpolates_continuous_brush_coverage():
    empty = np.zeros((50, 200), np.float32)
    edit = {
        "kind": "brush", "operation": "add", "size": 200,
        "points": [(25, 25, .05), (175, 25, .05)],
    }
    painted = apply_mask(empty, edit)
    assert np.all(painted[25, 25:176] > 0)
    assert not np.any(painted[18])


def test_transition_coverage_changes_background_before_fractional_composite(tmp_path, monkeypatch):
    import cv2 as cv
    import imagecodecs
    from studio_backdrop import backdrop, color, image_io

    from StudioBackdrop.app import analysis
    from StudioBackdrop.app.worker import render
    from StudioBackdrop.tests.test_worker import make_job

    shape = (96, 112)
    rgb = np.full((*shape, 3), 54000, np.uint16)
    subject = np.zeros(shape, np.uint16)
    subject[:, 35:75] = 32768
    subject[:, 75:] = 65535
    mask = tmp_path / "subject.png"
    cv.imencode(".png", subject)[1].tofile(mask)

    configure = analysis.configuration

    def configuration(job, quality):
        quality, config = configure(job, quality)
        config.even_strength = 0
        config.grain_mode = "off"
        config.decontaminate = config.preserve_shadows = False
        return quality, config

    def clean(image, paper, excluded, config, preset, full_shape, metrics, *, edit_surfaces):
        height, width = paper.shape
        plate = np.full((height, width, 3), .2, np.float32)
        plate[47:50] = .5
        zeros = np.zeros(paper.shape, np.float32)
        floor, shadow = edit_surfaces(np.full_like(zeros, .25), zeros)
        metrics["sweep"] = {"method": "manual"}
        return plate, {
            "shadow": shadow, "shadow_lock": shadow, "valid": paper,
            "extended": plate, "low": plate, "defects": zeros.astype(bool),
            "floor": floor, "bend": np.full(width, .5),
        }

    monkeypatch.setattr(analysis, "configuration", configuration)
    monkeypatch.setattr(backdrop, "clean", clean)
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("srgb"))
    job.update(foreground_mask=str(mask), quality="Fast", backdrop_box=[0, 0, 111, 95])

    def output(name, operation=None):
        edited = job
        if operation:
            edited = {**job, "mask_edits": [{
                "kind": "lasso", "mask": "transition", "operation": operation,
                "points": [(5, 40), (106, 40), (106, 55), (5, 55)],
            }]}
        result = render(edited, tmp_path / name)
        master = image_io.read(result["master"]).rgb
        return master, color.decode(master.astype(np.float32) / 65535)

    _, baseline = output("baseline")
    for operation, sign in (("add", -1), ("subtract", 1)):
        master, edited = output(operation, operation)
        delta = edited - baseline
        assert sign * delta[48, 20, 0] > .02
        assert np.isclose(delta[48, 56, 0], .5 * delta[48, 20, 0], atol=1e-4)
        assert np.array_equal(master[:, 80], rgb[:, 80])
        assert np.array_equal(delta[25], np.zeros_like(delta[25]))


def test_red_alpha_display_persists_and_tracks_native_selection(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt
    from StudioBackdrop.app.preferences import Preferences
    from StudioBackdrop.tests.test_window import open_review
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_alpha_fixture)
    view.views["Retouch"].trigger()
    canvas = view.canvas
    toggle = view.retouch.selection_display
    qtbot.waitUntil(canvas._ants_timer.isActive)
    assert toggle.isVisible() and toggle.currentText() == "Marching Ants"
    toggle.setCurrentText("Red Alpha Mask")
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    assert not canvas._ants_timer.isActive()
    assert Preferences().load().red_alpha_mask
    assert canvas.overlay.pixelColor(10, 20).alpha() == 0
    assert canvas.overlay.pixelColor(32, 20).alpha() == 128
    assert canvas.overlay.pixelColor(50, 20).alpha() == 255
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: bool(canvas.displayed_mask))
    pic = canvas.grab().toImage()
    colors = [pic.pixelColor(canvas.source_transform.map(QPointF(x, 20)).toPoint()) for x in (10,32,50)]
    assert colors[0].red() < colors[1].red() < colors[2].red()
    row = view.state["photos"][view.active_id]
    view.before.click()
    qtbot.waitUntil(lambda: canvas.displayed_path == row["job"]["input"])
    assert not canvas.overlay_visible
    view.before.click()
    qtbot.waitUntil(lambda: canvas.displayed_path == row["result"]["master"]
                    and canvas.displayed_mask == row["result"]["native_masks"]["subject"])
    assert canvas.overlay_visible
    view.retouch.set_mode("clean")
    assert not toggle.isVisible() and not canvas.overlay_visible
    view.retouch.set_mode("refine")
    assert canvas.overlay_visible
    qtbot.keyClick(canvas, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    assert not canvas.overlay_visible
    toggle.setCurrentIndex(0)
    qtbot.waitUntil(canvas._ants_timer.isActive)
    assert not Preferences().load().red_alpha_mask


def render_alpha_fixture(job, attempt, stage_callback):
    import tifffile
    from StudioBackdrop.tests.test_window import render_review_fixture
    result = render_review_fixture(job, attempt, stage_callback)
    alpha = np.zeros((48,64), np.uint16)
    alpha[:,20:44] = 32768
    alpha[:,44:] = 65535
    path = attempt / "alpha.tif"
    tifffile.imwrite(path, alpha)
    result.update(alpha=str(path), native_masks={"subject": str(path)})
    return result


def test_o_toggles_both_displays_across_retouch_tools(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_alpha_fixture)
    canvas = view.canvas
    qtbot.keyClick(view.grid, Qt.Key.Key_O)
    assert view.current_view == "Retouch"
    qtbot.waitUntil(lambda: not canvas.image.isNull())
    assert not canvas.overlay_visible and not canvas._ants_timer.isActive()
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    controls = view.retouch
    qtbot.waitUntil(canvas._ants_timer.isActive)

    for red in (False, True):
        controls.selection_display.setCurrentIndex(int(red))

        def shown():
            return canvas.overlay_visible if red else canvas._ants_timer.isActive()

        for tool in ("smooth_mask", "refine_mask", "soften_mask", "lasso", "polygonal_lasso"):
            controls._tool_actions[tool].trigger()
            qtbot.waitUntil(shown)
            qtbot.keyClick(canvas, Qt.Key.Key_O)
            assert not canvas.overlay_visible and not canvas._ants_timer.isActive()
            view._refresh_detail()
            assert not shown()
            qtbot.keyClick(canvas, Qt.Key.Key_O)
            qtbot.waitUntil(shown)
            assert controls.tool == tool
            qtbot.keyClick(canvas, Qt.Key.Key_O)
        controls._tool_actions["polygonal_lasso"].trigger()
        qtbot.waitUntil(shown)
        for tool in ("smooth", "remove", "eraser"):
            controls.set_tool(tool)
            assert not shown()
            qtbot.keyClick(canvas, Qt.Key.Key_O)
            qtbot.waitUntil(shown)
            assert controls.tool == tool
            qtbot.keyClick(canvas, Qt.Key.Key_O)
            assert not shown()
        controls.set_tool("smooth_mask")
        qtbot.waitUntil(shown)
        assert controls.selection_display.currentIndex() == int(red)


def test_overlay_toggle_keeps_current_draft_until_switching_tools(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_alpha_fixture)
    view.views["Retouch"].trigger()
    canvas = view.canvas
    view.retouch.selection_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas.rect().center())
    key = view._draft_key()
    draft = view.pending_strokes.get(key)
    assert draft
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    assert not canvas.overlay_visible and view.pending_strokes.get(key) == draft
    view.retouch.set_tool("polygonal_lasso")
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    qtbot.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=canvas.rect().center())
    points = list(canvas.selection_points)
    assert points
    for visible in (False, True):
        qtbot.keyClick(canvas, Qt.Key.Key_O)
        assert canvas.overlay_visible == visible
        assert list(canvas.selection_points) == points
    assert not view.pending_strokes.get(key)


def test_overlay_shortcut_zoom_and_rebinding(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_alpha_fixture)
    view.views["Retouch"].trigger()
    canvas = view.canvas
    view.retouch.selection_display.setCurrentIndex(1)
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    canvas.toggle_zoom()
    qtbot.waitUntil(lambda: bool(canvas.displayed_mask))
    zoom = canvas.zoom_percent
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    qtbot.waitUntil(lambda: canvas.displayed_mask is None)
    assert not canvas.overlay_visible and canvas.zoom_percent == zoom
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    qtbot.waitUntil(lambda: bool(canvas.displayed_mask))
    assert canvas.overlay_visible and canvas.zoom_percent == zoom
    assert view.set_shortcut("overlay", "V")
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    assert canvas.overlay_visible
    qtbot.keyClick(canvas, Qt.Key.Key_V)
    assert not canvas.overlay_visible
    qtbot.keyClick(canvas, Qt.Key.Key_B)
    qtbot.waitUntil(lambda: canvas.overlay_visible)


def test_shift_o_switches_and_remembers_selection_display(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import Qt
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_alpha_fixture)
    shift = Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(view.grid, Qt.Key.Key_O, shift)
    assert view.current_view == "Retouch"
    canvas = view.canvas
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    assert view.retouch.selection_display.currentText() == "Red Alpha Mask"
    assert view.preferences.load().red_alpha_mask
    qtbot.keyClick(canvas, Qt.Key.Key_O)
    assert not canvas.overlay_visible
    assert view.preferences.load().red_alpha_mask
    qtbot.keyClick(canvas, Qt.Key.Key_O, shift)
    qtbot.waitUntil(canvas._ants_timer.isActive)
    assert view.retouch.selection_display.currentText() == "Marching Ants"
    assert not view.preferences.load().red_alpha_mask
    qtbot.keyClick(canvas, Qt.Key.Key_O, shift)
    qtbot.waitUntil(lambda: canvas.overlay_visible)
    assert view.retouch.selection_display.currentText() == "Red Alpha Mask"
    assert view.preferences.load().red_alpha_mask
