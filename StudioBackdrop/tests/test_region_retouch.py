import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt

from StudioBackdrop.app.repairs import repair
from StudioBackdrop.tests.test_repairs import unmasked_review
from StudioBackdrop.tests.test_window import open_review


@pytest.mark.parametrize("kind", ["smooth", "remove_shadow"])
def test_selected_repair_stays_local_and_protects_subject(kind):
    rgb = np.full((72, 96, 3), 32000, np.uint16)
    rgb[26:47, 28:57] = 20000
    protected = np.zeros(rgb.shape[:2], np.float32)
    protected[:, 42:44] = 1
    rgb[:, 42:44] = [49000, 12000, 17000]
    operation = {
        "kind": kind, "target": {
            "kind": "lasso", "points": [(27, 25), (57, 25), (57, 47), (27, 47)],
        },
    }
    result = repair(rgb, {"subject": protected}, operation)
    outside = np.ones(rgb.shape[:2], bool)
    outside[25:48, 27:58] = False
    assert np.array_equal(result[outside | (protected == 1)], rgb[outside | (protected == 1)])
    assert 20000 < result[29, 31, 0] <= 32000


def test_remove_shadow_passes_continue_lifting_hard_selection():
    rgb = np.full((72, 96, 3), 32000, np.uint16)
    rgb[26:47, 28:57] = 20000
    edit = {
        "kind": "remove_shadow", "opacity": .75, "target": {
            "kind": "lasso", "points": [(27, 25), (57, 25), (57, 47), (27, 47)],
        },
    }
    first = repair(rgb, {}, edit)
    second = repair(first, {}, edit)
    assert 20000 < first[32, 35, 0] < second[32, 35, 0] < 32001


def point(view, x, y):
    return view.canvas.source_transform.map(QPointF(x, y)).toPoint()


def test_completed_background_groups_undo_one_at_a_time(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=unmasked_review)
    view._show_view("Retouch", start_id="B")
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    view.retouch.set_mode("clean")
    view.retouch.set_option("size", 8)

    def row():
        return view.state["photos"]["B"]

    def apply(tool, locations, revision):
        view.retouch.set_tool(tool)
        qtbot.waitUntil(lambda: view.canvas.input_enabled)
        for x, y in locations:
            qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=point(view, x, y))
        assert row()["job"]["revision"] == revision - 1
        qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: row()["job"]["revision"] == revision and row()["result"] is not None)

    apply("smooth", ((12, 17), (38, 16)), 2)
    apply("remove", ((45, 28),), 3)
    assert [edit["kind"] for edit in row()["job"]["repair_edits"]] == [
        "smooth_background", "remove_background",
    ]
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 4)
    first, = row()["job"]["repair_edits"]
    assert first["kind"] == "smooth_background" and len(first["strokes"]) == 2
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 5)
    assert not row()["job"].get("repair_edits")


@pytest.mark.parametrize("kind", ["smooth", "remove_shadow"])
def test_accepted_render_matches_full_resolution_preview(tmp_path, kind):
    import cv2
    import imagecodecs
    from studio_backdrop import image_io

    from StudioBackdrop.app.review import reduce
    from StudioBackdrop.app.worker import render, repair_preview
    from StudioBackdrop.tests.test_worker import make_job

    y, x = np.mgrid[:96, :112]
    subject = (x - 52)**2 + (y - 42)**2 <= 12**2
    rgb = np.full((96, 112, 3), 44000, np.uint16)
    rgb[32:54, 55:78] = 30000
    rgb[subject] = [59000, 11000, 15000]
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    matte = tmp_path / "subject.png"
    cv2.imwrite(str(matte), subject.astype(np.uint8) * 255)
    job.update(foreground_mask=str(matte), floor_start=.65, backdrop_box=[0, 0, 111, 95])
    base = render(job, tmp_path / "initial")
    operation = {
        "kind": kind, "target": {
            "kind": "brush_selection", "strokes": ({
                "operation": "add", "points": ((58, 42, 1), (77, 42, 1)),
                "size": 26, "softness": .3,
            },),
        },
    }
    preview = repair_preview(base, operation, tmp_path / "preview")
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": base})
    state = reduce(state, {**job, "type": "approve"})
    assert len(state["approvals"]) == 1
    state = reduce(state, {**job, "type": "edit", "mask_change": {"action": "add", "edit": operation}})
    assert not state["approvals"]
    accepted_job = state["photos"]["42"]["job"]
    accepted = render(accepted_job, tmp_path / "accepted")
    before = image_io.read(base["master"]).rgb
    after = image_io.read(accepted["master"]).rgb
    assert after.shape == before.shape == rgb.shape
    assert np.array_equal(after, image_io.read(preview).rgb)
    assert np.array_equal(after[subject | (x < 44) | (x > 91)], before[subject | (x < 44) | (x > 91)])
    assert not np.array_equal(after, before)

    state = reduce(state, {**accepted_job, "type": "undo", "mask_history": True})
    undone = render(state["photos"]["42"]["job"], tmp_path / "undone")
    assert np.array_equal(image_io.read(undone["master"]).rgb, before)


def test_brush_near_crop_edge_selects_only_visible_source():
    from StudioBackdrop.app.masks import _patch

    bounds, coverage = _patch((48, 64), {
        "kind": "brush_selection", "clip": (10, 8, 55, 42),
        "strokes": ({"operation": "add", "points": ((10, 19, 1),), "size": 16},),
    })
    assert bounds[1].start == 10
    assert coverage[19 - bounds[0].start, 0] == 1


def test_selection_along_frame_edge_preserves_generated_extension(tmp_path):
    import cv2
    import imagecodecs
    from studio_backdrop import image_io

    from StudioBackdrop.app.worker import render, repair_preview
    from StudioBackdrop.tests.test_worker import make_job

    rgb = np.full((68, 84, 3), 42000, np.uint16)
    rgb[25:44, :13] = 23000
    job = make_job(tmp_path, rgb, profile=imagecodecs.cms_profile("adobergb"))
    matte = tmp_path / "subject.png"
    cv2.imwrite(str(matte), np.zeros(rgb.shape[:2], np.uint8))
    job.update(foreground_mask=str(matte), floor_start=.75, backdrop_box=[0, 0, 83, 67],
               frame_settings={"left": 16})
    initial = render(job, tmp_path / "first")
    operation = {"kind": "smooth", "target": {
        "kind": "lasso", "points": [(0, 20), (15, 20), (15, 47), (0, 47)],
    }}
    preview = repair_preview(initial, operation, tmp_path / "preview")
    accepted = render({**job, "repair_edits": [operation]}, tmp_path / "accepted")
    before = image_io.read(initial["master"]).rgb
    after = image_io.read(accepted["master"]).rgb
    assert np.array_equal(after, image_io.read(preview).rgb)
    assert np.array_equal(before[:, :16], after[:, :16])
    assert np.any(before[20:48, 16:32] != after[20:48, 16:32])


def test_keep_later_waits_for_submitted_stroke_checkpoint(tmp_path, qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from StudioBackdrop.app.recovery import recover

    view = open_review(tmp_path, qtbot, monkeypatch, renderer=unmasked_review)
    view._managed = True
    view._show_view("Retouch", start_id="B")
    view.retouch.set_mode("clean")
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=point(view, 12, 17))
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    view.close()
    try:
        dialog = view._close_dialog
        keep = next(button for button in dialog.buttons() if button.text() == "Keep for Later")
        assert not keep.isEnabled()
        assert "submitted" in dialog.informativeText().lower()
        qtbot.waitUntil(keep.isEnabled, timeout=8000)
        keep.click()
        assert not view.isVisible()
        job = view.state["photos"]["B"]["job"]
        reopened = recover(view._root, job["catalog_id"])
        checkpoint = next(row["checkpoint"] for row in reopened if row["job"]["photo_id"] == "B")
        assert len(checkpoint["job"]["repair_edits"]) == 1
    finally:
        if view.isVisible():
            if view._close_dialog:
                view._close_dialog.button(QMessageBox.StandardButton.Cancel).click()
            view._managed = False


def render_smooth_failure(job, attempt, stage_callback):
    from pathlib import Path

    from PIL import Image

    from StudioBackdrop.app.history import RevisionStore
    from StudioBackdrop.app.quick_render import render_revision
    from StudioBackdrop.app.sampling import InvalidSample
    from StudioBackdrop.app.scratch import ScratchStore

    if any(stroke["radius"] >= 20 for edit in job.get("repair_edits", ()) for stroke in edit["strokes"]):
        raise InvalidSample(
            "Could not apply the local edit. "
            "The painted area needs more clean samples from the same backdrop surface. "
            "Try a smaller stroke that leaves nearby clean backdrop visible."
        )
    root = Path(job["input"]).parent.parent
    matte = root / "limited-backdrop.png"
    if not matte.exists():
        coverage = np.full((48, 64), 255, np.uint8)
        coverage[17:31, 25:39] = 0
        Image.fromarray(coverage).save(matte)
    store = RevisionStore(root, scratch=ScratchStore(root, [root]))
    checkpoint = store.current(job["photo_id"])
    return render_revision(
        {**job, "foreground_mask": str(matte), "floor_start": .9,
         "backdrop_box": [0, 0, 63, 47], "quality": "Fast"},
        attempt, stage_callback, checkpoint["result"] if checkpoint else None,
    )


def test_failed_smooth_restores_draft_and_redo(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_smooth_failure)
    view._show_view("Retouch", start_id="B")
    view.retouch.set_mode("clean")
    view.retouch.set_tool("smooth")
    view.retouch.set_option("softness", 0)

    def row():
        return view.state["photos"]["B"]

    baseline = row()["result"]["master"]

    def apply(size):
        view.retouch.set_option("size", size)
        qtbot.waitUntil(lambda: view.canvas.input_enabled)
        qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=point(view, 32, 24))
        qtbot.keyClick(view.canvas, Qt.Key.Key_Return)

    apply(4)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]), timeout=8000)
    redo_master = row()["result"]["master"]
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and view.redo_action.isEnabled())
    assert row()["result"]["master"] == baseline

    status = view.statusBar()
    normal_height = status.height()
    assert view.photo_metadata.isVisible()
    apply(40)
    qtbot.waitUntil(lambda: row()["job"]["revision"] >= 4 and row()["result"] is not None
                    and view.canvas.input_enabled, timeout=8000)
    assert row()["result"]["master"] == baseline
    assert view.pending_strokes.get(view._draft_key())
    assert status.currentMessage() == "Not enough clean pixels. Try a smaller stroke."
    assert "needs more clean samples" in status.toolTip()
    assert status.accessibleDescription() == status.toolTip()
    assert not view.photo_metadata.isVisible()
    assert status.height() == normal_height
    assert not view.redo_action.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Escape)
    assert view.photo_metadata.isVisible()
    assert status.toolTip() == ""
    assert status.height() == normal_height
    assert view.redo_action.isEnabled()
    view.redo_action.trigger()
    qtbot.waitUntil(lambda: row()["result"]["master"] == redo_master)


def test_smooth_can_cover_the_whole_background():
    from StudioBackdrop.app.quick_render import render_regions

    rgb = np.full((56, 64, 3), 30000, np.uint16)
    rgb[:, 32:] = 40000
    matte = np.zeros(rgb.shape[:2], np.uint16)
    base = {"rgb": rgb, "matte": matte, "surfaces": {}}
    edit = {
        "kind": "smooth_background", "smooth_algorithm": 2, "adaptive_smooth": True,
        "strokes": [{"points": [[32, 28]], "radius": 100, "strength": 100, "softness": 0}],
    }
    (pixels, coverage), = render_regions(base, edit, 2)["patches"].values()
    assert np.all(pixels[:, :32] > 30000)
    assert np.all(pixels[:, 32:] < 40000)
    np.testing.assert_array_equal(coverage, matte)
