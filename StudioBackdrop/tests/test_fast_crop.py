from pathlib import Path
from time import monotonic, sleep
import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from StudioBackdrop.app import worker, quick_render
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.crop import CropEditor
from StudioBackdrop.app import protocol, review, window
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.app.views import CARD
from StudioBackdrop.tests.test_crop_workflow import render_crop_fixture
from StudioBackdrop.tests.test_original_jobs import verified_original_fixture
from StudioBackdrop.tests.test_scheduler import publish
from StudioBackdrop.tests.test_window import open_review
from StudioBackdrop.tests.test_quick_render import _fixture, rotated_scene


def test_only_frame_changes_reuse_verified_scene(tmp_path, rotated_scene, monkeypatch):
    job = _fixture(tmp_path, rotated_scene)
    render = quick_render.render_revision
    previous = render(job, tmp_path / "first", None)
    for n, settings in enumerate([{"left": -30}, {"right": 55}, {"angle": 6}, {}], 2):
        edit = dict(job, frame_settings=settings, revision=n)
        expected = render(edit, tmp_path / f"cold{n}", None)
        with monkeypatch.context() as patch:
            patch.setattr(worker.pipeline, "process", lambda *a, **kw: pytest.fail("reanalyzed"))
            previous = render(edit, tmp_path / f"warm{n}", None, previous)
        assert previous["revision"] == n
        assert previous["warnings"] == expected["warnings"]
        assert previous.get("frame") == expected.get("frame")
        for key in ["master", "alpha"]:
            np.testing.assert_array_equal(tifffile.imread(previous[key]), tifffile.imread(expected[key]))
        for k, p in expected["native_masks"].items():
            np.testing.assert_array_equal(tifffile.imread(previous["native_masks"][k]), tifffile.imread(p))
        assert worker._tiff_format(Path(previous["master"])) == worker._tiff_format(Path(expected["master"]))


def test_crop_rejects_stale_cache(tmp_path, rotated_scene, monkeypatch):
    job = _fixture(tmp_path, rotated_scene)
    render = quick_render.render_revision
    first = render(job, tmp_path / "first", None)
    def cold(*a, **kw):
        raise RuntimeError("cold")
    monkeypatch.setattr(worker, "render", cold)
    edit = dict(job, frame_settings={"top": 10}, revision=2)
    with pytest.raises(RuntimeError, match="cold"):
        render(dict(edit, surface_settings={"shadow_density": 0}), tmp_path / "second", None, first)
    Path(first["master"]).write_bytes(b"broken")
    with pytest.raises(RuntimeError, match="cold"):
        render(edit, tmp_path / "third", None, first)


def test_enter_shows_interior_crop_before_worker_reply(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch)
    v.views["Retouch"].trigger()
    v.crop_action.trigger()
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    editor.canvas.frame = Frame(8, 0, 48, 48, 64, 48)
    qtbot.keyClick(editor, Qt.Key.Key_Return)
    assert not editor.isVisible()
    assert v.canvas.crop_preview is not None
    v.canvas.grab()
    qtbot.waitUntil(lambda: v.canvas.crop_preview is None)
    job = v.state["photos"][v.active_id]["job"]
    assert not job["frame_settings"]
    assert job["committed_frames"][0]["settings"]["left"] == -8


def _held_crop_render(job, attempt, stage_callback):
    release = Path(job["input"]).parent / "finish-crop"

    def stage(name, seconds):
        stage_callback(name, seconds)
        entering_write = (name == "composite" and seconds is not None
                          or name == "write_verify" and seconds is None)
        if job["revision"] > 1 and entering_write:
            timeout = monotonic() + 10
            while not release.exists() and monotonic() < timeout:
                sleep(.01)
            if not release.exists():
                raise TimeoutError("Crop render was not released")

    return render_crop_fixture(job, attempt, stage)


@pytest.mark.parametrize("apply", [False, True])
def test_interior_crop_stays_visible_without_waiting_for_tiff(tmp_path, qtbot, monkeypatch, apply):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=_held_crop_render)
    v.views["Retouch"].trigger()
    row = lambda: v.state["photos"][v.active_id]
    photo = v.active_id
    release = Path(row()["job"]["input"]).parent / "finish-crop"
    original = tifffile.imread(row()["result"]["master"])
    try:
        v.crop_action.trigger()
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
        editor = QApplication.activeModalWidget()
        editor.canvas.frame = Frame(8, 0, 48, 48, 64, 48)
        if apply:
            qtbot.mouseClick(editor.apply_button, Qt.MouseButton.LeftButton)
            assert editor.done_button.isVisible() and editor.done_button.isEnabled()
            assert not editor.spinner.isActive() and not editor.notice.isActive()
            qtbot.mouseClick(editor.done_button, Qt.MouseButton.LeftButton)
        else:
            qtbot.keyClick(editor, Qt.Key.Key_Return)
        assert not editor.isVisible()
        assert v.canvas.crop_preview is not None
        qtbot.waitUntil(lambda: (photo, 2) in v._processing.running
                        and v._processing.running[photo, 2].label == "Verifying TIFF")
        assert not v.photo_status.text()
        assert not v.processing_bar.isVisible()
        assert not v.detail_approve_action.isEnabled()
        assert row()["result"] is None
        assert v.canvas.crop_preview is not None
    finally:
        release.touch()
    qtbot.waitUntil(lambda: v.canvas.crop_preview is None and bool(row()["result"]))
    np.testing.assert_array_equal(tifffile.imread(row()["result"]["master"]), original[:, 8:56])
    assert bool(row()["job"].get("frame_settings")) == apply
    assert bool(row()["job"].get("committed_frames")) != apply


@pytest.mark.parametrize("deferred,direct_grid", [(True, True), (True, False), (False, True), (False, False)])
def test_inward_crop_from_unedited_keeps_grid_preview_without_progress(tmp_path, qtbot, monkeypatch,
                                                                deferred, direct_grid):
    root, jobs = verified_original_fixture(tmp_path)
    job = jobs[0]
    incoming = root / "incoming/0.json"
    publish(incoming, job)
    job = review.original_job(protocol.read_job(protocol.prepare_job(incoming)), 2)
    result = (review.deferred_original_result(job) if deferred else
              render_crop_fixture(job, tmp_path / "subject-ready", None))
    recovered = [{"job": job, "status": "ready", "checkpoint": {"job": job, "result": result}}]
    monkeypatch.setattr(window, "SessionQueue", lambda path, parent, **kwargs:
                        SessionQueue(path, parent, renderer=_held_crop_render, **kwargs))
    v = window.ReviewWindow(root, recovered=recovered)
    qtbot.addWidget(v)
    v.show()
    photo = job["photo_id"]
    row = lambda: v.state["photos"][photo]
    item = lambda: v._items[photo]
    release = Path(job["input"]).parent / "finish-crop"
    try:
        qtbot.waitUntil(lambda: photo in v._items)
        v._show_view("Retouch", start_id=photo)
        v.crop_action.trigger()
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
        editor = QApplication.activeModalWidget()
        editor.canvas.frame = Frame(8, 0, 48, 48, 64, 48)
        if direct_grid:
            qtbot.keyClick(editor.canvas, Qt.Key.Key_G)
        else:
            qtbot.keyClick(editor.canvas, Qt.Key.Key_Return)
            qtbot.keyClick(v.canvas, Qt.Key.Key_G)
        assert v.current_view == "Grid"
        qtbot.waitUntil(lambda: (photo, 3) in v._processing.running)
        card = item().data(CARD)
        assert not v.processing_bar.isVisible()
        assert not card["active"] and photo not in v.grid._card_progress
        assert card["selection_preview"].size().width() == card["selection_preview"].size().height()
        assert not card["toggleable"] and not v.state["approvals"]
        v.grid.grab()
        normal_get = v.cache.get
        with monkeypatch.context() as delayed:
            delayed.setattr(v.cache, "get", lambda path, **options:
                            normal_get(path, **options) if options.get("detail") else None)
            release.touch()
            qtbot.waitUntil(lambda: bool(row()["result"]))
            assert item().data(CARD)["selection_preview"] == card["selection_preview"]
            assert item().data(CARD)["loading_path"]
    finally:
        release.touch()
    assert not v.processing_bar.isVisible() and photo not in v.grid._card_progress
    assert item().data(CARD)["toggleable"]
    v.grid.viewport().update()
    qtbot.waitUntil(lambda: item().data(CARD)["selection_preview"] is None)
    np.testing.assert_array_equal(tifffile.imread(row()["result"]["master"]),
                                  tifffile.imread(job["input"])[:, 8:56])


def test_grid_progress_stays_visible_for_other_work_during_inward_crop(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch, renderer=_held_crop_render)
    v._show_view("Retouch", start_id="B")
    release = Path(v.state["photos"]["B"]["job"]["input"]).parent / "finish-crop"
    try:
        v.crop_action.trigger()
        qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
        editor = QApplication.activeModalWidget()
        editor.canvas.frame = Frame(8, 0, 48, 48, 64, 48)
        qtbot.keyClick(editor.canvas, Qt.Key.Key_G)
        qtbot.waitUntil(lambda: ("B", 2) in v._processing.running)
        v._submit("edit", "A", surface_settings={"wall_smoothing": .2})
        qtbot.waitUntil(lambda: bool(v._items["A"].data(CARD)["active"]))
        assert v.processing_bar.isVisible()
        assert set(v._processing_queue_rows(v.state["photos"])) == {"A"}
        assert not v._items["B"].data(CARD)["active"]
    finally:
        release.touch()
    qtbot.waitUntil(lambda: all(v.state["photos"][photo]["result"] for photo in "AB"))


@pytest.mark.parametrize("texture", ["grain", "weave"])
def test_textured_expansion_after_local_edit(tmp_path, rotated_scene, monkeypatch, texture):
    rgb, fg, shadow = rotated_scene
    y, x = np.indices(fg.shape)
    signal = (np.random.default_rng(34).normal(0, 1800, fg.shape) if texture == "grain"
              else 1350*np.sin(x*.6) + 800*np.cos(y*.41))
    rgb[~fg] = np.clip(rgb[~fg] + signal[~fg,None], 0, 65535).astype(np.uint16)
    job = _fixture(tmp_path, rotated_scene)
    edits = [{"kind":"soften_mask", "strokes":[{"radius":12, "points":[[146,98]]}]}]
    job.update(repair_edits=edits)
    render = quick_render.render_revision
    original = render(job, tmp_path / "first" / "result", None)
    edit = dict(job, frame_settings={"right":140,"top":60}, revision=2)
    expected = render(edit, tmp_path / "slow" / "result", None)
    monkeypatch.setattr(worker.pipeline, "process", lambda *a, **kw: pytest.fail("reanalyzed"))
    actual = render(edit, tmp_path / "fast" / "result", None, original)
    for key in ("master", "alpha", "source_master", "source_alpha"):
        np.testing.assert_array_equal(tifffile.imread(actual[key]), tifffile.imread(expected[key]))
    assert actual["local_operations"] == edits


def test_pending_preview_dropped_on_rejected_revision(tmp_path, qtbot, monkeypatch):
    v = open_review(tmp_path, qtbot, monkeypatch)
    v.views["Retouch"].trigger()
    v.crop_action.trigger()
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    editor = QApplication.activeModalWidget()
    editor.canvas.frame = Frame(8, 0, 48, 48, 64, 48)
    monkeypatch.setattr(v, "_send_revision_request", lambda photo: None)
    qtbot.keyClick(editor, Qt.Key.Key_Return)
    assert v.canvas.crop_preview and not v.canvas.input_enabled
    v._revision_acknowledged(v.active_id)
    assert v.canvas.crop_preview is None
    assert not v.state["photos"][v.active_id]["job"].get("frame_settings")
