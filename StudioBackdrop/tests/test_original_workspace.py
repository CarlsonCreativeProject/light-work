"""User-visible selection, edit history and delivery for original renditions."""
from functools import partial
from pathlib import Path
from time import sleep

import numpy as np
import pytest
import tifffile
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QToolButton
from studio_backdrop.color import srgb

from StudioBackdrop.app import scheduler, window
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.tests.test_scheduler import publish, session
from StudioBackdrop.app.views import CARD
from StudioBackdrop.tests.test_strokes import click_source
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def held_cleanup(job, attempt, stage_callback, *, photo):
    if job["photo_id"] == photo and not job.get("original_only"):
        stage_callback("decode", .125)
        while not (Path(job["input"]).parent / "release").exists():
            sleep(.02)
    return render_review_fixture(job, attempt, stage_callback)


@pytest.mark.parametrize("first_finished", [False, True])
def test_stop_highlighted_while_receiving_and_processing(tmp_path, qtbot, monkeypatch, first_finished):
    root, jobs = session(tmp_path)
    for job in jobs:
        tifffile.imwrite(job["input"], np.full((48, 64, 3), 8000, dtype=np.uint16),
                         photometric="rgb", iccprofile=srgb())
    publish(root / "incoming/0.json", jobs[0])
    if first_finished:
        publish(root / "incoming/1.json", jobs[1])
    running, selected, expected_revisions = (
        ("B", "AB", [2, 2, 1]) if first_finished else ("A", "AC", [2, 1, 2])
    )
    unselected = next(photo for photo in "ABC" if photo not in selected)
    monkeypatch.setattr(window, "SessionQueue", lambda path, parent:
                        SessionQueue(path, parent, renderer=partial(held_cleanup, photo=running)))
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()
    try:
        rows = lambda: view.state["photos"]
        qtbot.waitUntil(
            lambda: (running, 1) in view._processing.running
            and (not first_finished or rows()["A"]["result"] is not None),
            timeout=10000,
        )
        view.grid.clearSelection()
        assert not view.cancel.isEnabled()
        for photo in selected:
            view._items[photo].setSelected(True)
        stop = next(button for button in view.queue_controls.findChildren(QToolButton)
                    if button.defaultAction() is view.cancel)
        assert stop.isEnabled() and stop.isVisible()
        qtbot.mouseClick(stop, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: all(rows()[i]["job"].get("original_only", False) for i in selected))
        assert not view.cancel.isEnabled()
        assert not rows()[unselected]["job"].get("original_only")
        for job in jobs[2 if first_finished else 1:]:
            publish(root / "incoming" / f"{job['index']}.json", job)
        (root / "input/release").touch()
        qtbot.waitUntil(lambda: all(r["result"] for r in rows().values()), timeout=15000)
        assert [rows()[i]["job"]["revision"] for i in "ABC"] == expected_revisions
        assert all(r["status"] == "Needs Review" for r in rows().values())
        assert not view._revision_requests
        view._show_view("Retouch", start_id=running)
        starting_master = rows()[running]["result"]["master"]
        view.retouch.set_tool("smooth")
        qtbot.waitUntil(lambda: view.canvas.input_enabled)
        qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
        qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: rows()[running]["job"]["revision"] == 3 and bool(rows()[running]["result"]))
        assert view.detail_reset.isEnabled()
        qtbot.mouseClick(view.detail_reset, Qt.MouseButton.LeftButton)
        qtbot.waitUntil(lambda: rows()[running]["job"]["revision"] == 4 and bool(rows()[running]["result"]))
        assert rows()[running]["result"]["master"] == starting_master
    finally:
        (root / "input/release").touch()
        view.controller.close()


def hold_initial_and_subject(job, attempt, stage_callback, **_):
    if job["photo_id"] == "B" and job["revision"] in {1, 2}:
        stage_callback("decode", .125)
        release = Path(job["input"]).parent / "release-subject"
        while not release.exists():
            sleep(.02)
    return render_review_fixture(job, attempt, stage_callback)


@pytest.mark.parametrize("tool", ["remove", "polygonal_lasso"])
def test_stopped_rendition_can_be_approved_and_edited_before_mask(tmp_path, qtbot, monkeypatch, tool):
    root, jobs = session(tmp_path)
    job = jobs[1]
    for incoming in jobs:
        tifffile.imwrite(incoming["input"], np.full((48, 64, 3), 8000, dtype=np.uint16),
                         photometric="rgb", iccprofile=srgb())
        publish(root / "incoming" / f"{incoming['index']}.json", incoming)
    monkeypatch.setattr(scheduler, "_render", hold_initial_and_subject)
    monkeypatch.setattr(window, "SessionQueue", lambda path, parent:
                        SessionQueue(path, parent, renderer=hold_initial_and_subject))
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()
    try:
        row = lambda: view.state["photos"]["B"]
        qtbot.waitUntil(lambda: ("B", 1) in view._processing.running, timeout=10000)
        view.grid.clearSelection()
        view._items["B"].setSelected(True)
        view.cancel.trigger()
        qtbot.waitUntil(lambda: bool(row()["result"]))
        assert row()["result"]["deferred_subject"]
        assert row()["result"]["master"] == job["input"]
        assert not row()["result"].get("alpha")
        card = view._items["B"].data(CARD)
        assert card["message"] == "Approve · Unedited"
        assert not card["active"] and "B" not in view.grid._card_progress
        qtbot.waitUntil(view.perform_import_processing.isEnabled)
        qtbot.keyClick(view.grid, Qt.Key.Key_A)
        qtbot.waitUntil(lambda: row()["status"] == "Reviewed")
        assert view._available_save_snapshot()

        requests = []
        submit = view.controller.submit
        def capture(event):
            requests.append(event)
            submit(event)
        monkeypatch.setattr(view.controller, "submit", capture)
        view._show_view("Retouch", start_id="B")
        view.retouch.set_tool(tool)
        qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
        assert sum(event["type"] == "prepare_subject" for event in requests) == 1
        assert row()["result"]["deferred_subject"] and ("B", 2) not in view._processing.running
        assert view.photo_status.text() == "Unedited"
        if tool == "remove":
            view.retouch.protect_remove.setChecked(True)
            click_source(view, qtbot, 27, 20)
            assert view.pending_strokes.get(view._draft_key())
        else:
            for x, y in ((17, 14), (32, 14), (26, 28)):
                click_source(view, qtbot, x, y)
            assert len(view.canvas.selection_points) == 3
        qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and bool(row()["result"]),
                        timeout=15000)
        assert row()["result"]["alpha"] and not row()["result"].get("deferred_subject")
        edit, = row()["job"]["repair_edits"]
        if tool == "remove":
            assert edit["protect_subject"]
        else:
            assert edit["kind"] == "polygonal_lasso"
        assert row()["status"] == "Needs Review"
    finally:
        (root / "input/release-subject").touch()
        view.controller.close()


def test_revert_grid_and_retouch_undo_then_approve(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    row = lambda i: view.state["photos"][i]
    view.grid.clearSelection()
    assert not view.revert_original.isEnabled()
    view._items["A"].setSelected(True)
    assert view.revert_original.isEnabled()
    view._items["C"].setSelected(True)
    view.revert_original.trigger()
    def ready(i, rev):
        return bool(row(i)["job"]["revision"] == rev and row(i)["result"])
    qtbot.waitUntil(lambda: ready("A", 2) and ready("C", 2), timeout=12000)
    assert ready("B", 1)
    assert not view.revert_original.isEnabled()
    view._show_view("Retouch", start_id="B")
    assert view.revert_original.isEnabled()
    initial = row("B")["result"]["master"]
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: ready("B", 2))
    assert row("B")["job"]["original_only"]
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: ready("B", 3))
    assert row("B")["result"]["master"] == initial
    view.redo_action.trigger()
    qtbot.waitUntil(lambda: ready("B", 4))
    assert row("B")["job"]["original_only"]
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: ready("B", 5))
    assert row("B")["job"]["original_only"]
    qtbot.waitUntil(view.detail_approve_action.isEnabled)
    qtbot.keyClick(view.canvas, Qt.Key.Key_A)
    qtbot.waitUntil(lambda: bool(view._available_save_snapshot()))
    assert view.revert_original.isEnabled()
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: ready("B", 6))
    assert not row("B")["job"].get("repair_edits")
    assert not view._available_save_snapshot()


def test_perform_import_processing_from_edit_menu_and_reset_after_retouch(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    edit = next(action.menu() for action in view.menuBar().actions() if action.text() == "Edit")
    commands = [action.text() for action in edit.actions()]
    assert commands[commands.index("Revert to Original") + 1] == "Perform Import Processing"
    row = lambda photo: view.state["photos"][photo]
    def ready(photo, revision):
        return bool(row(photo)["job"]["revision"] == revision and row(photo)["result"])

    view.grid.clearSelection()
    for photo in "AC":
        view._items[photo].setSelected(True)
    assert not view.perform_import_processing.isEnabled()
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: all(ready(photo, 2) for photo in "AC"))
    assert view.perform_import_processing.isEnabled()
    view.perform_import_processing.trigger()
    qtbot.waitUntil(lambda: all(ready(photo, 3) for photo in "AC"))
    assert ready("B", 1)
    assert not view.perform_import_processing.isEnabled()
    assert all(not row(photo)["job"].get("original_only") for photo in "AC")
    processed = row("A")["result"]["master"]

    view._show_view("Retouch", start_id="A")
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: ready("A", 4))
    assert row("A")["job"]["original_only"]
    assert view.perform_import_processing.isEnabled()
    view.redo_action.trigger()
    qtbot.waitUntil(lambda: ready("A", 5))
    assert row("A")["result"]["master"] == processed

    view.revert_original.trigger()
    qtbot.waitUntil(lambda: ready("A", 6))
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
    draft = view._draft_key()
    assert view.pending_strokes.get(draft)
    view.perform_import_processing.trigger()
    qtbot.waitUntil(lambda: ready("A", 7))
    assert not view.pending_strokes.get(draft)
    assert not view.pending_strokes.get(view._draft_key())
    processed = row("A")["result"]["master"]

    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: ready("A", 8))
    assert view.detail_reset.isEnabled()
    qtbot.mouseClick(view.detail_reset, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: ready("A", 9))
    assert row("A")["result"]["master"] == processed


def fail_import_revision(job, attempt, stage_callback, *, rerun):
    if (job["revision"] > 1 and bool(job.get("original_only")) != rerun):
        raise ValueError("Fixture import revision failed")
    return render_review_fixture(job, attempt, stage_callback)


@pytest.mark.parametrize("rerun", [False, True], ids=["revert", "rerun"])
def test_failed_import_revision_keeps_undo_available(tmp_path, qtbot, monkeypatch, rerun):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=partial(fail_import_revision, rerun=rerun))
    view._show_view("Retouch", start_id="B")
    row = lambda: view.state["photos"]["B"]
    if rerun:
        view.revert_original.trigger()
        qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and bool(row()["result"]))
    prior = row()["result"]["master"]
    (view.perform_import_processing if rerun else view.revert_original).trigger()
    qtbot.waitUntil(lambda: bool(row()["error"]))
    assert view.undo_action.isEnabled()
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: bool(row()["result"]))
    assert row()["result"]["master"] == prior
