"""Workspace history for reversible Grid processing commands."""

from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import Qt

from StudioBackdrop.app.history import RevisionStore
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def select(view, photo_ids):
    view.grid.clearSelection()
    for photo in photo_ids:
        view._items[photo].setSelected(True)


def snapshots(view):
    return {photo: row["result"]["master"] for photo, row in view.state["photos"].items()}


def shortcut(view, qtbot, *, redo=False):
    modifiers = Qt.KeyboardModifier.ControlModifier
    if redo:
        modifiers |= Qt.KeyboardModifier.ShiftModifier
    qtbot.keyClick(view.grid, Qt.Key.Key_Z, modifiers)


def idle(view):
    return view._grid_history_request is None and not view._revision_requests


def held_revert(job, attempt, stage_callback):
    if job["photo_id"] == "C" and job.get("original_only"):
        input_folder = Path(job["input"]).parent
        (input_folder / "revert-started").touch()
        release = input_folder / "release-revert"
        deadline = monotonic() + 15
        while not release.exists() and monotonic() < deadline:
            sleep(.02)
        assert release.exists()
    return render_review_fixture(job, attempt, stage_callback)


def test_grid_history_tracks_exact_photos_and_multiple_commands(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    initial = snapshots(view)
    select(view, "AC")
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: idle(view), timeout=10000)
    reverted = snapshots(view)
    assert reverted["A"] != initial["A"] and reverted["C"] != initial["C"]
    assert reverted["B"] == initial["B"]
    assert view.undo_action.text() == "Undo Revert to Original (2 Photos)"

    select(view, "ABC")
    view.perform_import_processing.trigger()
    qtbot.waitUntil(lambda: idle(view), timeout=10000)
    processed = snapshots(view)
    assert processed["A"] != reverted["A"] and processed["C"] != reverted["C"]
    assert processed["B"] == initial["B"]
    assert view.undo_action.text() == "Undo Perform Import Processing (2 Photos)"

    select(view, "B")
    shortcut(view, qtbot)
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == reverted
    shortcut(view, qtbot)
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == initial
    assert not view.undo_action.isEnabled()
    assert view.redo_action.text() == "Redo Revert to Original (2 Photos)"
    shortcut(view, qtbot, redo=True)
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == reverted
    view.redo_action.trigger()
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == processed
    assert view.current_view == "Grid" and view.selected_ids() == ["B"]


def test_grid_undo_can_be_requested_before_revert_finishes(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=held_revert)
    input_folder = Path(view.state["photos"]["C"]["job"]["input"]).parent
    running = input_folder / "revert-started"
    release = input_folder / "release-revert"
    initial = snapshots(view)
    try:
        select(view, "AC")
        view.revert_original.trigger()
        select(view, "B")
        shortcut(view, qtbot)
        qtbot.waitUntil(running.exists, timeout=10000)
        assert not idle(view)
        assert view.redo_action.isEnabled()
        shortcut(view, qtbot, redo=True)
        assert view.undo_action.isEnabled()
        shortcut(view, qtbot)
        release.touch()
        qtbot.waitUntil(lambda: idle(view), timeout=10000)
        assert snapshots(view) == initial
        assert view.redo_action.text() == "Redo Revert to Original (2 Photos)"
        shortcut(view, qtbot, redo=True)
        qtbot.waitUntil(lambda: idle(view))
        assert all(view.state["photos"][photo]["job"]["original_only"] for photo in "AC")
        assert snapshots(view)["B"] == initial["B"]
    finally:
        release.touch()


def test_grid_history_excludes_rejected_revisions(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    initial = snapshots(view)
    advance = RevisionStore.advance

    def advance_or_reject(store, photo, revision, **options):
        if photo == "C" and options.get("import_command") == "revert_original":
            raise OSError("Fixture cannot store this revision")
        advance(store, photo, revision, **options)

    monkeypatch.setattr(RevisionStore, "advance", advance_or_reject)
    select(view, "AC")
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view)["C"] == initial["C"]
    assert view.undo_action.text() == "Undo Revert to Original (1 Photo)"
    shortcut(view, qtbot)
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == initial
    assert view.redo_action.text() == "Redo Revert to Original (1 Photo)"


def test_individual_history_cannot_move_an_unrelated_grid_checkpoint(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    initial = snapshots(view)
    select(view, "AC")
    view.revert_original.trigger()
    qtbot.waitUntil(lambda: idle(view))
    reverted = snapshots(view)
    view._show_view("Retouch", start_id="A")
    assert view.undo_action.text() == "Undo"
    view.undo_action.trigger()
    qtbot.waitUntil(lambda: idle(view))
    assert snapshots(view) == {**reverted, "A": initial["A"]}
    view._show_view("Grid")
    assert not view.undo_action.isEnabled()
    shortcut(view, qtbot)
    assert snapshots(view) == {**reverted, "A": initial["A"]}
