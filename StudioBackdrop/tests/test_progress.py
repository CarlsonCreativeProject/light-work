from pathlib import Path
from threading import Event
from time import sleep

import pytest
from PySide6.QtCore import QAbstractAnimation, Qt
from PySide6.QtGui import QAccessible

from StudioBackdrop.app import progress_ui, window, worker
from StudioBackdrop.app.progress import IntakeEstimate, ProcessingProgress, STEPS
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.app.views import CARD
from StudioBackdrop.tests.test_scheduler import publish, session
from StudioBackdrop.tests.test_window import open_review, render_review_fixture


def test_total_processing_time_counts_parallel_work_once_and_excludes_idle_review():
    progress = ProcessingProgress()
    progress.start(("A", 1), 0)
    progress.start(("B", 1), 4)
    assert progress.elapsed(8) == 8
    progress.finish(("A", 1), 10)
    progress.finish(("B", 1), 20)
    assert progress.elapsed(900) == 20
    progress.start(("A", 2), 900)
    progress.finish(("A", 2), 907)
    assert progress.elapsed(950) == 27


def test_intake_estimate_waits_for_lightroom_then_uses_parallel_throughput():
    eta = IntakeEstimate("ABCD")
    progress = ProcessingProgress()
    assert not eta.text(1, progress.running)
    eta.receive("A")
    assert not eta.text(1, progress.running)
    assert not eta.text(3, progress.running)
    for photo_id in "BCD":
        eta.receive(photo_id)
    for photo_id in "ABCD":
        eta.start((photo_id, 1), 40)
    for photo_id in "AB":
        eta.finish((photo_id, 1), 50)
        eta.settle(photo_id, 50, completed=True)
    assert eta.text(50, progress.running) == "About 10 s left"
    assert eta.text(56, progress.running) == "About 5 s left"
    for photo_id in "CD":
        eta.finish((photo_id, 1), 58)
        eta.settle(photo_id, 58, completed=True)
    eta.start(("A", 2), 59)
    assert not eta.text(60, progress.running)


def test_intake_estimate_skips_early_warmup_and_uses_main_processing():
    eta = IntakeEstimate("A")
    progress = ProcessingProgress()
    eta.receive("A")
    eta.start(("A", 1), 0)
    progress.start(("A", 1), 0)
    render = progress.running["A", 1]
    render.stage("decode", 1, timestamp=1)
    assert not eta.text(1, progress.running)
    render.stage("matte", 0.25, timestamp=1.25)
    assert not eta.text(1.25, progress.running)
    render.stage("boundary", 0.25, timestamp=1.50)
    assert not eta.text(1.50, progress.running)
    render.stage("repair", 12, timestamp=15)
    assert eta.text(15, progress.running) == "About 20 s left"
    assert eta.text(20, progress.running) == "About 15 s left"


def test_progress_retargets_from_its_visible_extent_and_respects_reduce_motion(qtbot, monkeypatch):
    reduced_motion = False
    monkeypatch.setattr(progress_ui, "reduce_motion_enabled", lambda: reduced_motion)
    bar = progress_ui.ProcessingBar()
    qtbot.addWidget(bar)
    key = ("photo", "A", 2)
    bar.show_progress(key, 2, STEPS, "Processing A")
    assert bar._motion.extent == (0, 2 / STEPS)
    bar.show_progress(key, 4, STEPS, "Processing A")
    bar._motion.setCurrentTime(60)
    visible = bar._motion.extent
    assert 2 / STEPS < visible[1] < 4 / STEPS
    bar.show_progress(key, 7, STEPS, "Processing A")
    assert bar._motion.extent == pytest.approx(visible)
    # The finish event may arrive while the old row still says Pending.
    bar.show_progress(key, None, STEPS, "Processing A")
    assert bar.value() == 7 and bar.maximum() == STEPS
    interface = QAccessible.queryAccessibleInterface(bar)
    assert interface.role() == QAccessible.Role.ProgressBar
    assert interface.valueInterface().currentValue() == 7

    reduced_motion = True
    bar.show_progress(key, 8, STEPS, "Processing A")
    assert bar._motion.extent == (0, 8 / STEPS)
    assert bar._motion.state() == QAbstractAnimation.State.Stopped
    bar.show_progress(("photo", "A", 3), None, STEPS, "Processing A")
    assert bar.maximum() == STEPS and bar.value() == 0
    assert bar._motion.extent == (0, 0)
    assert bar._motion.state() == QAbstractAnimation.State.Stopped
    bar.clear_progress()
    assert bar.isHidden()


def test_unknown_progress_holds_zero_or_last_milestone(qtbot):
    bar = progress_ui.ProcessingBar()
    qtbot.addWidget(bar)
    motion = bar._motion
    motion.update_target(None)
    assert motion.state() == QAbstractAnimation.State.Stopped and motion.extent == (0, 0)
    motion.update_target(2 / STEPS)
    motion.setCurrentTime(motion.duration())
    assert motion.extent == (0, 2 / STEPS)
    motion.update_target(None)
    motion.update_target(1 / STEPS)
    assert motion.extent == (0, 2 / STEPS)


def test_new_progress_replaces_the_completion_hold(qtbot, monkeypatch):
    monkeypatch.setattr(progress_ui, "reduce_motion_enabled", lambda: True)
    bar = progress_ui.ProcessingBar()
    qtbot.addWidget(bar)
    bar.show_progress(("queue", 1), 7, STEPS, "Processing")
    bar.finish_progress()
    assert bar.isVisible() and bar.completing and bar._motion.extent == (0, 1)
    bar.show_progress(("queue", 2), None, STEPS, "Processing")
    assert not bar.completing and bar._motion.extent == (0, 0)
    qtbot.wait(progress_ui.COMPLETION_DISPLAY_MS + 20)
    assert bar.isVisible() and bar.value() == 0


def staged_render(job, attempt, stage_callback):
    stage_callback("decode", 0.125)
    while not (Path(job["input"]).parent / "release").exists():
        sleep(0.02)
    result = render_review_fixture(job, attempt, stage_callback)
    result["timings"] = {"decode": 0.125}
    return result


def test_grid_shows_only_the_main_batch_estimate(tmp_path, qtbot, monkeypatch):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    monkeypatch.setattr(
        window, "SessionQueue",
        lambda root, parent: SessionQueue(root, parent, renderer=staged_render),
    )
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()
    release = Path(jobs[0]["input"]).parent / "release"
    key = ("A", 1)
    try:
        qtbot.waitUntil(lambda: (render := view._processing.running.get(key)) is not None
                        and render.step == 1)
        assert view.processing_bar.isVisible()
        assert not view.intake_eta.isVisible()
        started = view._processing.running[key].started_at
        for stage, elapsed in (("matte", 0.5), ("boundary", 2.25)):
            monkeypatch.setattr(window, "monotonic", lambda: started + elapsed)
            view._update_activity({"type": "stage", "photo_id": "A", "revision": 1,
                                   "stage": stage, "seconds": elapsed})
            assert view.intake_eta.isVisible() == (stage == "boundary")
        assert view.intake_eta.text() == "About 20 s left"
    finally:
        release.touch()
        view.controller.close()


def test_progress_updates_during_processing_and_hides_when_idle(tmp_path, qtbot, monkeypatch):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    monkeypatch.setattr(
        window, "SessionQueue",
        lambda root, parent: SessionQueue(root, parent, renderer=staged_render),
    )
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()

    def card_message():
        item = view._items.get("A")
        return item.data(CARD)["message"] if item else ""

    try:
        qtbot.waitUntil(lambda: "Detecting subject" in card_message(), timeout=10000)
        progress = view.processing_bar
        assert 0 < progress.value() < progress.maximum()
        assert progress.isVisible()
        view.resize(1024, view.height())
        assert progress.width() >= 190
        view.resize(800, view.height())
        assert progress.width() <= 120
        card = view._items["A"].data(CARD)
        assert card["active"] and 0 < card["progress"] < 1
        assert card["path"] == jobs[0]["input"]
        assert "Waiting for Lightroom" in view._items["C"].data(CARD)["message"]
        assert not view.statusBar().currentMessage()
        view._show_view("Retouch", start_id="A")
        assert progress.isVisible()
        assert progress.maximum() == STEPS
        for stage in ("repair", "write_verify"):
            view._update_activity({"type": "stage", "photo_id": "A", "revision": 1,
                                   "stage": stage, "seconds": None})
            assert progress.isVisible() and not view.photo_status.text()
            assert not view.statusBar().currentMessage()
        for job in jobs[1:]:
            publish(root / "incoming" / f"{job['index']}.json", job)
        (Path(jobs[0]["input"]).parent / "release").touch()
        qtbot.waitUntil(
            lambda: all(row["result"] for row in view.state["photos"].values()),
            timeout=10000,
        )
        qtbot.waitUntil(lambda: progress.isVisible() and progress.value() == progress.maximum())
        qtbot.waitUntil(lambda: progress.isVisible() and progress._motion.extent == (0, 1))
        qtbot.waitUntil(lambda: not progress.isVisible())
        assert not view.intake_eta.isVisible()
        assert " s · " not in card_message()
        card = view._items["A"].data(CARD)
        assert card["path"] == view.state["photos"]["A"]["result"]["master"]
        assert not card["active"]
        assert not view.grid._card_progress
        assert view.state["photos"]["A"]["result"]["timings"] == {"decode": 0.125}
    finally:
        (Path(jobs[0]["input"]).parent / "release").touch()
        view.controller.close()


def test_completed_grid_card_does_not_hit_the_approve_badge_until_it_is_visible(tmp_path, qtbot, monkeypatch):
    root, jobs = session(tmp_path)
    publish(root / "incoming" / "0.json", jobs[0])
    monkeypatch.setattr(window, "SessionQueue", lambda root, parent:
                        SessionQueue(root, parent, renderer=staged_render))
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()
    grid = view.grid
    release = Path(jobs[0]["input"]).parent / "release"
    try:
        qtbot.waitUntil(lambda: "A" in grid._card_progress)
        release.touch()
        qtbot.waitUntil(lambda: grid._card_progress.get("A", (None, None, 0))[2] == 1)
        item = view._items["A"]
        badge = grid.approval_button(item.data(CARD))
        pos = grid.approval_rect(grid.visualItemRect(item), badge).center()
        assert grid._badge_at(pos) is None
        qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        assert not view.state["approvals"]
        qtbot.waitUntil(lambda: grid._card_progress.get("A", (None, None))[1] is None)
        assert grid._badge_at(pos)[0] == "A"
    finally:
        release.touch()
        view.controller.close()


def held_retry_render(job, attempt, stage_callback):
    if job["photo_id"] == "A" and job["revision"] == 1:
        raise ValueError("Fixture requires Retry Photo")
    if job["revision"] > 1:
        stage_callback("decode", None)
        release = Path(job["input"]).parent / "retry-release"
        while not release.exists():
            sleep(0.015)
    return render_review_fixture(job, attempt, stage_callback)


def test_grid_retry_uses_only_the_new_batch_for_progress(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=held_retry_render)
    photo = "A"
    view.grid.setCurrentItem(view._items[photo])
    release = Path(view.state["photos"][photo]["job"]["input"]).parent / "retry-release"
    view.retry.trigger()
    try:
        qtbot.waitUntil(lambda: (photo, 2) in view._processing.running)
        progress = view.processing_bar
        assert progress.isVisible() and progress.value() == 0 and progress.maximum() == STEPS
        assert progress.toolTip() == "0 of 1 photos finished"
    finally:
        release.touch()
    qtbot.waitUntil(lambda: progress.completing and progress.value() == STEPS)
    qtbot.waitUntil(lambda: not progress.isVisible())


def test_local_refinement_updates_processing_display(tmp_path, qtbot, monkeypatch):
    release = Event()
    compute = worker.refine_preview

    def held_refinement(*args, **kwargs):
        if not release.wait(5):
            raise TimeoutError("The test did not release the refinement worker")
        return compute(*args, **kwargs)

    monkeypatch.setattr(worker, "refine_preview", held_refinement)
    view = open_review(tmp_path, qtbot, monkeypatch)
    selection = {"kind": "lasso", "points": [(15, 12), (48, 12), (48, 36), (15, 36)],
                 "feather": 2}
    try:
        view.views["Retouch"].trigger()
        view._submit("refine", view.active_id, geometry=selection, mode="Recover Subject")
        assert not view.photo_status.text()
        assert not view.statusBar().currentMessage()
        assert view.processing_bar.isVisible()
        assert not view.intake_eta.isVisible()
        assert view._items["B"].data(CARD)["progress"] is None
    finally:
        release.set()
    qtbot.waitUntil(
        lambda: view.state["photos"]["B"]["job"]["revision"] == 2
        and view.state["photos"]["B"]["result"] is not None,
        timeout=10000,
    )
    qtbot.waitUntil(lambda: not view.processing_bar.isVisible())


def staged_cleanup_failure(job, attempt, stage_callback):
    if job["revision"] == 1:
        return render_review_fixture(job, attempt, stage_callback)
    for stage in ("repair", "write_verify"):
        stage_callback(stage, None)
        release = Path(job["input"]).parent / f"release-{stage}"
        while not release.exists():
            sleep(0.015)
        stage_callback(stage, 0.1)
    raise ValueError("Fixture could not write the rendered photo")


def test_apply_cleanup_shows_progress_until_error_needs_attention(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=staged_cleanup_failure)
    view._show_view("Retouch", start_id="B")
    view.surface_action.trigger()
    view.surface_dialog.controls["sweep_position"].setValue(65)
    view.surface_dialog.accept()
    photo, revision = "B", 2
    folder = Path(view.state["photos"][photo]["job"]["input"]).parent

    def label():
        render = view._processing.running.get((photo, revision))
        return render.label if render is not None else ""

    try:
        for stage, description in (("repair", "Cleaning backdrop"), ("write_verify", "Verifying TIFF")):
            qtbot.waitUntil(lambda: label() == description)
            assert view.processing_bar.isVisible()
            assert not view.photo_status.text()
            assert not view.statusBar().currentMessage()
            (folder / f"release-{stage}").touch()
    finally:
        for stage in ("repair", "write_verify"):
            (folder / f"release-{stage}").touch()

    qtbot.waitUntil(lambda: bool(view.state["photos"][photo]["error"]))
    assert "Retry Photo" in view.photo_status.text()
    assert "Fixture could not write the rendered photo" in view.photo_status.toolTip()
    assert not view.processing_bar.isVisible()
