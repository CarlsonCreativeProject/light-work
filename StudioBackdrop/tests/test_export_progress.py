from PySide6.QtCore import Qt

from StudioBackdrop.app import delivery, progress_ui, window
from StudioBackdrop.app.progress import ExportProgress
from StudioBackdrop.app.views import CARD
from StudioBackdrop.app.window import _Delivery
from StudioBackdrop.tests.test_window import open_review


def test_export_estimate_counts_overlapping_work_and_expires():
    batch = ExportProgress("ABC", 10)
    batch.update("ABC", "AB", {}, 15)
    assert batch.steps == 2 and not batch.text(15)
    batch.update("BC", "BC", "A", 20)
    assert batch.steps == 4 and batch.total == 3
    assert batch.text(20) == "About 20 s left"
    assert batch.text(35) == "About 5 s left"
    assert not batch.text(40)
    batch.update("C", "C", "A", 42)
    assert batch.failed == {"B"} and not batch.text(42)
    batch = ExportProgress("ABC", 10)
    batch.update("BC", "ABC", "A", 20)
    batch.update("C", "C", "A", 22)
    assert batch.text(22) == "About 10 s left"


def test_footer_tracks_publication_through_receipt_and_retry(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._delivery_timer.stop()
    clock = [10]
    monkeypatch.setattr(window, "monotonic", lambda: clock[0])
    monkeypatch.setattr(progress_ui, "reduce_motion_enabled", lambda: True)
    monkeypatch.setattr(delivery, "publish", lambda job, master: tmp_path / job["photo_id"])
    monkeypatch.setattr(delivery, "request_import", lambda root, job, final, **kw: {
        **job, "final_path": str(final),
    })
    responses = {}
    monkeypatch.setattr(delivery, "read_receipt", lambda root, request: responses.get(request["photo_id"]))
    view.approve_all.trigger()
    qtbot.waitUntil(lambda: len(view._available_save_snapshot()) == 3)
    view._save_export_snapshot(view._available_save_snapshot(), view._export_settings)
    qtbot.waitUntil(lambda: len(view._deliveries) == 3)
    bar = view.processing_bar
    assert bar.identity[0] == "export" and bar.value() == 0 and bar.maximum() == 6

    def poll_until_ready():
        view._poll_delivery()
        return all(work.request for work in view._deliveries.values())

    qtbot.waitUntil(poll_until_ready)
    assert bar._motion.extent == (0, 0.5)
    assert view.intake_eta.text() == "Exporting"
    requests = {work.job["photo_id"]: work.request for work in view._deliveries.values()}
    clock[0] = 20
    responses["A"] = {**requests["A"], "ok": True}
    view._poll_delivery()
    qtbot.waitUntil(lambda: bar.value() == 4)
    assert "20 s left" in view.intake_eta.text()
    assert view._footer_status.accessibleName() == "Exporting · 1 of 3"
    view.resize(581, view.height())
    view._show_view("Retouch")
    qtbot.wait(50)
    assert bar.value() == 4
    assert view.intake_eta.width() >= view.intake_eta.fontMetrics().horizontalAdvance(view.intake_eta.text())
    assert view.nav_group.mapTo(view, view.nav_group.rect().topRight()).x() < view.width()
    responses["B"] = {**requests["B"], "ok": False, "error": "Catalog unavailable"}
    view._poll_delivery()
    assert view.retry_delivery.isEnabled() and "10 s" in view.intake_eta.text()
    view._show_view("Grid")
    qtbot.wait(20)
    assert view._footer_status.text() == "Retry Delivery"
    del responses["B"]
    view._retry_deliveries()
    qtbot.waitUntil(poll_until_ready)
    assert bar.value() == 2 and bar.maximum() == 4
    for photo in ("B", "C"):
        responses[photo] = {**requests[photo], "ok": True}
    view._poll_delivery()
    qtbot.waitUntil(lambda: len(view.state["receipts"]) == 3)
    assert bar.completing and bar._motion.extent == (0, 1)
    assert not view.intake_eta.isVisible()
    qtbot.waitUntil(lambda: not bar.isVisible())


def test_recovered_import_temporarily_takes_priority_over_processing(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._delivery_timer.stop()
    photos = view.state["photos"]
    pending = {**photos["B"], "status": "Pending", "result": None}
    view._update_state({**view.state, "photos": {**photos, "B": pending}})
    bar = view.processing_bar
    assert bar.identity[0] == "queue"
    job = view.state["photos"]["A"]["job"]
    key = (job["session_id"], "A", job["revision"])
    view.state["saving"][key] = job
    view._deliveries[key] = _Delivery(job, "recovery", final=tmp_path / "A-Edit.tif")
    view._refresh_deliveries()
    assert bar.identity[0] == "export" and bar.value() == 1 and bar.maximum() == 2
    assert view.queue_controls.isVisible()
    view._deliveries[key].error = "Waiting for Lightroom acknowledgment"
    view._refresh_deliveries()
    assert bar.identity[0] == "queue"
    assert not view.intake_eta.isVisible()
    assert view.retry_delivery.isEnabled()


def test_edit_exported_photo_and_choose_previous_version(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view._delivery_timer.stop()
    view._prepare_approval(["A"])
    qtbot.waitUntil(view.save_button.isEnabled)
    first = view._available_save_snapshot()
    key, job = next(iter(first.items()))
    view._save_export_snapshot(first, view._export_settings)
    qtbot.waitUntil(lambda: key in view._deliveries)
    assert not view._can_edit_settings(view.state["photos"]["A"])
    receipt = {**job, "ok": True, "final_path": str(tmp_path / "A-Edit.jpg"),
               "attempt_id": view._deliveries[key].attempt_id}
    view.controller.submit({"type": "receipt", "receipt": receipt})
    qtbot.waitUntil(lambda: key in view.state["receipts"])
    view.filter.setCurrentText("Exported")
    view._show_view("Retouch", start_id="A")
    qtbot.waitUntil(lambda: view.canvas.displayed_path == job["master"])
    assert view.revert_original.isEnabled()
    view.retouch.set_tool("smooth")
    qtbot.waitUntil(lambda: view.canvas.input_enabled)
    qtbot.mouseClick(view.canvas, Qt.MouseButton.LeftButton, pos=view.canvas.rect().center())
    assert view._items["A"].data(CARD)["delivery"] == "Edited"
    assert view.current_view == "Retouch" and view.active_id == "A"
    assert view.filter.currentText() == "All photos"
    qtbot.keyClick(view.canvas, Qt.Key.Key_Return)
    qtbot.waitUntil(lambda: view.state["photos"]["A"]["job"]["revision"] == 2
                    and bool(view.state["photos"]["A"]["result"]))
    assert not view._available_save_snapshot()
    view._show_view("Grid")
    view.filter.setCurrentText("Edited")
    assert view.filter.currentText() == "Edited"
    assert not view._items["A"].isHidden() and view._items["B"].isHidden()
    view._prepare_approval(["A", "B"])
    qtbot.waitUntil(lambda: len(view._available_save_snapshot()) == 2)
    view.save_reviewed.trigger()
    dialog = view._export_options_dialog
    assert dialog.version.currentText() == "Save Another Version"
    assert dialog.version.accessibleName() == "Previous export"
    assert dialog.fields.color_space.geometry().bottom() < dialog.fields.size_label.geometry().top()
    assert not dialog.version.model().item(1).isEnabled()
    dialog.codec.setCurrentIndex(dialog.codec.findData("jpeg"))
    assert dialog.version.model().item(1).isEnabled()
    dialog.version.setCurrentIndex(1)
    assert "A-Edit.jpg" in dialog.version_hint.text()
    assert dialog.buttons.button(dialog.buttons.StandardButton.Ok).text() == "Overwrite Previous"
    dialog.codec.setCurrentIndex(dialog.codec.findData("tiff"))
    assert not dialog.overwrite_receipts()
    dialog.codec.setCurrentIndex(dialog.codec.findData("jpeg"))
    dialog.version.setCurrentIndex(1)
    submitted = []
    monkeypatch.setattr(view.controller, "submit", submitted.append)
    dialog.accept()
    event = next(event for event in submitted if event["type"] == "save_reviewed")
    assert len(event["snapshot"]) == 2
    assert event["overwrite_receipts"] == {(*key[:2], 2): receipt}
