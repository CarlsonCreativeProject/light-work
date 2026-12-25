from PySide6.QtCore import Qt

from StudioBackdrop.app.views import CARD
from StudioBackdrop.app.window import _Delivery
from StudioBackdrop.tests.test_window import open_review


def test_delivery_filters_follow_current_revision_and_retry(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    combo = view.filter
    view._prepare_approval(["A"])
    qtbot.waitUntil(view.save_button.isEnabled)
    row = view.state["photos"]["A"]
    job = row["job"]
    key = (job["session_id"], "A", job["revision"])
    item = view._items["A"]

    def enabled(label):
        return combo.model().item(combo.findText(label)).isEnabled()

    assert enabled("All photos") and enabled("Approved")
    for label in ("Pending", "Failed", "Exporting", "Exported", "Failed Delivery", "Edited"):
        assert not enabled(label)
    combo.setCurrentText("Exported")
    assert combo.currentText() == "All photos"

    view.grid.selectAll()
    view.state["saving"][key] = job
    work = view._deliveries[key] = _Delivery(job, "attempt")
    view._refresh_deliveries()
    assert enabled("Exporting")
    combo.setCurrentText("Exporting")
    assert view.selected_ids() == ["A"]
    assert item.data(CARD)["delivery"] == "Exporting"
    combo.showPopup()
    choices = combo._choices_popup.choices
    failure = choices.item(combo.findText("Failed Delivery"))
    assert not failure.flags() & Qt.ItemFlag.ItemIsEnabled
    choices._activate(failure)
    assert combo.currentText() == "Exporting"

    work.error = "Import failed"
    view._refresh_deliveries()
    assert combo.currentText() == "All photos"
    assert failure.flags() & Qt.ItemFlag.ItemIsEnabled
    assert enabled("Failed Delivery") and not enabled("Failed")
    assert view.selected_ids() == ["A"]
    choices._activate(failure)
    assert combo.currentText() == "Failed Delivery"
    assert item.data(CARD)["delivery"] == "Failed Delivery"
    assert item.data(CARD)["status"] == "Reviewed"

    work.error = None
    view._refresh_deliveries()
    assert enabled("Exporting") and not enabled("Failed Delivery")
    del view._deliveries[key]
    del view.state["saving"][key]
    view.state["save_errors"][key] = "Write failed"
    view._apply_filter()
    assert enabled("Failed Delivery")
    del view.state["save_errors"][key]
    view._update_state({**view.state, "receipts": {key: {"ok": True, "revision": key[2]}}})
    assert enabled("Exported") and enabled("Approved")
    combo.setCurrentText("Exported")
    assert item.data(CARD)["delivery"] == "Exported"
    assert view.selected_ids() == ["A"]
    revised = {**row, "job": {**job, "revision": job["revision"] + 1}}
    assert view._delivery_status("A", revised) == "Edited"
