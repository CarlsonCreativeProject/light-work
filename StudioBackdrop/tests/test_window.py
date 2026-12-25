import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QMessageBox
from studio_backdrop.color import srgb

from StudioBackdrop.app import window
from StudioBackdrop.app.scheduler import SessionQueue
from StudioBackdrop.app.strokes import SMOOTH_SELECTION_SOFTNESS, Stroke
from StudioBackdrop.app.theme import DARK, LIGHT, apply_theme, theme_for
from StudioBackdrop.tests.test_scheduler import publish, session


def render_review_fixture(job, attempt, stage_callback):
    attempt.mkdir()
    master = attempt / "master.tif"
    alpha = attempt / "alpha.png"
    diagnostics = attempt / "metrics.json"
    tifffile.imwrite(
        master, np.full((48, 64, 3), 42000, dtype=np.uint16),
        photometric="rgb", iccprofile=srgb(),
    )
    Image.new("L", (64, 48), 255).save(alpha)
    diagnostics.write_text("{}", encoding="utf-8")
    warnings = ["Inspect the left edge"] if job["photo_id"] == "C" else []
    return {
        **job, "master": str(master), "alpha": str(alpha),
        "approved_master_sha256": hashlib.sha256(master.read_bytes()).hexdigest(),
        "diagnostics": str(diagnostics), "warnings": warnings, "timings": {},
    }


def render_retry_fixture(job, attempt, stage_callback):
    if job["photo_id"] == "A" and job["revision"] == 1:
        raise ValueError("Fixture processing failure")
    return render_review_fixture(job, attempt, stage_callback)


def open_review(
    tmp_path, qtbot, monkeypatch, renderer=render_review_fixture, *,
    held_photo=None, photo_ids=None,
):
    root, jobs = session(tmp_path)
    manifest_path = root / "session.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if photo_ids is not None:
        jobs = [{**job, "photo_id": photo_id} for job, photo_id in zip(jobs, photo_ids, strict=True)]
    publish(manifest_path, {**manifest, "selection": jobs, "active_index": 1})
    for job in jobs:
        tifffile.imwrite(
            Path(job["input"]), np.full((48, 64, 3), 8000, dtype=np.uint16),
            photometric="rgb", iccprofile=srgb(),
        )
        if job["photo_id"] != held_photo:
            publish(root / "incoming" / f"{job['index']}.json", job)
    monkeypatch.setattr(
        window, "SessionQueue",
        lambda root, parent: SessionQueue(root, parent, renderer=renderer),
    )
    view = window.open_session(root)
    qtbot.addWidget(view)
    view.show()
    qtbot.waitUntil(
        lambda: len(view.state.get("photos", {})) == 3
        and all(
            row["result"] or row["error"] or photo_id == held_photo
            for photo_id, row in view.state["photos"].items()
        ),
        timeout=10000,
    )
    return view


def test_other_imports_leave_active_retouch_canvas_alone(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="A")
    view._show_view("Retouch", start_id="B")
    qtbot.waitUntil(lambda: view.canvas.input_enabled and not view.canvas.image.isNull())
    state = view.state
    incoming = state["photos"]["A"]
    refreshed = []
    set_source = view.canvas.set_source

    def record_source(*args, **kwargs):
        refreshed.append(args[0])
        set_source(*args, **kwargs)

    monkeypatch.setattr(view.canvas, "set_source", record_source)
    incoming = {**incoming, "job": {**incoming["job"], "sha256": "fixture"}}
    view._update_state({**state, "photos": {**state["photos"], "A": incoming}})
    image = Path(state["photos"]["B"]["result"]["alpha"]).read_bytes()
    view._update_activity({"type": "selection_preview", "photo_id": "A", "revision": 1,
                           "image": (image, image)})
    assert not refreshed
    assert view.canvas.input_enabled
    assert view._selection_previews["A", 1] == (image, image)
    view._show_view("Grid")
    card = view._items["A"].data(window.CARD)
    assert not card["selection_preview"].isNull()
    assert not card["selection_outline"].isNull()


@pytest.mark.parametrize("processed_subject,large,already_cached", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, True),
])
def test_first_finished_grid_card_keeps_its_photo_during_thumbnail_decode(
        tmp_path, qtbot, monkeypatch, processed_subject, large, already_cached):
    view = open_review(tmp_path, qtbot, monkeypatch)
    if large:
        view.resize(1120, 738)
        view.thumb_size.setValue(view.thumb_size.maximum())
    photo_id = view.active_id
    state = view.state
    row = state["photos"][photo_id]
    original, master = row["job"]["input"], row["result"]["master"]
    original_proxy = QImage(64, 48, QImage.Format.Format_RGB888)
    original_proxy.fill(Qt.GlobalColor.red)
    original_large = original_proxy.copy()
    original_large.fill(Qt.GlobalColor.yellow)
    intermediate = QImage(64, 48, QImage.Format.Format_RGB888)
    intermediate.fill(Qt.GlobalColor.blue)
    final_proxy = QImage(64, 48, QImage.Format.Format_RGB888)
    final_proxy.fill(Qt.GlobalColor.green)
    finished = None
    cache_get = view.cache.get

    def get(path, **options):
        if path == master:
            return finished
        if path == original:
            return original_large if options.get("large_thumbnail") else original_proxy
        return cache_get(path, **options)

    monkeypatch.setattr(view.cache, "get", get)
    pending = {**row, "status": "Pending", "result": None, "last_valid_result": None}
    pending_state = {**state, "photos": {**state["photos"], photo_id: pending}}
    view._update_state(pending_state)
    if processed_subject:
        view._selection_previews[(photo_id, 1)] = intermediate
        view._refresh_card(photo_id, pending)
    item = view._items[photo_id]
    view.grid.scrollToItem(item)

    def representative_pixel():
        rect = view.grid.visualItemRect(item)
        position = QPoint(rect.center().x(), rect.top() + rect.height() // 3)
        image = view.grid.viewport().grab().toImage()
        return image.pixelColor(QPoint(round(position.x() * image.devicePixelRatio()),
                                       round(position.y() * image.devicePixelRatio())))

    old = representative_pixel()
    expected = intermediate if processed_subject else original_large if large else original_proxy
    assert old == expected.pixelColor(0, 0)
    if already_cached:
        finished = final_proxy
    view._update_state(state)
    if not already_cached:
        assert representative_pixel() == old
        if processed_subject:
            finished = QImage()
            view.cache.updated.emit((master, 384, False))
            assert representative_pixel() == old
            assert (photo_id, 1) in view._selection_previews
        finished = final_proxy
        view.cache.updated.emit((master, 384, False))
    assert representative_pixel() == final_proxy.pixelColor(0, 0)
    assert (photo_id, 1) not in view._selection_previews
    assert not view._loading_cards.get(master)
    # A later miss cannot revive the original after the handoff completed.
    finished = None
    view._refresh_card(photo_id, row)
    assert representative_pixel() != old


def test_grid_wordmark_switches_with_theme(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(1120, 740)
    title = view.grid_title
    assert title.accessibleName() == "Light Work"
    assert title.font().letterSpacing() == pytest.approx(0.26, abs=0.016)
    for light_mode in (False, True):
        apply_theme(view, light_mode=light_mode)
        qtbot.waitUntil(lambda: title.isVisible() and title.width() > 110)
        header = title.parentWidget()
        assert abs(title.geometry().center().x() - header.rect().center().x()) <= 1
        image = title.grab().toImage()
        # The symbol sits to the left of the lettering in the centered lockup.
        width = title.fontMetrics().horizontalAdvance(title.text()) + 23
        x = round((title.width() - width) / 2 * image.devicePixelRatio())
        y = image.height() // 2
        pixels = [image.pixelColor(col, y).red() for col in range(x, x + round(18 * image.devicePixelRatio()))]
        assert min(pixels) < 30 if light_mode else max(pixels) > 225
        mark = title._scaled_mark[1]
        assert mark.width() == round(18 * image.devicePixelRatio())
        assert any(0 < mark.pixelColor(x, y).alpha() < 255
                   for x in range(mark.width()) for y in range(mark.height()))


def test_compact_header_fits_both_views(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    title = view.grid_title
    view.resize(618, 460)
    qtbot.waitUntil(lambda: title.width() < 300)
    assert view.width() == 618
    assert title.width() >= title.lockup_width()
    left = view._header_leading.geometry().right() + 1
    right = view._header_actions.x()
    assert abs(2 * title.geometry().center().x() - left - right) <= 2
    if view._unified_header:
        assert view.save_button.text() == "Save Approved (0)"
    view.resize(1, 460)
    assert view.width() == view.minimumWidth() == 581
    view._update_save_button(123456789)
    qtbot.waitUntil(lambda: view.save_button.width() >= view.save_button.sizeHint().width())
    assert view.save_button.text().endswith("(123456789)")
    assert view.save_button.accessibleName() == "Save Approved to Lightroom (123456789)"
    assert title.width() >= title.lockup_width()
    view.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: bool(view.photo_name.text()))
    assert view.detail_reset.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert view.detail_reset.accessibleName() == "Reset Photo"
    assert view.detail_reset.toolTip()
    assert view.position.text() == "2 of 3"
    assert not hasattr(view, "header_position")
    view.detail_approve.click()
    qtbot.waitUntil(lambda: view.detail_approve.text() == "Approved")
    apply_theme(view, light_mode=True)
    view.views["Grid"].trigger()
    qtbot.waitUntil(title.isVisible)
    assert view.width() == 581
    assert title.width() >= title.lockup_width()
    view.resize(1120, 740)
    qtbot.waitUntil(lambda: view.save_button.text() == "Save Approved to Lightroom (1)")
    view.views["Retouch"].trigger()
    assert view.detail_reset.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon


def test_workspace_menu_groups_keep_existing_commands(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.windowTitle() == "Light Work"
    assert view.grid_title.text() == "Light Work"
    menus = {action.text(): action.menu() for action in view.menuBar().actions()}

    def items(menu):
        return {action.text(): action for action in menu.actions() if not action.isSeparator()}

    assert list(menus) == ["File", "Edit", "View", "Help"]
    file = items(menus["File"])
    edit = items(menus["Edit"])
    display = items(menus["View"])
    assert file["Save Approved to Lightroom"] is view.save_reviewed
    assert file["Settings…"] is view.shortcut_help
    assert file["Retry Delivery"] is view.retry_delivery
    assert "Processing" not in file and "Close Session" not in file
    assert edit["Reset Photo"] is view.reset_action
    assert edit["Revert to Original"] is view.revert_original
    assert edit["Perform Import Processing"] is view.perform_import_processing
    assert list(edit) == ["Undo", "Redo", "Reset Photo", "Revert to Original",
                          "Perform Import Processing",
                          "Select All", "Deselect All", "Clear Selection"]
    assert view.crop_button.defaultAction() is view.crop_action
    assert view.surface_action.text() == "Surfaces…"
    assert "Previous Photo" not in display and "Next Photo" not in display
    assert display["Toggle Full Screen"] is view.fullscreen_action
    assert "Dark Mode" not in display and "Light Mode" not in display


def test_theme_and_retouch_surround_persist_independently(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert theme_for(view) is DARK
    assert view.canvas.surround.name() == "#2c2c2c"
    view.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: not view.canvas.image.isNull())
    key = view._draft_key()
    stroke = Stroke(
        ((15, 15),), radius=8, strength=100,
        softness=SMOOTH_SELECTION_SOFTNESS, shift_edge=0,
    )
    view.pending_strokes.add(key, stroke)
    view._sync_gestures()
    dark_style = view.styleSheet()

    view._show_preferences()
    dialog = view.shortcut_dialog
    assert dialog.dark_mode.isVisible() and dialog.light_mode.isVisible()
    assert (dialog.dark_mode.text(), dialog.light_mode.text()) == ("Dark Mode", "Light Mode")
    assert dialog.dark_mode.isChecked() and not dialog.light_mode.isChecked()
    qtbot.mouseClick(dialog.light_mode, Qt.MouseButton.LeftButton)
    assert view.styleSheet() != dark_style
    assert theme_for(dialog) is LIGHT
    assert view.pending_strokes.get(key) == (stroke,)
    assert view._draft_key() == key
    assert view.canvas.surround.name() == "#2c2c2c"
    view.canvas.set_surround_color(255)
    light_style = view.styleSheet()
    assert dialog.light_mode.isChecked() and not dialog.dark_mode.isChecked()
    assert view.preferences.load().light_mode
    assert view.preferences.load().retouch_surround == 255
    dialog.close()
    view.close()

    reopened = open_review(tmp_path, qtbot, monkeypatch)
    assert reopened.styleSheet() == light_style
    assert reopened.canvas.surround.name() == "#ffffff"
    reopened._show_preferences()
    reopened_dialog = reopened.shortcut_dialog
    assert reopened_dialog.light_mode.isChecked() and not reopened_dialog.dark_mode.isChecked()
    qtbot.mouseClick(reopened_dialog.dark_mode, Qt.MouseButton.LeftButton)
    assert reopened_dialog.dark_mode.isChecked() and not reopened_dialog.light_mode.isChecked()
    assert reopened.styleSheet() == dark_style
    assert theme_for(reopened_dialog) is DARK
    assert reopened.canvas.surround.name() == "#ffffff"
    assert not reopened.preferences.load().light_mode


def test_review_path(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.active_id == "B"
    grid = view.grid
    qtbot.mouseClick(
        grid.viewport(), Qt.MouseButton.LeftButton, pos=grid.visualItemRect(grid.item(1)).center()
    )
    qtbot.mouseClick(
        grid.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
        pos=grid.visualItemRect(grid.item(2)).center(),
    )
    qtbot.keyClick(grid, Qt.Key.Key_D)
    assert view.current_view == "Retouch"
    assert view.active_id == "B"
    assert view.review_subset == ["B", "C"]
    qtbot.keyClick(view, Qt.Key.Key_Left)
    assert view.active_id == "B"
    qtbot.keyClick(view, Qt.Key.Key_Backslash)
    qtbot.waitUntil(lambda: not view.canvas.image.isNull() and view.canvas.image.pixelColor(0, 0).red() < 100)
    assert not view.save_reviewed.isEnabled()
    view.approve_and_advance.trigger()
    qtbot.waitUntil(lambda: view.active_id == "C")
    assert [key[1] for key in view.state["approvals"]] == ["B"]
    assert view.save_reviewed.isEnabled()
    qtbot.keyClick(view, Qt.Key.Key_Right)
    assert view.active_id == "C"
    qtbot.keyClick(view, Qt.Key.Key_G)
    assert view.selected_ids() == ["B", "C"]


def test_grid_counts_match_visible_selection_and_save_uses_approved_batch(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    assert view.grid_counts.text().split() == ["3", "photos", "·", "1", "selected", "·", "0", "approved"]
    assert view.filter.toolTip() == "Filter Photos"
    assert view.thumb_size.toolTip() == ""
    view._prepare_approval(["A"])
    qtbot.waitUntil(view.save_button.isEnabled)
    assert view.save_button.text() == "Save Approved to Lightroom (1)"
    assert view.save_reviewed.text() == "Save Approved to Lightroom"
    assert view.save_button.toolTip() == "Choose export settings for 1 approved photo"
    assert view.selected_ids() == ["B"]

    view.filter.setCurrentText("Needs Review")
    assert view.grid_counts.text().split() == ["2", "photos", "·", "1", "selected", "·", "1", "approved"]
    qtbot.mouseClick(view.save_button, Qt.MouseButton.LeftButton)
    dialog = view._export_options_dialog
    assert dialog is not None
    dialog.codec.setCurrentIndex(dialog.codec.findData("jpeg"))
    assert dialog.fields.photo_name.toolTip() == view._name(view.state["photos"]["A"])
    dialog.reject()


def test_approve_without_warning_and_return_to_review(tmp_path, qtbot, monkeypatch):
    from PySide6.QtWidgets import QMenu
    from StudioBackdrop.app.views import CARD
    view = open_review(tmp_path, qtbot, monkeypatch)
    item = view._items["C"]
    assert item.data(CARD)["message"] == "Approve"
    assert item.toolTip().splitlines() == [item.text(), "Approve"]
    view.approve_all.trigger()
    qtbot.waitUntil(lambda: len(view.state["approvals"]) == 3)
    assert view.findChild(QMessageBox) is None
    assert item.data(CARD)["message"] == "Approved"
    assert item.toolTip().splitlines() == [item.text(), "Approved", "Approval method · Manual"]
    grid = view.grid
    center = grid.visualItemRect(item).center()
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.RightButton, pos=center)
    assert grid.findChild(QMenu) is None
    assert grid.contextMenuPolicy() != Qt.ContextMenuPolicy.CustomContextMenu
    assert len(view.state["approvals"]) == 3
    pos = _badge_center(grid, item)
    qtbot.waitUntil(lambda: grid._badge_at(pos) is not None)
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    qtbot.waitUntil(lambda: view.state["photos"]["C"]["status"] == "Needs Review")
    assert item.data(CARD)["message"] == "Approve"
    assert {key[1] for key in view.state["approvals"]} == {"A", "B"}


def _badge_center(grid, item):
    rect = grid.visualItemRect(item)
    return rect.bottomLeft() + QPoint(16, -13)


def test_grid_badge_preserves_group_and_uses_clicked_direction(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    grid = view.grid
    qtbot.waitUntil(lambda: grid.visualItemRect(view._items["A"]).isValid())

    def toggle(photo):
        # The status words are part of the target, past the review symbol.
        point = _badge_center(grid, view._items[photo]) + QPoint(31, 0)
        qtbot.waitUntil(lambda: grid._badge_at(point) is not None)
        qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=point)

    def approved():
        return {key[1] for key in view.state["approvals"]}

    toggle("A")
    qtbot.waitUntil(lambda: approved() == {"A"})
    grid.selectAll()
    toggle("B")
    qtbot.waitUntil(lambda: approved() == {"A", "B", "C"})
    assert view.selected_ids() == ["A", "B", "C"]
    view._items["B"].setSelected(False)
    toggle("C")
    qtbot.waitUntil(lambda: approved() == {"B"})
    assert view.selected_ids() == ["A", "C"]
    grid.selectAll()
    toggle("B")
    qtbot.waitUntil(lambda: not approved())
    assert view.selected_ids() == ["A", "B", "C"]
    assert not view.save_reviewed.isEnabled()
    assert view.current_view == "Grid"


@pytest.mark.parametrize("light_mode", [False, True])
def test_grid_approval_matches_retouch(tmp_path, qtbot, monkeypatch, light_mode):
    from StudioBackdrop.app.views import CARD, _card_bounds

    view = open_review(tmp_path, qtbot, monkeypatch)
    apply_theme(view, light_mode=light_mode)
    grid = view.grid
    item = view._items["B"]
    initial_rect = grid.approval_rect(grid.visualItemRect(item), grid.approval_button(item.data(CARD)))
    assert initial_rect.width() >= 96

    def compare_button(label):
        qtbot.waitUntil(lambda: grid._badge_at(_badge_center(grid, item)) is not None)
        qtbot.waitUntil(lambda: "B" not in grid._approval_motion)
        button = grid.approval_button(item.data(CARD))
        cell = grid.visualItemRect(item)
        card = _card_bounds(cell)
        rect = grid.approval_rect(cell, button)
        assert rect == initial_rect
        assert rect.height() == 28
        assert rect.left() - card.left() == card.bottom() - rect.bottom() == 5
        assert grid._badge_at(rect.topLeft())[0] == "B"
        assert grid._badge_at(rect.bottomRight())[0] == "B"
        assert grid._badge_at(rect.bottomLeft() + QPoint(0, 1)) is None
        badge = grid.viewport().grab(rect).toImage()
        view._show_view("Retouch", start_id="B")
        qtbot.waitUntil(view.detail_approve.isVisible)
        header_button = view.detail_approve.grab().toImage()
        assert button.text() == view.detail_approve.text() == label
        assert badge.size() == header_button.size()
        # Rounded corners expose each surface's own background.
        inset = round(6 * badge.devicePixelRatio())
        interior = badge.rect().adjusted(inset, inset, -inset, -inset)
        assert badge.copy(interior) == header_button.copy(interior)
        # Measure the painted glyphs, including the disabled state used during delivery.
        for enabled in (True, False):
            view.detail_approve.setEnabled(enabled)
            image = view.detail_approve.grab().toImage()
            scale = image.devicePixelRatio()
            background = image.pixel(0, image.height() // 2)
            ink = [x for x in range(image.width()) if any(
                image.pixel(x, y) != background
                for y in range(inset, image.height() - inset)
            )]
            assert 9 <= min(ink) / scale <= 13
            trailing = (image.width() - max(ink) - 1) / scale
            assert trailing >= 9
            if label == "Approved":
                assert trailing <= 13
        view.detail_approve.setEnabled(True)
        view._show_view("Grid")

    compare_button("Approve")
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=_badge_center(grid, item))
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["status"] == "Reviewed")
    qtbot.mouseMove(grid.viewport(), grid.visualItemRect(item).center())
    compare_button("Approved")


def test_grid_mouse_and_command_selection(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    grid = view.grid
    view.resize(680, 800)
    view.thumb_size.setValue(view.thumb_size.maximum() - 1)
    grid.doItemsLayout()
    command = Qt.KeyboardModifier.ControlModifier

    def click(i, modifiers=Qt.KeyboardModifier.NoModifier):
        grid.scrollToItem(grid.item(i))
        qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, modifiers,
                         pos=grid.visualItemRect(grid.item(i)).center())
    click(0)
    click(2, command)
    assert view.selected_ids() == ["A", "C"]
    click(0, command)
    assert view.selected_ids() == ["C"]
    click(0)
    click(2, Qt.KeyboardModifier.ShiftModifier)
    assert view.selected_ids() == ["A", "B", "C"]
    qtbot.keyClick(grid, Qt.Key.Key_D, command)
    assert view.selected_ids() == [] and view.current_view == "Grid"
    qtbot.keyClick(grid, Qt.Key.Key_A, command)
    assert view.selected_ids() == ["A", "B", "C"]


@pytest.mark.parametrize("method", ("empty space", "card gap", "shortcut", "menu"))
def test_grid_deselect_clears_selection_and_current_card(tmp_path, qtbot, monkeypatch, method):
    view = open_review(tmp_path, qtbot, monkeypatch)
    grid = view.grid
    view.resize(700, 780)
    grid.doItemsLayout()
    qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton,
                     pos=grid.visualItemRect(grid.item(0)).center())
    grid.selectAll()
    assert view.selected_ids() == ["A", "B", "C"] and grid.currentIndex().isValid()

    if method in {"empty space", "card gap"}:
        if method == "card gap":
            first = grid.visualItemRect(grid.item(0))
            empty = QPoint(first.right(), first.center().y())
        else:
            empty = grid.viewport().rect().bottomRight() - QPoint(3, 3)
        assert grid.itemAt(empty) is None
        qtbot.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=empty)
    elif method == "shortcut":
        qtbot.keyClick(grid, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    else:
        view.deselect_all.trigger()

    assert view.selected_ids() == []
    assert not grid.currentIndex().isValid()
    assert not view.approve_selected.isEnabled()
    assert not view.deselect_all.isEnabled()
    assert "0 selected" in view.grid_counts.text()
    qtbot.keyClick(grid, Qt.Key.Key_Right)
    assert view.selected_ids() == ["A"]


def test_failed_filter_retry_preserves_active_photo(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=render_retry_fixture)
    view.filter.setCurrentText("Failed")
    grid = view.grid
    assert [grid.item(index).isHidden() for index in range(grid.count())] == [
        False, True, True,
    ]
    qtbot.mouseClick(
        grid.viewport(), Qt.MouseButton.LeftButton, pos=grid.visualItemRect(grid.item(0)).center()
    )
    assert view.active_id == "A" and view.retry.isEnabled()
    assert "Fixture processing failure" in grid.item(0).toolTip()
    view.filter.setCurrentText("Needs Review")
    assert view.active_id == "A" and not view.retry.isEnabled()
    view.filter.setCurrentText("Failed")
    assert view.retry.isEnabled()
    view.retry.trigger()
    qtbot.waitUntil(lambda: view.state["photos"]["A"]["result"] is not None)
    assert view.state["photos"]["A"]["job"]["revision"] == 2
    assert view.filter.currentText() == "All photos" and view.active_id == "A"
    assert [grid.item(index).isHidden() for index in range(grid.count())] == [
        False, False, False,
    ]


def test_cancel_requires_visible_selected_grid_target(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="A")
    grid = view.grid
    qtbot.mouseClick(
        grid.viewport(), Qt.MouseButton.LeftButton, pos=grid.visualItemRect(grid.item(0)).center()
    )
    assert view.cancel.isEnabled()
    grid.clearSelection()
    assert view.active_id == "A" and not view.cancel.isEnabled()
    grid.item(0).setSelected(True)
    view.filter.setCurrentText("Needs Review")
    assert view.active_id == "A" and not view.cancel.isEnabled()
    assert view.state["photos"]["A"]["error"] is None


def test_grid_shortcut_ignores_previous_review_subset(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    grid = view.grid
    grid.selectAll()
    qtbot.keyClick(grid, Qt.Key.Key_D)
    assert view.review_subset == ["A", "B", "C"]
    qtbot.keyClick(view, Qt.Key.Key_G)
    qtbot.mouseClick(
        grid.viewport(), Qt.MouseButton.LeftButton, pos=grid.visualItemRect(grid.item(1)).center()
    )
    assert view.active_id == "B" and view.selected_ids() == ["B"]
    qtbot.keyClick(grid, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert view._approval_feedback is None
    assert view.active_id == "B" and grid.currentItem() == grid.item(1)
    assert view.state["photos"]["B"]["status"] == "Needs Review"


@pytest.mark.parametrize("action", ["approve_all", "approve_selected"])
def test_approval_excludes_completion_queued_ahead_of_click(
    tmp_path, qtbot, monkeypatch, action
):
    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="C")
    assert view.state["photos"]["C"]["status"] == "Pending"
    job = view.state["photos"]["C"]["job"]
    with Path(job["input"]).open("rb") as rendition:
        job = {**job, "sha256": hashlib.file_digest(rendition, "sha256").hexdigest()}
    result = render_review_fixture(job, tmp_path / "late-attempt", None)
    result["warnings"] = []
    submit = view.controller.submit

    def complete_before_approval(event):
        if event["type"] == "prepare_approval":
            submit({"type": "ready", "job": job})
            submit({"type": "complete", "result": result})
        submit(event)

    monkeypatch.setattr(view.controller, "submit", complete_before_approval)
    view.grid.selectAll()
    getattr(view, action).trigger()
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["status"] == "Reviewed")
    assert view.state["photos"]["C"]["status"] == "Needs Review"
    assert [key[1] for key in view.state["approvals"]] == ["A", "B"]


def test_rapid_brush_strokes_survive_without_gui_acknowledgment(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.history import edits_for

    view = open_review(tmp_path, qtbot, monkeypatch)
    view._show_view("Retouch", start_id="B")
    view._apply_brush([(0.20, 0.30, 1.0)], False)
    view._apply_brush([(0.65, 0.70, 1.0)], False)
    assert view.state["photos"]["B"]["job"]["revision"] == 1

    qtbot.waitUntil(
        lambda: view.state["photos"]["B"]["job"]["revision"] == 3
        and view.state["photos"]["B"]["result"] is not None,
        timeout=5000,
    )
    edits = edits_for(view.state["photos"]["B"]["job"])
    assert [edit["points"][0][:2] for edit in edits] == [(0.20, 0.30), (0.65, 0.70)]


def test_preset_cannot_reenable_quality_on_incoming_rendition(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app import presets

    view = open_review(tmp_path, qtbot, monkeypatch, held_photo="A")
    assert not hasattr(view, "analysis_quality") and not hasattr(view, "batch_quality")
    assert "sha256" not in view.state["photos"]["A"]["job"]
    path = tmp_path / "settings.json"
    presets.save(path, {"quality": "Fast", "surface_settings": {"wall_smoothing": .2}})
    view._apply_settings(["A"], presets.load(path))
    qtbot.waitUntil(lambda: "surface_settings" in view.state["photos"]["A"]["job"])
    base = json.loads((view._root / "session.json").read_text())["selection"][0]
    publish(view._root / "incoming" / "0.json", base)
    qtbot.waitUntil(lambda: view.state["photos"]["A"]["result"] is not None, timeout=5000)
    job = view.state["photos"]["A"]["job"]
    assert "quality" not in job
    assert job["surface_settings"] == {"wall_smoothing": .2}
    assert job["revision"] == 2
    assert "quality" not in view._preset_source()


def test_batch_settings_preserve_failed_and_canceled_photos_until_retry(
    tmp_path, qtbot, monkeypatch
):
    view = open_review(
        tmp_path, qtbot, monkeypatch, renderer=render_retry_fixture, held_photo="C",
    )
    view.pause_action.trigger()
    view._apply_settings(["B"], {"surface_settings": {"wall_smoothing": .2}})
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["job"]["revision"] == 2)
    assert view.cancel.isEnabled()
    view.cancel.trigger()
    qtbot.waitUntil(lambda: view.state["photos"]["B"]["error"] == "Processing canceled")
    assert view.state["photos"]["A"]["error"] == "Fixture processing failure"

    job = json.loads((view._root / "session.json").read_text())["selection"][2]
    publish(view._root / "incoming" / "2.json", job)
    qtbot.waitUntil(lambda: "sha256" in view.state["photos"]["C"]["job"])
    assert view.state["photos"]["C"]["result"] is None
    view._apply_settings(["C"], {"surface_settings": {"wall_smoothing": .5}})
    qtbot.waitUntil(lambda: "surface_settings" in view.state["photos"]["C"]["job"])

    view.pause_action.trigger()
    qtbot.waitUntil(lambda: view.state["photos"]["C"]["result"] is not None)
    photos = view.state["photos"]
    assert photos["A"]["error"] == "Fixture processing failure"
    assert photos["B"]["error"] == "Processing canceled"
    assert [photos[photo_id]["job"]["revision"] for photo_id in "ABC"] == [1, 2, 2]
    assert not hasattr(view, "batch_quality")
    assert view.approve_all.isEnabled()

    for index, photo_id in enumerate("AB"):
        grid = view.grid
        qtbot.mouseClick(
            grid.viewport(), Qt.MouseButton.LeftButton,
            pos=grid.visualItemRect(grid.item(index)).center(),
        )
        assert view.retry.isEnabled()
        view.retry.trigger()
        qtbot.waitUntil(lambda: view.state["photos"][photo_id]["result"] is not None)
        assert view.state["photos"][photo_id]["job"]["revision"] == index + 2


def test_detail_navigation_updates_single_grid_selection(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.grid.setCurrentItem(view._items["A"])
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    qtbot.keyClick(view.canvas, Qt.Key.Key_Right)
    assert view.active_id == "B"
    qtbot.keyClick(view.canvas, Qt.Key.Key_G)
    assert view.selected_ids() == ["B"]
    qtbot.keyClick(view.grid, Qt.Key.Key_D)
    assert view.active_id == "B"


def render_failed_settings_fixture(job, attempt, stage_callback):
    if job.get("surface_settings"):
        raise ValueError("Analysis failed")
    return render_review_fixture(job, attempt, stage_callback)


@pytest.mark.parametrize("terminal", ["failed", "canceled"])
def test_undo_interrupted_settings_restores_prior_master(tmp_path, qtbot, monkeypatch, terminal):
    renderer = render_failed_settings_fixture if terminal == "failed" else render_review_fixture
    view = open_review(tmp_path, qtbot, monkeypatch, renderer=renderer)
    view._show_view("Retouch", start_id="B")
    prior = view.state["photos"]["B"]["result"]["master"]
    if terminal == "canceled":
        view.pause_action.trigger()
    view._apply_settings(["B"], {"surface_settings": {"wall_smoothing": .4}})
    def row():
        return view.state["photos"]["B"]

    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2)
    if terminal == "canceled":
        view.cancel.trigger()
    qtbot.waitUntil(lambda: bool(row()["error"]))
    assert view.undo_action.isEnabled()
    qtbot.keyClick(view.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3)
    assert row()["result"]["master"] == prior
    assert not row()["error"]


def test_approval_toggle_tracks_the_active_revision(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    button = view.detail_approve
    qtbot.waitUntil(button.isEnabled)
    assert button.text() == "Approve" and not button.isChecked()
    approve_icon = button.icon().pixmap(16, 16).toImage()
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: button.text() == "Approved" and button.isEnabled())
    assert button.isChecked() and button.icon().pixmap(16, 16).toImage() != approve_icon
    assert view.save_reviewed.isEnabled()
    view._step(1)
    assert button.text() == "Approve" and not button.isChecked()
    view._step(-1)
    assert button.text() == "Approved" and button.isChecked()
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: button.text() == "Approve" and not view.state["approvals"])
    assert not button.isChecked() and button.icon().pixmap(16, 16).toImage() == approve_icon
    assert not view.save_reviewed.isEnabled()


def test_retouch_approval_keeps_review_color_while_recording(tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app import views

    reduced = False
    monkeypatch.setattr(views, "reduce_motion_enabled", lambda: reduced)
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.views["Retouch"].trigger()
    button = view.detail_approve
    qtbot.waitUntil(button.isEnabled)
    view.canvas.setFocus()
    background = button.grab().toImage().pixelColor(5, 5)
    submit = view.controller.submit
    queued = []
    monkeypatch.setattr(view.controller, "submit", queued.append)
    qtbot.keyClick(view.canvas, Qt.Key.Key_A)
    assert queued[0]["type"] == "prepare_approval"
    assert not button.isEnabled() and button.text() == "Approve"
    assert button.grab().toImage().pixelColor(5, 5) == background
    monkeypatch.setattr(view.controller, "submit", submit)
    submit(queued[0])
    qtbot.waitUntil(lambda: button._motion.endValue() == 1.0)
    assert button._motion.duration() == 160
    qtbot.waitUntil(lambda: button._motion.currentValue() == 1.0 and button.isEnabled())
    reduced = True
    qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: button.text() == "Approve")
    assert button._motion.currentValue() == 0.0


def test_export_preview_uses_selection_active_photo_and_frozen_approvals(tmp_path, qtbot, monkeypatch):
    view = open_review(tmp_path, qtbot, monkeypatch)
    view.grid.clearSelection()
    for photo_id in ("A", "C"):
        view._items[photo_id].setSelected(True)
    view.export_options.trigger()
    dialog = view._export_options_dialog
    qtbot.waitUntil(lambda: dialog.fields.size.text().startswith("≈"))
    assert dialog.fields.photo_name.text().startswith("2 photos · ≈")
    view._items["C"].setSelected(False)
    assert dialog.fields.photo_name.text() == "A.raw"
    dialog.reject()

    view._show_preferences(panel="Export")
    settings = view.shortcut_dialog
    assert settings.export.photo_name.text() == "A.raw"
    settings.close()

    view.approve_all.trigger()
    qtbot.waitUntil(lambda: len(view._available_save_snapshot()) == 3)
    view.save_reviewed.trigger()
    dialog = view._export_options_dialog
    qtbot.waitUntil(lambda: dialog.fields.size.text().startswith("≈"))
    assert dialog.fields.size_label.text() == "Average per photo"
    assert dialog.fields.photo_name.text().endswith(" total")
    assert len(dialog.fields._last_photos) == 3
    view.grid.clearSelection()
    assert len(dialog.fields._last_photos) == 3
    dialog.reject()
