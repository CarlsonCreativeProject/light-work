import pytest
from PySide6.QtCore import QEvent, Qt, QPointF, QPoint
from PySide6.QtGui import QCursor, QEnterEvent, QKeySequence, QImage, QMouseEvent
from PySide6.QtWidgets import QApplication
from StudioBackdrop.app.crop import CropEditor, Frame
from StudioBackdrop.app.numeric import NumericLabel
from StudioBackdrop.app.preferences import Preferences
from StudioBackdrop.tests.test_window import open_review
from StudioBackdrop.tests.test_preferences_dialog import open_dialog


def editor(qtbot):
    im = QImage(800,640,QImage.Format.Format_RGB32)
    im.fill(Qt.GlobalColor.gray)
    e = CropEditor(im, Frame(0,0,800,640,800,640))
    qtbot.addWidget(e)
    e.resize(940,640)
    e.show()
    return e


def test_cursor_octants_and_handles(qtbot):
    e = editor(qtbot)
    c = e.canvas
    keys = set()
    handles = set()
    for x,y in ((0,-1),(1,-1),(1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1)):
        p = c.middle+QPointF(x*c.box.width()/2,y*c.box.height()/2)
        for position,group in ((p,handles),(p+QPointF(x*16,y*16),keys)):
            qtbot.mouseMove(c,position.toPoint())
            group.add(c.cursor().pixmap().cacheKey())
    assert len(keys)==8 and len(handles)==4 and 0 not in handles


@pytest.mark.parametrize("first_delta, release_delta, locked_delta", [
    ((64, 24), (32, 72), (32, 0)),
    ((24, 64), (72, 32), (0, 32)),
])
def test_shift_held_before_crop_pan_locks_the_initial_direction(
    qtbot, first_delta, release_delta, locked_delta,
):
    e = editor(qtbot)
    canvas = e.canvas
    canvas.frame = original = Frame(80, 60, 640, 520, 800, 640, 35)
    start = canvas.box.center().toPoint()
    shift = Qt.KeyboardModifier.ShiftModifier
    left = Qt.MouseButton.LeftButton

    qtbot.mousePress(canvas, left, shift, start)
    move_with_shift(canvas, start + QPoint(*first_delta))
    qtbot.mouseRelease(canvas, left, shift, start + QPoint(*release_delta))

    assert (canvas.frame.x, canvas.frame.y) == (
        original.x - round(locked_delta[0] / canvas.zoom),
        original.y - round(locked_delta[1] / canvas.zoom),
    )
    assert (canvas.frame.width, canvas.frame.height, canvas.frame.angle) == (640, 520, 35)


def move_with_shift(canvas, pos):
    QApplication.sendEvent(canvas, QMouseEvent(
        QEvent.Type.MouseMove, QPointF(pos), QPointF(canvas.mapToGlobal(pos)),
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.ShiftModifier,
    ))


def test_shift_pan_jitter_does_not_lock_the_axis(qtbot):
    e = editor(qtbot)
    canvas = e.canvas
    original = canvas.frame
    start = canvas.box.center().toPoint()
    shift = Qt.KeyboardModifier.ShiftModifier
    left = Qt.MouseButton.LeftButton

    qtbot.mousePress(canvas, left, shift, start)
    move_with_shift(canvas, start + QPoint(1, 0))
    assert canvas.frame.x < original.x and canvas.frame.y == original.y
    move_with_shift(canvas, start + QPoint(2, 18))
    assert canvas.frame.x == original.x and canvas.frame.y < original.y
    qtbot.mouseRelease(canvas, left, shift, start + QPoint(32, 18))
    assert canvas.frame.x == original.x and canvas.frame.y == original.y - round(18 / canvas.zoom)


def test_shift_key_changes_crop_pan_at_the_current_pointer(qtbot):
    e = editor(qtbot)
    canvas = e.canvas
    canvas.frame = original = Frame(80, 60, 640, 520, 800, 640)
    start = canvas.box.center().toPoint()
    left = Qt.MouseButton.LeftButton
    shift = Qt.Key.Key_Shift

    qtbot.mousePress(canvas, left, pos=start)
    qtbot.mouseMove(canvas, pos=start + QPoint(64, -24))
    diagonal = canvas.frame
    assert diagonal.x < original.x and diagonal.y > original.y
    qtbot.keyPress(canvas, shift)
    assert (canvas.frame.x, canvas.frame.y) == (diagonal.x, original.y)
    qtbot.keyRelease(canvas, shift)
    assert canvas.frame == diagonal

    pos = start + QPoint(-24, 64)
    qtbot.mouseMove(canvas, pos=pos)
    diagonal = canvas.frame
    assert diagonal.x > original.x and diagonal.y < original.y
    qtbot.keyPress(canvas, shift)
    qtbot.mouseRelease(canvas, left, Qt.KeyboardModifier.ShiftModifier, pos)
    assert (canvas.frame.x, canvas.frame.y) == (original.x, diagonal.y)
    qtbot.keyRelease(canvas, shift)
    assert (canvas.frame.x, canvas.frame.y) == (original.x, diagonal.y)


def test_controls(qtbot):
    e = editor(qtbot)
    c = e.canvas
    e.guide.showPopup()
    menu = QApplication.activePopupWidget()
    assert menu.width() >= 126
    assert menu.geometry().top() > e.guide.mapToGlobal(QPoint(0, e.guide.height())).y()
    qtbot.keyClick(menu.choices, Qt.Key.Key_Down)
    qtbot.keyClick(menu.choices, Qt.Key.Key_Return)
    assert c.guide == "Grid"
    e.shield.click()
    assert not c.shield
    e.level.click()
    assert c.straighten
    e.level.click()
    assert not c.straighten
    e.level.click()
    qtbot.mousePress(c,Qt.MouseButton.LeftButton,pos=QPoint(230,201))
    qtbot.mouseRelease(c,Qt.MouseButton.LeftButton,pos=QPoint(430,221))
    assert -6 < c.frame.angle < -5 and not e.level.isChecked()
    e.reset()
    assert c.frame.identity
    e.swap()
    assert (c.frame.width,c.frame.height)==(640,800)
    e.swap()
    assert c.frame.identity
    e.w.setText("0")
    e.accept()
    assert e.error.isVisible()
    e.clear()
    assert not e.error.isVisible() and c.ratio is None


def test_multi_key_editor(qtbot):
    prefs = Preferences()
    dialog = open_dialog(qtbot, prefs)
    dialog.show_panel("Keyboard Shortcuts")
    dialog._key_buttons["crop"].click()
    assert dialog._key_buttons["crop"].text()=="R, C"
    dialog.shortcut.setKeySequence(QKeySequence("U"))
    dialog.add_key.click()
    assert prefs.load().shortcuts["crop"] == ("R","C","U")
    dialog.shortcut.setKeySequence(QKeySequence("S"))
    dialog.add_key.click()
    assert "Already assigned" in dialog.shortcut_error.text()
    dialog.current_keys.setCurrentIndex(1)
    dialog.remove_key.click()
    assert prefs.load().shortcuts["crop"] == ("R","U")


def test_toggle_and_fill(qtbot,tmp_path,monkeypatch):
    v = open_review(tmp_path,qtbot,monkeypatch)
    v.views["Retouch"].trigger()
    def enter(key):
        qtbot.keyClick(v.canvas,key)
        qtbot.waitUntil(lambda:isinstance(QApplication.activeModalWidget(),CropEditor),timeout=2000)
        return QApplication.activeModalWidget()
    for key in (Qt.Key.Key_C,Qt.Key.Key_R):
        e = enter(key)
        qtbot.keyClick(e.canvas,key)
        assert not e.isVisible()
    assert v.set_shortcut("crop",("U","C"))
    e = enter(Qt.Key.Key_U)
    e.canvas.frame = Frame(-8,-8,80,64,64,48,4)
    e.canvas.setFocus()
    qtbot.keyClick(e.canvas, Qt.Key.Key_Enter)
    assert e.isVisible() and e.canvas.busy and not e.apply_button.isVisible()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None, timeout=6000)
    assert v.current_view == "Retouch" and v._crop_wait is None
    row = v.state["photos"][v.active_id]
    assert row["result"] and row["job"]["committed_frames"][0]["settings"]["angle"] == 4


def test_drag_crop_ratio_caption(qtbot):
    e = editor(qtbot)
    e.presets.choose(3)
    assert e.canvas.ratio == .8
    label = next(widget for widget in e.findChildren(NumericLabel) if widget.buddy() is e.w)
    start = label.rect().center()
    qtbot.mousePress(label, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(label, pos=start + QPoint(20, 0))
    assert e.w.text() == "5" and e.canvas.ratio == 1
    qtbot.mouseRelease(label, Qt.MouseButton.LeftButton, pos=start)
    assert e.w.text() == "4" and e.canvas.ratio == .8


def test_hover_arrows_step_crop_ratio_after_choosing_preset(qtbot):
    e = editor(qtbot)
    e.presets.setFocus()
    e.presets.showPopup()
    menu = QApplication.activePopupWidget()
    qtbot.keyClick(menu.choices, Qt.Key.Key_Down)
    qtbot.keyClick(menu.choices, Qt.Key.Key_Down)
    qtbot.keyClick(menu.choices, Qt.Key.Key_Down)
    qtbot.keyClick(menu.choices, Qt.Key.Key_Return)
    assert e.w.text() == "4"
    e.activateWindow()
    e.presets.setFocus()
    label = next(label for label in e.findChildren(NumericLabel) if label.buddy() is e.w)
    QCursor.setPos(label.mapToGlobal(label.rect().center()))
    qtbot.keyClick(e.presets, Qt.Key.Key_Up)
    assert e.w.text() == "4.1" and e.canvas.ratio == .82
    QCursor.setPos(e.w.mapToGlobal(e.w.rect().center()))
    qtbot.keyClick(e.presets, Qt.Key.Key_Down)
    assert e.w.text() == "4" and e.canvas.ratio == .8


def test_migrate_and_keep_custom_c():
    from StudioBackdrop.app.preferences import SETTINGS_KEY
    p = Preferences()
    p.settings.setValue(SETTINGS_KEY, {"shortcuts":{"crop":["R"]}})
    settings = p.load()
    assert settings.shortcuts["crop"] == ("R","C")
    settings.shortcuts["crop"] = ("R",)
    p.save(settings)
    assert p.load().shortcuts["crop"] == ("R",)
    p.settings.setValue(SETTINGS_KEY, {"shortcuts":{"crop":["R"],"next":["C"]}})
    settings = p.load()
    assert settings.shortcuts["crop"] == ("R",) and settings.shortcuts["next"] == ("C",)


def test_control_clicks(qtbot):
    from PySide6.QtWidgets import QPushButton
    e = editor(qtbot)
    for combo, index in ((e.presets,3),(e.guide,2),(e.guide,0)):
        qtbot.mouseClick(combo,Qt.MouseButton.LeftButton,pos=QPoint(combo.width()-9,14))
        menu = QApplication.activePopupWidget()
        assert menu and menu.width() >= 126
        choices = menu.choices
        pos = choices.visualItemRect(choices.item(index)).center()
        qtbot.mouseClick(choices.viewport(), Qt.MouseButton.LeftButton, pos=pos)
        assert combo.currentIndex()==index
    assert e.canvas.guide == "Thirds" and e.canvas.ratio == .8
    assert e.presets.accessibleName() == "Aspect Ratio"
    assert e.presets.toolTip() == "Aspect Ratio"
    assert e.guide.toolTip() == "Crop Guides"
    width_label = next(label for label in e.findChildren(NumericLabel) if label.buddy() is e.w)
    assert width_label.toolTip() == e.w.toolTip() == "Width Ratio"
    assert e.findChild(QPushButton, "cropHelp") is None
    assert not e._title.toolTip()
    assert e.level.toolTip() == "Straighten"
    assert e.level.accessibleDescription() == "Drag along a line that should be level or vertical"
    escape = QKeySequence("Esc").toString(QKeySequence.SequenceFormat.NativeText)
    assert e.cancel_button.toolTip() == f"Cancel · {escape}"
    assert e.apply_button.toolTip() == "Apply Crop"

    def click(label):
        button = next(b for b in e.findChildren(QPushButton) if b.accessibleName().startswith(label))
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    click("Swap")
    assert e.canvas.ratio == 1.25
    click("Clear Ratio")
    assert e.canvas.ratio is None
    click("Reset Frame")
    assert e.canvas.frame.identity
    click("Cancel")
    assert not e.isVisible()


def test_editor_keys_and_shortcut_visibility(qtbot):
    d = open_dialog(qtbot,Preferences())
    d.show_panel("Keyboard Shortcuts")
    d._key_buttons["crop"].click()
    QApplication.processEvents()
    assert not d.add_key.visibleRegion().isEmpty()
    d.close()


@pytest.mark.parametrize("key, modifiers", [
    (Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
    (Qt.Key.Key_Enter, Qt.KeyboardModifier.KeypadModifier),
])
@pytest.mark.parametrize("field_name", ["w", "h"])
def test_ratio_return_commits_the_field_and_keeps_crop_open(qtbot, key, modifiers, field_name):
    e = editor(qtbot)
    field = getattr(e, field_name)
    e.w.setText("4")
    e.h.setText("5")
    e.activateWindow()
    field.setFocus()
    qtbot.waitUntil(field.hasFocus)
    qtbot.keyClick(field, key, modifiers)
    assert e.isVisible() and field.hasFocus()
    assert e.canvas.ratio == 4 / 5
    assert e.settings()["left"] == -144

    e.canvas.setFocus()
    qtbot.keyClick(e.canvas, key, modifiers)
    assert not e.isVisible() and e.settings()["left"] == -144


def test_toggle_after_guide_focus(qtbot):
    e = editor(qtbot)
    e.guide.setFocus()
    qtbot.keyClick(e.guide,Qt.Key.Key_C)
    assert not e.isVisible()


def test_repeated_apply_and_undo(qtbot,tmp_path,monkeypatch):
    v = open_review(tmp_path,qtbot,monkeypatch)
    v.views["Retouch"].trigger()
    qtbot.keyClick(v.canvas,Qt.Key.Key_R)
    qtbot.waitUntil(lambda:isinstance(QApplication.activeModalWidget(),CropEditor))
    e = QApplication.activeModalWidget()
    for angle in (5, 10):
        if e.canvas.result:
            e.edit_again()
        e.canvas.frame = Frame(-8,-8,80,64,64,48,angle)
        qtbot.mouseClick(e.apply_button,Qt.MouseButton.LeftButton)
        assert e.canvas.busy
        qtbot.waitUntil(lambda:e.canvas.result is not None,timeout=8000)
        assert e.job["frame_settings"]["angle"]==angle
    qtbot.keyClick(e.canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert not e.isVisible()
    qtbot.waitUntil(lambda: v.state["photos"][v.active_id]["job"]["frame_settings"]["angle"]==5)


def test_busy_cursor_animates_then_stops(qtbot):
    e = editor(qtbot)
    e.working(True)
    c = e.canvas
    first = c.cursor().pixmap().cacheKey()
    qtbot.waitUntil(lambda: c.cursor().pixmap().cacheKey()!=first,timeout=400)
    e.reveal(c.image)
    assert not e.spinner.isActive() and e.done_button.isVisible()
    qtbot.mouseClick(e.done_button,Qt.MouseButton.LeftButton)
    assert not e.isVisible()


def test_custom_multi_key_route(tmp_path,qtbot,monkeypatch):
    v=open_review(tmp_path,qtbot,monkeypatch)
    v.views["Retouch"].trigger()
    assert v.set_shortcut("remove_brush",("J","U"))
    for key in (Qt.Key.Key_U,Qt.Key.Key_J):
        v.retouch.set_tool("smooth")
        qtbot.keyClick(v.canvas,key)
        assert v.retouch.tool=="remove"
    assert Preferences().load().shortcuts["remove_brush"]==("J","U")
    assert not v.set_shortcut("crop",("R","U"))


def test_cancel_processing_keeps_revision(tmp_path,qtbot,monkeypatch):
    v = open_review(tmp_path,qtbot,monkeypatch)
    v.views["Retouch"].trigger()
    qtbot.keyClick(v.canvas,Qt.Key.Key_C)
    qtbot.waitUntil(lambda:isinstance(QApplication.activeModalWidget(),CropEditor))
    e = QApplication.activeModalWidget()
    assert v.set_shortcut("crop", "Q")
    assert v.set_shortcut("cancel_strokes", "Y")
    assert not e._title.toolTip()
    assert v.crop_button.toolTip() == "Crop and Expand · Q"
    assert e.cancel_button.toolTip() == "Cancel · Y"
    assert e.done_button.toolTip() == "Done · Y"
    e.canvas.frame=Frame(-6,-6,76,60,64,48,5)
    qtbot.keyClick(e.canvas,Qt.Key.Key_Return)
    qtbot.keyClick(e.canvas,Qt.Key.Key_Q)
    assert v._crop_wait is None
    qtbot.waitUntil(lambda: bool(v.state["photos"][v.active_id]["result"] and
                         v.state["photos"][v.active_id]["job"].get("committed_frames")),timeout=6000)


def test_clean_floor_rolloff_has_no_step():
    import numpy as np
    y = np.arange(160,dtype=np.float32)
    tone = 42000 + 1800*(1-np.exp(-y/17))
    rgb = np.repeat(tone[None,:,None],240,axis=0).repeat(3,axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2],np.uint16)
    out = Frame.from_settings({"left":50},rgb.shape).render(rgb,matte)
    np.testing.assert_array_equal(out[:,50:],rgb)
    seam = out[60:180,50,0].mean()-out[60:180,49,0].mean()
    adjacent = out[60:180,51,0].mean()-out[60:180,50,0].mean()
    assert abs(seam-adjacent) < 50


@pytest.mark.parametrize("outside_frame", [False, True])
def test_crop_cursor_matches_the_stationary_pointer_as_editor_opens(
        tmp_path, qtbot, monkeypatch, outside_frame):
    from PySide6.QtGui import QCursor

    workspace = open_review(tmp_path, qtbot, monkeypatch)
    location = QPoint(12, 150) if outside_frame else workspace.rect().center()
    target = workspace.mapToGlobal(location)
    QCursor.setPos(target)
    qtbot.keyClick(workspace.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    canvas = QApplication.activeModalWidget().canvas
    local = QPointF(canvas.mapFromGlobal(target))
    if outside_frame:
        assert canvas.hit(local) == "turn"
        expected = canvas.turn_cursors[canvas.direction(local)]
        assert canvas.cursor().pixmap().cacheKey() == expected.pixmap().cacheKey()
    else:
        assert canvas.hit(local) == "pan"
        assert canvas.cursor().shape() == Qt.CursorShape.OpenHandCursor


@pytest.mark.parametrize("entry", ["shortcut", "toolbar"])
def test_crop_retouch_entry_updates_window_cursor(tmp_path, qtbot, monkeypatch, entry):
    workspace = open_review(tmp_path, qtbot, monkeypatch)
    workspace.views["Retouch"].trigger()
    qtbot.waitUntil(lambda: workspace.canvas.input_enabled and not workspace.canvas.image.isNull())
    position = workspace.canvas.mapToGlobal(workspace.canvas.rect().center())
    QCursor.setPos(position)
    qtbot.mouseMove(workspace.canvas, workspace.canvas.rect().center())
    assert workspace.canvas.cursor().shape() == Qt.CursorShape.BlankCursor
    if entry == "shortcut":
        qtbot.keyClick(workspace.canvas, Qt.Key.Key_R)
    else:
        qtbot.mouseClick(workspace.crop_button, Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    crop = QApplication.activeModalWidget()
    native = crop.windowHandle()
    assert crop.canvas.hit(QPointF(crop.canvas.mapFromGlobal(position))) == "pan"
    assert native.cursor().shape() == Qt.CursorShape.OpenHandCursor
    # Cocoa can clear the window cursor during activation while the canvas
    # retains its cursor and receives no Enter event for the stationary pointer.
    QApplication.processEvents()
    native.setCursor(Qt.CursorShape.ArrowCursor)
    QApplication.sendEvent(crop, QEvent(QEvent.Type.WindowActivate))
    QApplication.processEvents()
    assert native.cursor().shape() == Qt.CursorShape.OpenHandCursor
    for position in (crop.canvas.box.topLeft(), QPointF(10, crop.canvas.middle.y())):
        global_position = crop.canvas.mapToGlobal(position)
        QApplication.sendEvent(crop.canvas, QMouseEvent(
            QEvent.Type.MouseMove, position, global_position,
            Qt.MouseButton.NoButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        ))
        assert native.cursor().pixmap().cacheKey() == crop.canvas.cursor().pixmap().cacheKey() != 0


def test_crop_cocoa_cursor_override_is_scoped_to_canvas(tmp_path, qtbot, monkeypatch):
    workspace = open_review(tmp_path, qtbot, monkeypatch)
    monkeypatch.setattr(QApplication, "platformName", lambda: "cocoa")
    position = workspace.mapToGlobal(workspace.rect().center())
    QCursor.setPos(position)
    qtbot.keyClick(workspace.grid, Qt.Key.Key_R)
    qtbot.waitUntil(lambda: isinstance(QApplication.activeModalWidget(), CropEditor))
    crop = QApplication.activeModalWidget()
    assert QApplication.overrideCursor().shape() == Qt.CursorShape.OpenHandCursor

    def enter(widget, global_pos):
        global_pos = QPointF(global_pos)
        QApplication.sendEvent(widget, QEnterEvent(
            widget.mapFromGlobal(global_pos), crop.mapFromGlobal(global_pos), global_pos,
        ))

    assert QApplication.widgetAt(position) is crop.canvas
    QApplication.sendEvent(crop.canvas, QEvent(QEvent.Type.Leave))
    qtbot.waitUntil(lambda: QApplication.overrideCursor() is not None)

    crop.guide.showPopup()
    assert QApplication.overrideCursor() is None
    crop.guide.hidePopup()
    enter(crop.canvas, position)
    assert QApplication.overrideCursor().shape() == Qt.CursorShape.OpenHandCursor

    global_pos = crop.w.mapToGlobal(crop.w.rect().center())
    QCursor.setPos(global_pos)
    enter(crop.w, global_pos)
    assert QApplication.overrideCursor() is None

    QCursor.setPos(position)
    enter(crop.canvas, position)
    assert QApplication.overrideCursor().shape() == Qt.CursorShape.OpenHandCursor
    qtbot.keyClick(crop.canvas, Qt.Key.Key_Escape)
    assert QApplication.overrideCursor() is None
