import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QMainWindow
from StudioBackdrop.app.composition import Frame
from StudioBackdrop.app.crop import CropEditor
from StudioBackdrop.app.theme import DARK, LIGHT, apply_theme


def test_recorded_drags(qtbot):
    image = QImage(800, 640, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.gray)
    editor = CropEditor(image, Frame(0, 0, 800, 640, 800, 640))
    qtbot.addWidget(editor)
    editor.resize(1050, 780)
    editor.show()
    c = editor.canvas
    def drag(point, delta, mod=Qt.KeyboardModifier.NoModifier):
        start = point.toPoint()
        qtbot.mousePress(c, Qt.MouseButton.LeftButton, mod, start)
        qtbot.mouseRelease(c, Qt.MouseButton.LeftButton, mod, start+QPoint(*delta))
        return c.frame
    f = drag(c.box.topRight(), (36, -24))
    assert f.width > 800 and f.height > 640 and f.x == 0 and f.y + f.height == 640
    g = drag(c.box.bottomLeft() + (c.box.bottomRight()-c.box.bottomLeft())*.5, (0, 12))
    assert g.width == f.width and g.height > f.height
    h = drag(c.box.topRight(), (-180, 0), Qt.KeyboardModifier.ShiftModifier)
    assert abs(h.width/h.height - g.height/g.width) < .005
    j = drag(c.box.topRight(), (20, 10), Qt.KeyboardModifier.AltModifier)
    assert abs(2*j.x+j.width-2*h.x-h.width) <= 1 and j.height < h.height
    k = drag(c.box.topRight(), (10, -10), Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier)
    assert abs(k.width/k.height-j.width/j.height) < .005
    assert abs(2*k.y+k.height-2*j.y-j.height) <= 1
    assert drag(c.box.center(), (12, 5)).x < k.x
    assert drag(c.box.topRight()+QPoint(14,-14), (0, 35)).angle > 0
    assert Frame.from_settings(editor.settings(), (640,800)) == c.frame


def test_preview_surround_and_ratio(qtbot):
    image = QImage(800, 640, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.gray)
    window = QMainWindow()
    qtbot.addWidget(window)
    apply_theme(window, light_mode=False)
    editor = CropEditor(image, Frame(0, 0, 800, 640, 800, 640), parent=window)
    qtbot.addWidget(editor)
    editor.resize(1000, 700)
    editor.show()
    assert editor.canvas.grab().toImage().pixelColor(8, 8).name() == DARK.preview
    photo_pixel = editor.canvas.grab().toImage().pixelColor(editor.canvas.middle.toPoint())
    apply_theme(window, light_mode=True)
    assert editor.canvas.grab().toImage().pixelColor(8, 8).name() == LIGHT.preview
    assert editor.canvas.grab().toImage().pixelColor(editor.canvas.middle.toPoint()) == photo_pixel
    editor.w.setText("4")
    editor.h.setText("5")
    assert editor.constrain()
    assert editor.canvas.frame.width == 512
    editor.swap()
    assert editor.canvas.frame.width/editor.canvas.frame.height == pytest.approx(1.25, abs=.002)
    editor.reset()
    assert editor.settings() == {}
    editor.w.setText("-4")
    editor.h.setText("-5")
    assert not editor.constrain()


def test_shield_only_dims_excluded_content(qtbot):
    image = QImage(800, 640, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    editor = CropEditor(image, Frame(0, 0, 800, 640, 800, 640))
    qtbot.addWidget(editor)
    editor.resize(1000, 700)
    editor.show()
    c = editor.canvas
    c.drag = (1, -1)
    c.base = c.frame
    c.start = c.box.topRight()
    c.move_to(c.start+QPoint(-100,90), Qt.KeyboardModifier.AltModifier)
    shot = c.grab().toImage()
    assert shot.pixelColor(c.middle.toPoint()).red() == 255
    assert shot.pixelColor(c.box.topLeft().toPoint()-QPoint(15,15)).red() < 220


def test_crossing_previous_boundary(qtbot):
    image = QImage(800, 640, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.white)
    editor = CropEditor(image, Frame(-60,-68,924,775,800,640,4.1))
    qtbot.addWidget(editor)
    editor.resize(834, 658)
    editor.show()
    c = editor.canvas
    c.zoom = 367/800
    c.drag = (1,-1)
    c.base = c.frame
    c.start = c.box.topRight()
    c.move_to(c.start+QPoint(-32,-36), Qt.KeyboardModifier.ShiftModifier)
    assert c.grab().toImage().pixelColor(c.middle.toPoint()).red() == 255


def test_explicit_ratio_stays_consistent(qtbot):
    image = QImage(800,640,QImage.Format.Format_RGB32)
    editor = CropEditor(image, Frame(0,0,800,640,800,640))
    qtbot.addWidget(editor)
    editor.resize(1000,700)
    editor.show()
    editor.presets.setCurrentIndex(3)
    editor.preset(3)
    c = editor.canvas
    c.drag = (1,-1)
    c.base = c.frame
    c.start = c.box.topRight()
    c.move_to(c.start+QPoint(110,60), Qt.KeyboardModifier.ShiftModifier)
    assert abs(c.frame.width/c.frame.height-.8) < .003


def test_framing_toolbar_overflow_and_flags_expansion(qtbot):
    image = QImage(800, 640, QImage.Format.Format_RGB32)
    editor = CropEditor(image, Frame(0, 0, 800, 640, 800, 640))
    qtbot.addWidget(editor)
    editor.resize(1120, 738)
    editor.show()

    def control_row(control):
        return control.mapTo(editor.bar, QPoint()).y()

    qtbot.waitUntil(lambda: control_row(editor.apply_button) == control_row(editor.presets))
    editor.resize(581, 738)
    qtbot.waitUntil(editor.more.isVisible)
    assert editor.width() == 581 and editor.bar.height() == 44
    assert editor._title_icon.isVisible() and editor._title_name.isHidden()
    assert not editor.fill.isVisible()
    for control in (editor.presets, editor.w, editor.h, editor.more,
                    editor.cancel_button, editor.apply_button):
        assert control_row(control) == control_row(editor.apply_button)
        assert control.visibleRegion().boundingRect() == control.rect()

    qtbot.mouseClick(editor.more, Qt.MouseButton.LeftButton)
    assert editor.guide.isVisible() and editor.shield.isVisible()
    qtbot.keyClick(editor.guide, Qt.Key.Key_Escape)
    assert editor.isVisible() and not editor._more_popup.isVisible()
    qtbot.mouseClick(editor.more, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(editor.guide, Qt.MouseButton.LeftButton)
    choices = QApplication.activePopupWidget().choices
    grid = choices.visualItemRect(choices.item(1)).center()
    qtbot.mouseClick(choices.viewport(), Qt.MouseButton.LeftButton, pos=grid)
    assert editor.canvas.guide == "Grid"
    if not editor._more_popup.isVisible():
        qtbot.mouseClick(editor.more, Qt.MouseButton.LeftButton)
    qtbot.mouseClick(editor.level, Qt.MouseButton.LeftButton)
    assert editor.canvas.straighten and not editor._more_popup.isVisible()
    center = editor.canvas.middle.toPoint()
    qtbot.mousePress(editor.canvas, Qt.MouseButton.LeftButton, pos=center)
    qtbot.mouseRelease(editor.canvas, Qt.MouseButton.LeftButton, pos=center + QPoint(100, 20))
    assert editor.canvas.frame.angle and not editor.canvas.straighten
    editor.reset()
    editor.w.setFocus()
    qtbot.keyClicks(editor.w, "1.23456")
    qtbot.waitUntil(lambda: editor.w.width() >= editor.w.fontMetrics().horizontalAdvance("1.23456") + 14)
    assert editor.w.text() == "1.23456"
    editor.clear()
    editor.resize(1120, 738)
    qtbot.waitUntil(editor.guide.isVisible)
    assert not editor.more.isVisible() and editor._title_name.isVisible()

    canvas = editor.canvas
    start = canvas.box.topRight().toPoint()
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, pos=start)
    qtbot.mouseMove(canvas, pos=start + QPoint(15, -15))
    assert editor.fill.isVisible()
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=start + QPoint(15, -15))
    assert canvas.frame.extends_source
    qtbot.mouseClick(editor.reset_button, Qt.MouseButton.LeftButton)
    assert canvas.frame.identity and not editor.fill.isVisible()
    qtbot.keyClick(canvas, Qt.Key.Key_Return)
    assert not editor.isVisible()
