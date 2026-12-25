import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QColor, QHelpEvent
from PySide6.QtWidgets import (
    QApplication, QLabel, QListWidget, QListWidgetItem, QPushButton, QStyle,
    QStyleOptionSpinBox, QVBoxLayout, QWidget,
)

from StudioBackdrop.app.hover import install_hover, show_hover
from StudioBackdrop.app.preferences_dialog import _PreferenceNumber
from StudioBackdrop.app.theme import DARK, LIGHT, apply_theme, style_dialog


def _send_tip(widget, pos=None):
    pos = widget.rect().center() if pos is None else pos
    event = QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos))
    QApplication.sendEvent(widget, event)
    popup = install_hover().popup
    assert popup is not None and popup.isVisible()
    return popup


def _pixel(image, x, y):
    scale = image.devicePixelRatio()
    return image.pixelColor(round(x * scale), round(y * scale))


@pytest.mark.parametrize("theme", [DARK, LIGHT])
def test_hover_keeps_tool_name_and_key_on_one_line_without_taking_focus(qtbot, theme):
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    button = QPushButton("Stay focused")
    layout.addWidget(button)
    heading = QWidget()
    caption = QLabel("Refine Studio Selection Brush", heading)
    QVBoxLayout(heading).addWidget(caption)
    heading.setToolTip("Refine Studio Selection Brush · B")
    layout.addWidget(heading)
    apply_theme(window, light_mode=theme is LIGHT)
    window.show()
    window.activateWindow()
    button.setFocus()
    qtbot.waitUntil(button.hasFocus)

    popup = _send_tip(caption)
    assert popup._heading.toPlainText() == caption.text()
    assert popup._heading.firstBlock().layout().lineCount() == 1
    assert popup._key == "B"
    assert button.hasFocus()
    assert popup.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    image = popup.grab().toImage()
    assert _pixel(image, 1, 1).alpha() == 0
    assert _pixel(image, 8, popup.height() / 2) == QColor(theme.panel)
    qtbot.keyClick(button, Qt.Key.Key_Escape)
    assert not popup.isVisible()


def test_grid_item_tooltip_keeps_plain_lines_and_hides_over_other_items(qtbot):
    view = QListWidget()
    qtbot.addWidget(view)
    first = QListWidgetItem("First", view)
    first.setToolTip("First · B")
    second = QListWidgetItem("Second", view)
    lines = "Second · Notes\nNeeds Review\nManual review requested"
    second.setToolTip(lines)
    apply_theme(view, light_mode=False)
    view.show()
    viewport = view.viewport()
    first_pos = view.visualItemRect(first).center()
    second_pos = view.visualItemRect(second).center()
    qtbot.mouseMove(viewport, first_pos)
    popup = _send_tip(viewport, first_pos)
    assert popup._heading.toPlainText() == first.toolTip()
    assert popup._key == ""
    qtbot.mouseMove(viewport, second_pos)
    assert not popup.isVisible()
    assert _send_tip(viewport, second_pos)._heading.toPlainText() == lines


def test_preferences_steppers_show_the_setting_description(qtbot):
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    stepper = _PreferenceNumber()
    stepper.setValue(5)
    stepper.setToolTip("A description of this setting")
    layout.addWidget(stepper)
    style_dialog(window, "preferences")
    window.show()
    option = QStyleOptionSpinBox()
    stepper.initStyleOption(option)

    for sub in (QStyle.SubControl.SC_SpinBoxUp, QStyle.SubControl.SC_SpinBoxDown):
        control = stepper.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, option, sub, stepper)
        popup = _send_tip(stepper, control.center())
        assert popup._heading.toPlainText() == stepper.toolTip()


def test_explicit_help_clamps_to_screen_and_does_not_consume_clicks(qtbot):
    button = QPushButton("Help")
    qtbot.addWidget(button)
    apply_theme(button, light_mode=True)
    button.show()
    available = button.screen().availableGeometry()
    tip = "First paragraph.\n\n" + "Long paragraph about Crop and Expand. " * 10
    show_hover(button, available.bottomRight(), tip)
    popup = install_hover().popup
    assert popup.isVisible()
    assert available.contains(popup.frameGeometry())
    assert popup._heading.toPlainText() == tip
    assert popup._key == ""
    with qtbot.waitSignal(button.clicked):
        qtbot.mouseClick(button, Qt.MouseButton.LeftButton)
    assert not popup.isVisible()
