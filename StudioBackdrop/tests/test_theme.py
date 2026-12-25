import pytest
from PySide6.QtCore import QAbstractAnimation, QPoint, Qt
from PySide6.QtGui import QAccessible, QColor
from PySide6.QtWidgets import QDialog, QMainWindow, QPushButton, QStyle, QStyleOptionButton, QVBoxLayout, QWidget

from StudioBackdrop.app import theme as appearance
from StudioBackdrop.app.theme import DARK, LIGHT, ThemeCheckBox, ThemeSwitch, apply_theme, style_dialog, theme_for


def _luminance(color):
    channels = QColor(color).getRgbF()[:3]
    linear = [channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
              for channel in channels]
    return sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


@pytest.mark.parametrize("theme", [DARK, LIGHT])
def test_neutral_surfaces_and_semantic_text_contrast(theme):
    for surface in (theme.window, theme.panel, theme.inset, theme.field, theme.control,
                    theme.card, theme.preview, theme.disabled_fill):
        assert len(set(QColor(surface).getRgb()[:3])) == 1, surface

    for text, background in ((theme.text, theme.panel), (theme.text_muted, theme.window),
                             (theme.text, theme.selection), (theme.on_primary, theme.primary),
                             (theme.review, theme.approval_review), (theme.success, theme.approval_approved)):
        dark, light = sorted((_luminance(text), _luminance(background)))
        assert (light + 0.05) / (dark + 0.05) >= 4.5, (text, background)


def _pixel(widget, x, y):
    image = widget.grab().toImage()
    scale = image.devicePixelRatio()
    return image.pixelColor(round(x * scale), round(y * scale))


@pytest.mark.parametrize("style", ["workspace", "preferences", "crop"])
def test_open_dialogs_keep_focus_and_repaint_primary_controls_in_both_modes(qtbot, style):
    window = QMainWindow()
    dialog = QDialog(window)
    layout = QVBoxLayout(dialog)
    primary = QPushButton("Apply")
    primary.setProperty("primary", True)
    primary.setFixedSize(100, 28)
    disabled = QPushButton("Unavailable")
    disabled.setProperty("primary", True)
    disabled.setEnabled(False)
    layout.addWidget(primary)
    layout.addWidget(disabled)
    qtbot.addWidget(window)
    qtbot.addWidget(dialog)
    style_dialog(dialog, style)
    dialog.show()
    dialog.activateWindow()
    primary.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(primary.hasFocus)

    for theme in (DARK, LIGHT, DARK):
        apply_theme(window, light_mode=theme is LIGHT)
        assert theme_for(primary) is theme
        assert primary.hasFocus()
        assert _pixel(primary, 50, 1) == QColor(theme.on_primary)
        assert _pixel(primary, 10, 7) == QColor(theme.primary)
        assert _pixel(disabled, 10, 7) == QColor(theme.disabled_fill)


@pytest.mark.parametrize("theme", [DARK, LIGHT])
def test_checked_indicator_has_a_visible_tick(qtbot, theme):
    window = QMainWindow()
    control = ThemeCheckBox("Show selection", checked=True)
    window.setCentralWidget(control)
    qtbot.addWidget(window)
    apply_theme(window, light_mode=theme is LIGHT)
    window.show()

    option = QStyleOptionButton()
    control.initStyleOption(option)
    indicator = control.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, control)
    shot = control.grab().toImage()
    scale = shot.devicePixelRatio()
    ink = QColor(theme.checkbox_ink).getRgb()[:3]
    pixels = [shot.pixelColor(round(x * scale), round(y * scale)).getRgb()[:3]
              for y in range(indicator.top(), indicator.bottom() + 1)
              for x in range(indicator.left(), indicator.right() + 1)]
    assert sum(max(abs(channel - target) for channel, target in zip(pixel, ink)) < 16
               for pixel in pixels) >= 3


@pytest.mark.parametrize("theme", (DARK, LIGHT))
def test_switch_click_keyboard_and_accessible_state(qtbot, monkeypatch, theme):
    reduced_motion = False
    monkeypatch.setattr(appearance, "reduce_motion_enabled", lambda: reduced_motion)
    window = QMainWindow()
    switch = ThemeSwitch("Protect Subject")
    window.setCentralWidget(switch)
    qtbot.addWidget(window)
    apply_theme(window, light_mode=theme is LIGHT)
    window.show()
    window.activateWindow()
    switch.setFocus(Qt.FocusReason.TabFocusReason)
    qtbot.waitUntil(switch.hasFocus)
    accessible = QAccessible.queryAccessibleInterface(switch)
    assert accessible.text(QAccessible.Text.Name) == "Protect Subject"
    assert accessible.state().checkable and not accessible.state().checked

    off_thumb = _pixel(switch, 12, switch.height() // 2)
    assert off_thumb == QColor(theme.on_primary)
    with qtbot.waitSignal(switch._animation.finished, timeout=1000):
        qtbot.keyClick(switch, Qt.Key.Key_Space)
        assert accessible.state().checked
        assert switch._animation.state() == QAbstractAnimation.State.Running
    assert _pixel(switch, 12, switch.height() // 2) == QColor(theme.switch_on)
    assert _pixel(switch, 26, switch.height() // 2) == off_thumb

    reduced_motion = True
    qtbot.mouseClick(switch, Qt.MouseButton.LeftButton, pos=QPoint(switch.width() - 3, switch.height() // 2))
    assert not accessible.state().checked
    assert switch._animation.state() == QAbstractAnimation.State.Stopped
    assert _pixel(switch, 12, switch.height() // 2) == off_thumb
    switch.setEnabled(False)
    qtbot.mouseClick(switch, Qt.MouseButton.LeftButton)
    assert not switch.isChecked()


@pytest.mark.parametrize("theme", [DARK, LIGHT])
def test_switch_focus_edge_is_neutral_and_keyboard_only(qtbot, monkeypatch, theme):
    monkeypatch.setattr(appearance, "reduce_motion_enabled", lambda: True)
    window = QMainWindow()
    body = QWidget()
    layout = QVBoxLayout(body)
    other = QPushButton("Other control")
    switch = ThemeSwitch("Protect Subject")
    layout.addWidget(other)
    layout.addWidget(switch)
    window.setCentralWidget(body)
    qtbot.addWidget(window)
    apply_theme(window, light_mode=theme is LIGHT)
    window.show()
    window.activateWindow()
    other.setFocus()
    qtbot.waitUntil(other.hasFocus)

    y = (switch.height() - 16) // 2 - 2
    idle_edge = _pixel(switch, 19, y)
    qtbot.mouseMove(switch, switch.rect().center())
    assert _pixel(switch, 19, y) == idle_edge
    qtbot.mouseClick(switch, Qt.MouseButton.LeftButton)
    assert switch.hasFocus() and switch.isChecked()
    assert _pixel(switch, 19, y) == idle_edge

    other.setFocus()
    qtbot.keyClick(other, Qt.Key.Key_Tab)
    assert switch.hasFocus()
    focus_edge = _pixel(switch, 19, y)
    assert focus_edge != idle_edge
    assert len(set(focus_edge.getRgb()[:3])) == 1

    qtbot.mouseClick(switch, Qt.MouseButton.LeftButton)
    assert switch.hasFocus() and not switch.isChecked()
    assert _pixel(switch, 19, y) == idle_edge
