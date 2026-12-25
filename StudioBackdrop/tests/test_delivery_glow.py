import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import QListWidgetItem, QStyle, QStyleOptionViewItem

from StudioBackdrop.app.theme import DARK, LIGHT
from StudioBackdrop.app.views import CARD, CardDelegate, PhotoGrid


@pytest.mark.parametrize("theme", [DARK, LIGHT])
@pytest.mark.parametrize("width, ratio", [(68, 1), (220, 2)])
def test_delivery_glow_survives_selection_and_focus(qtbot, theme, width, ratio):
    grid = PhotoGrid()
    qtbot.addWidget(grid)
    grid.setProperty("studioLightMode", theme is LIGHT)
    delegate = CardDelegate(None, grid)
    item = QListWidgetItem(grid)
    option = QStyleOptionViewItem()
    option.rect = QRect(0, 0, width, width + 60)
    flags = QStyle.StateFlag

    def paint(delivery, state=flags.State_None, padding=0):
        item.setData(CARD, dict(name="Photo", position=1, revision=1, active=False,
                                toggleable=False, status="Reviewed", message="Approved",
                                selection_preview=QImage(), delivery=delivery))
        option.state = state
        padded = option.rect.adjusted(-padding, -padding, padding, padding)
        image = QImage(padded.size() * ratio, QImage.Format.Format_RGB32)
        image.setDevicePixelRatio(ratio)
        image.fill(QColor(theme.window))
        with QPainter(image) as painter:
            painter.translate(padding, padding)
            delegate.paint(painter, option, grid.indexFromItem(item))
        return image

    x = width * ratio // 2

    def check_selected_rim(image, rim):
        assert image.pixel(x, 3 * ratio) == rim.rgb()
        if ratio == 2:
            # The outermost full pixels of a 3.2-point rim straddle the center.
            assert image.pixel(x, 4) == image.pixel(x, 9) == rim.rgb()

    plain = paint(None)
    assert plain.pixelColor(x, 2 * ratio) == QColor(theme.window)
    assert plain.pixelColor(x, 3 * ratio) == QColor(theme.border)
    for delivery, color in (("Exported", "#53996f"), ("Exporting", "#ca9c48"),
                            ("Failed Delivery", "#c97170")):
        idle = paint(delivery)
        assert idle.pixelColor(x, 3 * ratio) == QColor(color)
        assert idle.pixelColor(x, 2 * ratio) != QColor(theme.window)
        assert idle.pixelColor(x, ratio) != idle.pixelColor(x, 2 * ratio)
        assert idle.pixelColor(x, idle.height() - 1 - 3 * ratio) == QColor(color)
        focused = paint(delivery, flags.State_HasFocus)
        selected = paint(delivery, flags.State_Selected)
        assert focused.pixelColor(x, 3 * ratio) == QColor(color)
        check_selected_rim(selected, QColor(color))
        assert paint(delivery, flags.State_Selected | flags.State_HasFocus) == selected
        for offset in (ratio, 2 * ratio):
            def chroma(image):
                rgb = image.pixelColor(x, offset).getRgb()[:3]
                return max(rgb) - min(rgb)

            assert chroma(selected) > chroma(focused) > chroma(idle)
        edge = selected.pixelColor(x, 0).getRgb()[:3]
        assert max(edge) - min(edge) <= 12
        assert selected.pixelColor(x, 4 * ratio) != idle.pixelColor(x, 4 * ratio)
        interior = idle.rect().adjusted(10 * ratio, 10 * ratio, -10 * ratio, -10 * ratio)
        assert selected.copy(interior) == focused.copy(interior) == idle.copy(interior)

    selected = paint(None, flags.State_Selected)
    assert selected.pixelColor(x, 3 * ratio) == QColor(theme.focus)
    if ratio == 2:
        assert selected.pixelColor(x, 6) == selected.pixelColor(x, 7) == QColor(theme.focus)
        assert selected.pixelColor(x, 4) != QColor(theme.focus)
        assert selected.pixelColor(x, 9) != QColor(theme.focus)
    focused = paint(None, flags.State_HasFocus)
    assert focused.pixelColor(x, 2 * ratio) == QColor(theme.window)
    assert focused.pixelColor(x, 3 * ratio) == QColor(theme.focus)
    assert selected.pixelColor(x, 0) == QColor(theme.window)
    assert selected.pixelColor(x, 2 * ratio) != QColor(theme.window)
    assert selected.pixelColor(x, 6 * ratio) == plain.pixelColor(x, 6 * ratio)
    assert selected.copy(interior) == plain.copy(interior)
    padded = paint(None, flags.State_Selected, padding=3)
    for edge in (QRect(0, 0, padded.width(), 3 * ratio),
                 QRect(0, padded.height() - 3 * ratio, padded.width(), 3 * ratio),
                 QRect(0, 0, 3 * ratio, padded.height()),
                 QRect(padded.width() - 3 * ratio, 0, 3 * ratio, padded.height())):
        outside = padded.copy(edge)
        blank = QImage(outside)
        blank.fill(QColor(theme.window))
        assert outside == blank

    for state in (flags.State_None, flags.State_Selected, flags.State_HasFocus,
                  flags.State_Selected | flags.State_HasFocus):
        edited = paint("Edited", state)
        ordinary = paint(None, state)
        for edge in (QRect(0, 0, edited.width(), 9 * ratio),
                     QRect(0, edited.height() - 9 * ratio, edited.width(), 9 * ratio),
                     QRect(0, 0, 9 * ratio, edited.height()),
                     QRect(edited.width() - 9 * ratio, 0, 9 * ratio, edited.height())):
            assert edited.copy(edge) == ordinary.copy(edge)
