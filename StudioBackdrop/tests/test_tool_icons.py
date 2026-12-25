import pytest
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter

from StudioBackdrop.app.icon_geometry import ICON_ALIASES, SVG_FRAGMENTS
from StudioBackdrop.app.theme import DARK, LIGHT
from StudioBackdrop.app.tool_icons import paint_tool_symbol, tool_icon


@pytest.mark.parametrize("name", sorted(SVG_FRAGMENTS.keys() | ICON_ALIASES.keys()))
def test_icon_geometry_renders(qapp, name):
    image = tool_icon(name).pixmap(QSize(20, 20), 2).toImage()
    assert any(image.pixelColor(x, y).alpha() > 150
               for y in range(image.height()) for x in range(image.width()))


@pytest.mark.parametrize("theme", [DARK, LIGHT])
def test_filled_icon_uses_normal_and_disabled_ink(qapp, theme):
    icon = tool_icon("selection_replace", theme=theme)
    for mode, color in ((QIcon.Mode.Normal, theme.icon),
                        (QIcon.Mode.Disabled, theme.disabled_text)):
        image = icon.pixmap(QSize(20, 20), 2, mode).toImage()
        assert image.pixelColor(20, 20) == QColor(color)


@pytest.mark.parametrize(("name", "rear", "overlap", "front"), [
    ("selection_subtract", 255, 0, 0),
    ("selection_intersect", 0, 255, 0),
])
def test_subtract_and_intersect_render_distinct_regions(qapp, name, rear, overlap, front):
    image = QImage(96, 96, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as painter:
        paint_tool_symbol(painter, name, QRectF(0, 0, 96, 96), QColor("#808080"))

    assert image.pixelColor(24, 24).alpha() == rear
    assert image.pixelColor(48, 48).alpha() == overlap
    assert image.pixelColor(72, 72).alpha() == front
    assert image.pixelColor(48, 33) == QColor("#808080")
