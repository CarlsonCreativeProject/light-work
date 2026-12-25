"""Theme-aware monochrome icons for Qt widgets and custom controls."""

from functools import lru_cache
from math import ceil

from PySide6.QtCore import QByteArray, QObject, QPointF, QSize, Qt
from PySide6.QtGui import QColor, QCursor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .icon_geometry import ICON_ALIASES, SVG_FRAGMENTS
from .theme import DARK, theme_for


def icon_svg_fragment(name):
    """Return the approved SVG elements, with currentColor ink on a 24-unit grid."""
    return SVG_FRAGMENTS.get(ICON_ALIASES.get(name, name), "")


@lru_cache(maxsize=256)
def _icon_renderer(name, color):
    geometry = icon_svg_fragment(name).replace("currentColor", color)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{geometry}</svg>'
    return QSvgRenderer(QByteArray(svg.encode()))


def paint_tool_symbol(painter, name, bounds, color):
    """Paint the icon directly within a QRectF using a CSS color or QColor."""
    if isinstance(color, QColor):
        color = color.name()
    _icon_renderer(name, color).render(painter, bounds)


def tool_icon(name, color=None, *, theme=DARK):
    icon = QIcon()
    for mode, ink in ((QIcon.Mode.Normal, color or theme.icon),
                      (QIcon.Mode.Disabled, theme.disabled_text)):
        renderer = _icon_renderer(name, ink)
        for scale in (1, 2, 3):
            pixmap = QPixmap(20 * scale, 20 * scale)
            pixmap.fill(Qt.GlobalColor.transparent)
            with QPainter(pixmap) as painter:
                renderer.render(painter)
            pixmap.setDevicePixelRatio(scale)
            icon.addPixmap(pixmap, mode)
    return icon


_ICON_NAME = "studioToolIcon"


def _assign_icon(target, name, theme):
    color = theme.on_primary if target.property("primary") else None
    if state := target.property("reviewState"):
        color = {"approved": theme.success, "review": theme.review}.get(state, color)
    icon = tool_icon(name, color, theme=theme)
    if size := target.property("studioIconSize"):
        target.setPixmap(icon.pixmap(QSize(size, size), target.devicePixelRatioF()))
    else:
        target.setIcon(icon)


def set_tool_icon(owner, target, name, *, label_size=None):
    """Set a monochrome icon that follows the workspace appearance."""
    target.setProperty(_ICON_NAME, name)
    if label_size is not None:
        target.setProperty("studioIconSize", label_size)
    _assign_icon(target, name, theme_for(owner))


def refresh_tool_icons(widget, theme):
    for target in widget.findChildren(QObject):
        name = target.property(_ICON_NAME)
        if name:
            _assign_icon(target, name, theme)


def lasso_cursor(*, freehand, operation, dpr):
    size = ceil(25 * dpr)
    pixmap = QPixmap(size, size)
    pixmap.setDevicePixelRatio(dpr)
    pixmap.fill(Qt.GlobalColor.transparent)
    tip = QPointF(2, 2)
    arrow = QPainterPath(tip)
    arrow.lineTo(8.6, 8.1)
    arrow.lineTo(5, 8.1)
    arrow.lineTo(2, 11)
    arrow.closeSubpath()

    loop = QPainterPath(QPointF(7, 15.9))
    if freehand:
        loop.cubicTo(4.4, 12.5, 9.6, 8.8, 14.6, 8.8)
        loop.cubicTo(20.9, 8.8, 21.2, 13.9, 16.1, 16)
        loop.cubicTo(12.5, 17.5, 8.3, 16.9, 7, 15.9)
    else:
        loop.lineTo(9.2, 10.6)
        loop.lineTo(17.3, 8.8)
        loop.lineTo(20, 13)
        loop.lineTo(15, 16.9)
        loop.lineTo(7, 15.9)
    loop.cubicTo(10.7, 16.7, 11.6, 20.3, 8.4, 20.2)

    badge = QPainterPath()
    if operation in {"add", "subtract"}:
        badge.moveTo(16.5, 20.3)
        badge.lineTo(22, 20.3)
        if operation == "add":
            badge.moveTo(19.25, 17.55)
            badge.lineTo(19.25, 23.05)
    elif operation == "intersect":
        badge.moveTo(17.2, 18.2)
        badge.lineTo(21.3, 22.3)
        badge.moveTo(21.3, 18.2)
        badge.lineTo(17.2, 22.3)

    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(Qt.GlobalColor.black)
        painter.setPen(QPen(Qt.GlobalColor.white, 1.25, Qt.PenStyle.SolidLine,
                            Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        painter.drawPath(arrow)
        for color, width in ((Qt.GlobalColor.white, 2.65), (Qt.GlobalColor.black, 1.25)):
            pen = QPen(color, width, Qt.PenStyle.SolidLine,
                       Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.strokePath(loop, pen)
            painter.strokePath(badge, pen)
    return QCursor(pixmap, int(tip.x()), int(tip.y()))
