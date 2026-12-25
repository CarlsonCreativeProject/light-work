"""Display-pixel coverage for the brush draft and adjustment preview."""

from functools import lru_cache
from math import atan2, ceil, degrees, floor, hypot, pi

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPolygonF, QRadialGradient


@lru_cache(maxsize=32)
def _gradient_profile(hardness):
    # Interpolate smoothstep in a 16-bit mask. The stops are interpolation
    # knots, so neither the position nor the opacity jumps between stops.
    samples = np.linspace(0, 1, 33)
    return tuple((hardness + (1 - hardness) * sample, _gray(1 - sample**2 * (3 - 2 * sample)))
                 for sample in samples)


def _gray(value):
    return QColor.fromRgbF(value, value, value)


def brush_mask(bounds, dpr):
    image = QImage(ceil(bounds.width() * dpr), ceil(bounds.height() * dpr), QImage.Format.Format_RGBX64)
    image.setDevicePixelRatio(dpr)
    image.fill(Qt.GlobalColor.black)
    return image


def draw_feather(painter, points, radius, hardness, dpr):
    """Draw the peak of the swept brush's circular coverage."""
    stops = _gradient_profile(hardness)
    # Drop redundant input samples to a fraction of a physical pixel.
    if len(points) > 2:
        vertices = np.asarray([(point.x(), point.y()) for point in points], np.float32)
        points = [QPointF(float(x), float(y))
                  for x, y in cv2.approxPolyDP(vertices, .25 / dpr, False).reshape(-1, 2)]
    # The mask already fades to zero at the outer contour. Paint abutting
    # pieces with the same pixel rules along their shared interior boundaries.
    painter.save()
    narrow = radius * (1 - hardness) * dpr < 2
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, narrow)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Lighten)
    segments = []
    for start, end in zip(points, points[1:]):
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = hypot(dx, dy)
        if not length:
            continue
        normal = QPointF(-dy, dx) * (radius / length)
        gradient = QLinearGradient(start, start + normal)
        gradient.setSpread(QLinearGradient.Spread.ReflectSpread)
        gradient.setStops(stops)
        painter.setBrush(gradient)
        painter.drawPolygon(QPolygonF([start + normal, end + normal, end - normal, start - normal]))
        segments.append((start, end, atan2(-dy, dx)))
    if narrow:
        for point in points:
            _draw_cap(painter, point, radius, stops, 0, 2 * pi)
    elif segments:
        start, _, first = segments[0]
        _, end, last = segments[-1]
        _draw_cap(painter, start, radius, stops, first + pi / 2, pi)
        _draw_cap(painter, end, radius, stops, last - pi / 2, pi)
        for (_, point, previous), (_, _, current) in zip(segments, segments[1:]):
            turn = (current - previous + pi) % (2 * pi) - pi
            if turn:
                outside = -pi / 2 if turn > 0 else pi / 2
                _draw_cap(painter, point, radius, stops, previous + outside, turn)
    else:
        _draw_cap(painter, points[0], radius, stops, 0, 2 * pi)
    painter.restore()


def blend_feather(painter, points, radius, hardness, affected, bounds, dpr,
                  *, subtraction=None, continuing=False):
    """Combine a swept pass with the pending grayscale mask."""
    affected = affected.intersected(QRectF(bounds))
    if affected.isEmpty():
        return
    origin, matte, x0, y0 = _feather_matte(points, radius, hardness, affected, bounds, dpr)
    channels = np.frombuffer(matte.bits(), dtype=np.uint16).reshape(matte.height(), matte.width(), 4)
    painter.save()
    if subtraction is None:
        if continuing:
            point = points[0]
            joint_area = QRectF(point.x() - radius, point.y() - radius, 2 * radius, 2 * radius)
            joint_area = joint_area.intersected(affected)
            if not joint_area.isEmpty():
                _, joint, jx, jy = _feather_matte([point], radius, hardness, joint_area, bounds, dpr)
                _continue_feather(channels, joint, jx - x0, jy - y0)
        # Screen is the source-over union of two normalized coverage fields.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Screen)
    else:
        # Turn luminance into black pixel opacity so SourceOver reduces the
        # old paint by its complement, once for this entire gesture.
        matte.reinterpretAsFormat(QImage.Format.Format_RGBA64_Premultiplied)
        channels[:, :, 3] = channels[:, :, 0]
        channels[:, :, :3] = 0
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setOpacity(subtraction)
    painter.drawImage(origin, matte)
    painter.restore()


def _feather_matte(points, radius, hardness, affected, bounds, dpr):
    # Keep temporary masks on the same physical pixel grid as the draft.
    x0 = floor((affected.left() - bounds.left()) * dpr)
    y0 = floor((affected.top() - bounds.top()) * dpr)
    x1 = ceil((affected.right() - bounds.left()) * dpr)
    y1 = ceil((affected.bottom() - bounds.top()) * dpr)
    origin = QPointF(bounds.left() + x0 / dpr, bounds.top() + y0 / dpr)
    matte = QImage(x1 - x0, y1 - y0, QImage.Format.Format_RGBX64)
    matte.setDevicePixelRatio(dpr)
    matte.fill(Qt.GlobalColor.black)
    with QPainter(matte) as mask:
        mask.translate(-origin)
        draw_feather(mask, points, radius, hardness, dpr)
    return origin, matte, x0, y0


def _continue_feather(channels, joint, left, top):
    height, width = joint.height(), joint.width()
    target = channels[top:top + height, left:left + width, :3]
    start = np.frombuffer(joint.constBits(), dtype=np.uint16).reshape(height, width, 4)[:, :, 0]
    for row in range(0, height, 128):
        prior = start[row:row + 128]
        pixels = target[row:row + 128]
        additional = np.subtract(pixels[:, :, 0], prior, dtype=np.float32)
        np.maximum(additional, 0, out=additional)
        additional *= 65535
        additional /= np.maximum(65535 - prior, 1)
        pixels[:] = np.rint(additional).astype(np.uint16)[:, :, None]


def _draw_cap(painter, point, radius, stops, start, sweep):
    # A coincident Qt focal point can round the discriminant below zero at
    # an exactly centered physical pixel and leave a pinhole in the mask.
    focal = point + QPointF(.001, .001)
    gradient = QRadialGradient(point, radius, focal)
    gradient.setStops(stops)
    painter.setBrush(gradient)
    # A little angular overlap prevents a one-pixel gap from pie tessellation.
    low, high = sorted((start, start + sweep))
    margin = min(.25, 1 / radius)
    arc = QRectF(point.x() - radius, point.y() - radius, radius * 2, radius * 2)
    if high - low + 2 * margin >= 2 * pi:
        painter.drawEllipse(arc)
    else:
        start16 = round(degrees(low - margin) * 16)
        end16 = round(degrees(high + margin) * 16)
        painter.drawPie(arc, start16, end16 - start16)


_DITHER = np.random.default_rng(0).integers(0, 16, size=(64, 64), dtype=np.uint8)


@lru_cache(maxsize=8)
def _color_levels(rgba, opacity, dither):
    color = QColor.fromRgba(rgba)
    gray = np.linspace(0, opacity, 4096)
    channels = np.array([color.blue(), color.green(), color.red(), 255])
    # Use a common threshold for alpha and all three premultiplied channels
    # to keep rounding from adding isolated colored pixels.
    thresholds = (np.arange(16) + .5) / 16 if dither else np.array([.5])
    table = (gray[:, None, None] * channels + thresholds[None, :, None]).astype(np.uint8)
    table[-1] = np.rint(opacity * channels).astype(np.uint8)
    return table.view(np.uint32).reshape(table.shape[:2])


def tint_brush_mask(mask, bounds, color, opacity, *, dither=True):
    """Tint high-precision coverage once and dither the 8-bit display image."""
    dpr = mask.devicePixelRatioF()
    width, height = mask.width(), mask.height()
    gray = np.frombuffer(mask.constBits(), dtype=np.uint16).reshape(height, width, 4)[:, :, 0]
    layer = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
    layer.setDevicePixelRatio(dpr)
    output = np.frombuffer(layer.bits(), dtype=np.uint32).reshape(height, width)
    table = _color_levels(color.rgba(), opacity, dither)
    if dither:
        rows = (np.arange(height) + round(bounds.y() * dpr)) % _DITHER.shape[0]
        columns = (np.arange(width) + round(bounds.x() * dpr)) % _DITHER.shape[1]
        for start in range(0, height, 128):
            end = start + 128
            output[start:end] = table[gray[start:end] >> 4, _DITHER[rows[start:end, None], columns]]
    else:
        output[:] = table[gray >> 4, 0]
    return layer


def radial_preview(bounds, center, radius, hardness, color, opacity, dpr):
    disk = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
    visible = disk.intersected(bounds)
    if visible.isEmpty():
        return None, QImage()
    area = visible.toAlignedRect()
    mask = brush_mask(area, dpr)
    with QPainter(mask) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.translate(-area.topLeft())
        painter.setClipRect(bounds)
        if hardness < 1:
            draw_feather(painter, [center], radius, hardness, dpr)
        else:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(Qt.GlobalColor.white)
            painter.drawEllipse(center, radius, radius)
    return area.topLeft(), tint_brush_mask(mask, area, color, opacity, dither=hardness < 1)
