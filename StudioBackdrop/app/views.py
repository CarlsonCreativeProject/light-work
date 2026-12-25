"""Native review surfaces and bounded, display-only image decoding."""

from dataclasses import dataclass
from math import ceil, hypot, sqrt
from sys import platform

import cv2
import numpy as np
import tifffile
from PySide6.QtCore import (
    QEasingCurve, QEvent, QModelIndex, QObject, QPersistentModelIndex, QPoint, QPointF, QRunnable,
    QRect, QRectF, QSize, QSizeF,
    Qt, QThreadPool, QTimer, Signal, Slot, QVariantAnimation,
)
from PySide6.QtGui import (
    QActionGroup, QColor, QColorSpace, QContextMenuEvent, QFont, QFontDatabase, QFontMetrics,
    QFontMetricsF, QGuiApplication, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform,
)
from PySide6.QtWidgets import (
    QApplication, QColorDialog, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget, QMenu, QPushButton, QScrollArea,
    QSizePolicy, QStyle, QStyledItemDelegate, QTableWidget, QTableWidgetItem, QTabWidget, QToolButton,
    QVBoxLayout, QWidget,
)
from studio_backdrop import color, image_io

from .dropdowns import AnchoredComboBox
from .adaptive_smooth import overlap_segments
from .brush_preview import blend_feather, brush_mask, draw_feather, radial_preview, tint_brush_mask
from .canvas import PhotoCanvas, mask_image, source_at
from .composition import CURRENT_EXTENSION_VERSION, EDGES, MAX_MARGIN, Frame, validate_frame_settings
from .display import DisplayTarget, native_image, srgb_profile, tile_image, to_display
from .masks import closes_remove_loop, remove_path
from .motion import reduce_motion_enabled
from .numeric import NumericLabel
from .preferences import DEFAULT_RETOUCH_SURROUND, RETOUCH_SURROUND_COLORS
from .progress_ui import COMPLETION_DISPLAY_MS, ProgressMotion, paint_progress
from .repairs import REPAIR_LABELS, SELECTION_TOOLS
from .sampling import normalized_point
from .scrolling import enable_wheel_scrolling, stop_wheel_scrolling
from .scratch import DecodedCache
from .strokes import SMOOTH_SELECTION_SOFTNESS, Stroke
from .surfaces import CONTROLS, settings_for
from .theme import LIGHT, ThemeSwitch, style_dialog, theme_for
from .tool_icons import lasso_cursor, paint_tool_symbol, set_tool_icon
from .treatment import MODES, REPLACEMENTS, Replacement, match

PHOTO_ID = Qt.ItemDataRole.UserRole
CARD = PHOTO_ID + 1
THUMBNAIL_MAX_COLUMNS = 10
THUMBNAIL_DEFAULT_COLUMNS = 5
THUMBNAIL_PREVIEW_EDGES = (384, 1200)
_DETAIL_PREVIEW_EDGE = 1800

class ElidedLabel(QLabel):
    """Keep the full filename available while it fits in a centered column."""

    def __init__(self, *, show_tooltip=True):
        super().__init__()
        self._full_text = ""
        self._show_tooltip = show_tooltip
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def setText(self, text):
        self._full_text = text
        if self._show_tooltip:
            self.setToolTip(text)
        self.setAccessibleName(text)
        self._fit_text()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_text()

    def _fit_text(self):
        text = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideMiddle, self.width())
        super().setText(text)


def _resize(array, edge):
    height, width = array.shape[:2]
    scale = min(1, edge / max(height, width))
    if scale == 1:
        return np.ascontiguousarray(array)
    return cv2.resize(
        array, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _mask_alpha(path):
    alpha = (tifffile.memmap(path, mode="r") if str(path).endswith(".tif") else
             cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED))
    if alpha is None or alpha.ndim != 2 or alpha.dtype not in (np.uint8, np.uint16):
        raise ValueError("Invalid subject mask")
    return alpha


def _preview(path, edge, mask, display_profile=None):
    if mask == "protected":
        # Remove protects every nonzero native sample, even 1/65535 coverage.
        pixels = cv2.compare(_mask_alpha(path), 0, cv2.CMP_GT)
        height, width = pixels.shape
        return QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_Alpha8).copy()
    if mask:
        return mask_image(_resize(_mask_alpha(path), edge), mask)
    else:
        photo = image_io.read(path)
        if isinstance(edge, tuple):
            height, width = photo.rgb.shape[:2]
            scale = min(1., edge[0] / width, edge[1] / height)
            size = max(1, round(width * scale)), max(1, round(height * scale))
            rgb = (photo.rgb if scale == 1 else
                   cv2.resize(photo.rgb, size, interpolation=cv2.INTER_AREA))
        else:
            rgb = _resize(photo.rgb, edge)
        if display_profile is not None:
            return tile_image(rgb, photo.icc, DisplayTarget(profile=display_profile))
        if edge == _DETAIL_PREVIEW_EDGE:
            return native_image(rgb, photo.icc)
        values = rgb.astype(np.float32) / np.iinfo(rgb.dtype).max
        if not color.is_srgb(photo.icc):
            values = color.encode(color.convert(values, photo.icc).clip(0, 1))
        pixels = np.rint(values * 255).astype(np.uint8)
        fmt = QImage.Format.Format_RGB888
    height, width = pixels.shape[:2]
    image = QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
    image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    return image


class _Decode(QRunnable):
    def __init__(self, key, finished):
        super().__init__()
        self.key = key
        self.finished = finished

    def run(self):
        try:
            image = _preview(*self.key)
        except (OSError, ValueError, RuntimeError, MemoryError, cv2.error):
            image = QImage()
        self.finished.emit(self.key, image)


def _mask_outline(alpha, width, height):
    binary = cv2.compare(alpha, (np.iinfo(alpha.dtype).max + 1) // 2, cv2.CMP_GE)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    path = QPainterPath()
    sx, sy = width / alpha.shape[1], height / alpha.shape[0]
    for contour in contours:
        if len(contour) == 1:
            x, y = contour[0, 0]
            path.addRect(x * sx, y * sy, sx, sy)
            continue
        points = QPolygonF([QPointF((int(x) + .5) * sx, (int(y) + .5) * sy)
                            for x, y in contour[:, 0]])
        path.addPolygon(points)
        path.closeSubpath()
    return path


class _ReadOutline(QRunnable):
    def __init__(self, key, finished):
        super().__init__()
        self.key = key
        self.finished = finished

    def run(self):
        _, paths, width, height = self.key
        outlines = (QPainterPath(), QPainterPath())
        for path in paths:
            try:
                alpha = _mask_alpha(path)
                detail = _mask_outline(alpha, width, height)
                preview = _resize(alpha, 1800)
                fit = detail if preview.shape == alpha.shape else _mask_outline(preview, width, height)
                outlines = (detail, fit if not fit.isEmpty() else detail)
                break
            except (OSError, ValueError, RuntimeError, MemoryError, cv2.error):
                continue
        self.finished.emit(self.key, outlines)


class PreviewCache(QObject):
    updated = Signal(tuple)
    _decoded = Signal(tuple, QImage)

    def __init__(self, parent, *, budget_percent=60):
        super().__init__(parent)
        self._cache = DecodedCache(budget_percent)
        self._pending = set()
        self._current_detail = None
        self._detail_jobs = {}
        self._grid_jobs = {}
        self._grid_target = None
        self._grid_fallbacks = {}
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._decoded.connect(self._store, Qt.ConnectionType.QueuedConnection)

    def get(self, path, *, detail=False, mask=False, large_thumbnail=False,
            display_profile=None, enqueue=True, current_detail=False, grid_size=None):
        if current_detail and self._current_detail is not None:
            previous = self._current_detail
            if previous.key[0] != path and self._pool.tryTake(previous):
                self._pending.discard(previous.key)
                self._detail_jobs.pop(previous.key)
                self._current_detail = None
        if not path:
            return None
        edge = grid_size or (_DETAIL_PREVIEW_EDGE if detail else THUMBNAIL_PREVIEW_EDGES[int(large_thumbnail)])
        key = path, edge, mask
        if display_profile is not None:
            key += (display_profile,)
        if grid_size and (grid_size, display_profile) != self._grid_target:
            # A slider drag or display change supersedes queued Grid work.
            # Keep the running read and any higher priority Retouch jobs.
            self._grid_target = grid_size, display_profile
            for old_key, job in tuple(self._grid_jobs.items()):
                if self._pool.tryTake(job):
                    self._pending.discard(old_key)
                    del self._grid_jobs[old_key]
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if enqueue and key not in self._pending:
            self._pending.add(key)
            decode = _Decode(key, self._decoded)
            if grid_size:
                decode.setAutoDelete(False)
                self._grid_jobs[key] = decode
            if current_detail:
                # Only take queued jobs. Keep Qt from deleting this runnable
                # while the cache can still use its identity to cancel it.
                decode.setAutoDelete(False)
                self._current_detail = decode
                self._detail_jobs[key] = decode
            self._pool.start(decode, priority=2 if current_detail else int(detail))
        if grid_size or (not enqueue and not detail and not mask):
            # Keep only a cache key here so the RAM budget still controls eviction.
            fallback = self._grid_fallbacks.get((path, display_profile))
            if fallback:
                return self._cache.get(fallback)
        return None

    def display_image(self, image, profile):
        key = "embedded-preview", image.cacheKey(), profile
        cached = self._cache.get(key)
        if cached is None:
            if not image.colorSpace().isValid():
                image = QImage(image)
                image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
            cached = to_display(image, DisplayTarget(profile=profile))
            self._cache.put(key, cached, max(1, cached.sizeInBytes()))
        return cached

    @Slot(tuple, QImage)
    def _store(self, key, image):
        if self._grid_jobs.pop(key, None) and not image.isNull():
            profile = key[3] if len(key) > 3 else None
            self._grid_fallbacks[key[0], profile] = key
        if self._current_detail is not None and self._current_detail.key == key:
            self._current_detail = None
        self._detail_jobs.pop(key, None)
        self._pending.discard(key)
        self._cache.put(key, image, max(1, image.sizeInBytes()))
        self.updated.emit(key)

    def set_budget(self, budget_percent):
        self._cache.set_budget(budget_percent)

    def close(self):
        self._pool.clear()
        self._pool.waitForDone()


def _fitted(frame, image):
    size = image.size().scaled(frame.size(), Qt.AspectRatioMode.KeepAspectRatio)
    target = QRect(0, 0, size.width(), size.height())
    target.moveCenter(frame.center())
    return target


def _photo(painter, frame, image, outline=None):
    if image is not None and not image.isNull():
        ratio = painter.device().devicePixelRatioF()
        physical = QRect(round(frame.x() * ratio), round(frame.y() * ratio),
                         round(frame.width() * ratio), round(frame.height() * ratio))
        fitted = _fitted(physical, image)
        target = QRectF(fitted.x() / ratio, fitted.y() / ratio,
                        fitted.width() / ratio, fitted.height() / ratio)
        painter.drawImage(target, image)
        if outline is not None:
            painter.drawImage(target, outline)


_CARD_INSET = 3
_CARD_GAP = 8
_REVIEW_ROW_HEIGHT = 32
_NAME_HEIGHT = 24
_STATUS_TEXT_OFFSET = 25
_APPROVAL_STATES = ("Needs Review", "Reviewed")


class ApprovalMotion(QVariantAnimation):
    def __init__(self, parent):
        super().__init__(parent)
        self.setDuration(160)
        self.setEasingCurve(QEasingCurve.Type.InOutSine)
        self.setStartValue(0.0)
        self.setEndValue(1.0)

    def change(self, approved, *, animate):
        start = self.currentValue()
        self.stop()
        target = float(approved)
        self.setStartValue(start if animate else target)
        self.setEndValue(target)
        self.setCurrentTime(0)
        if animate and start != target:
            self.start()
            return True
        return False


def _approval_color(start, end, fraction):
    return QColor.fromRgbF(*(a + (b - a) * fraction for a, b in
                            zip(QColor(start).getRgbF(), QColor(end).getRgbF(), strict=True)))


class ApprovalButton(QToolButton):
    """The review toggle shared by the Retouch header and Grid cards."""

    _icon_inset = 9.5
    _icon_gap = 5
    _trailing_inset = 10.5

    def __init__(self, parent=None, *, action=None):
        super().__init__(parent)
        self.setObjectName("approvalToggle")
        self.setIconSize(QSize(16, 16))
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._identity = None
        self._busy = False
        self._motion = ApprovalMotion(self)
        self._motion.valueChanged.connect(lambda: self.update())
        if action is None:
            self.setCheckable(True)
        else:
            self.setDefaultAction(action)

    def set_approved(self, approved, *, identity=None, busy=False):
        target = self.defaultAction() or self
        target.setChecked(approved)
        target.setText("Approved" if approved else "Approve")
        state = "approved" if approved else "review"
        changed = self.property("reviewState") != state
        if changed:
            self.setProperty("reviewState", state)
            target.setProperty("reviewState", state)
            set_tool_icon(self, target, "approve" if approved else "unapproved")
        if changed or self._identity != identity:
            self._motion.change(approved, animate=changed and identity is not None
                                and self._identity == identity and self.isVisible()
                                and not reduce_motion_enabled())
        self._identity = identity
        if self._busy != busy:
            self._busy = busy
            self.update()

    def _label_font(self):
        # Grid paints on the viewport while Retouch paints on the button.
        # Resolve point sizes once in widget pixels for both measurement and drawing.
        font = self.font()
        font.setPixelSize(self.fontInfo().pixelSize())
        return font

    def sizeHint(self):
        # Reserve both labels so switching states keeps the adjacent delivery text in place.
        metrics = QFontMetricsF(self._label_font(), self)
        label_width = max(metrics.horizontalAdvance(label) for label in ("Approve", "Approved"))
        width = self._icon_inset + self.iconSize().width() + self._icon_gap + label_width + self._trailing_inset
        return QSize(max(96, ceil(width)), max(self.fontMetrics().height(), self.iconSize().height()) + 12)

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, event):
        with QPainter(self) as painter:
            self.paint_badge(painter, self.rect(), enabled=self.isEnabled() or self._busy,
                             hovered=self.isEnabled() and self.underMouse(), pressed=self.isDown(),
                             focused=self.hasFocus(), fraction=self._motion.currentValue())

    def paint_badge(self, painter, rect, *, enabled, hovered, pressed, focused=False,
                    fraction=None, compact=False):
        theme = theme_for(self)
        if fraction is None:
            fraction = float(self.isChecked())
        background = _approval_color(
            theme.approval_review,
            theme.approval_approved_hover if hovered or pressed else theme.approval_approved,
            fraction,
        ) if enabled else QColor(theme.disabled_fill)
        foreground = _approval_color(theme.review, theme.success, fraction) if enabled else QColor(theme.disabled_text)
        border = QColor(theme.focus if focused else theme.review) if (
            enabled and (focused or ((hovered or pressed) and fraction == 0))
        ) else background
        painter.save()
        painter.setClipRect(rect)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(background)
        painter.setPen(QPen(border, 2))
        painter.drawRoundedRect(QRectF(rect).adjusted(1, 1, -1, -1), 5, 5)
        painter.setFont(self._label_font())
        size = self.iconSize()
        left = rect.left() + ((rect.width() - size.width()) / 2 if compact else self._icon_inset)
        icon = QRectF(left, rect.top() + (rect.height() - size.height()) / 2, size.width(), size.height())
        for symbol, opacity in (("unapproved", 1.0 - fraction), ("approve", fraction)):
            if opacity > 0:
                painter.setOpacity(opacity)
                paint_tool_symbol(painter, symbol, icon, foreground)
        painter.setOpacity(1.0)
        if not compact:
            painter.setPen(foreground)
            label = QRectF(rect)
            label.setLeft(icon.right() + self._icon_gap)
            label.setRight(label.right() - self._trailing_inset)
            painter.drawText(label,
                             Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.restore()


def _status_font(font, emphasized):
    if emphasized:
        font.setWeight(font.Weight.DemiBold)
    return font


def _status_rect(cell, card, font):
    metrics = QFontMetrics(font)
    # Qt elides against fractional glyph widths. Leave room beyond the rounded advance.
    width = _STATUS_TEXT_OFFSET + metrics.horizontalAdvance(card["message"]) + 9
    row = _status_row(cell)
    row.setWidth(min(width, row.width()))
    return row


def _status_row(cell):
    card = _card_bounds(cell)
    return QRect(cell.left() + _CARD_GAP, card.bottom() + 1 - _REVIEW_ROW_HEIGHT,
                 max(0, cell.width() - 2 * _CARD_GAP), _REVIEW_ROW_HEIGHT)


def _card_bounds(cell):
    return cell.adjusted(_CARD_INSET, _CARD_INSET, -_CARD_INSET, -_CARD_INSET)


def _badge(painter, icon, status, theme):
    name, color = {
        "Pending": ("grid_pending", theme.text_muted),
        "Failed": ("grid_failed", theme.error),
    }[status]
    paint_tool_symbol(painter, name, icon, color)
    return QColor(color)


class PhotoGrid(QListWidget):
    approval_clicked = Signal(str)

    def __init__(self):
        super().__init__()
        enable_wheel_scrolling(self)
        self._display_window = None
        self.display_profile = srgb_profile()
        self.setMouseTracking(True)
        self._pressed_badge = None
        self._empty_press = None
        self._hovered_badge = None
        self._card_progress = {}
        self._approval_motion = {}
        self._approval_buttons = {}
        for status in _APPROVAL_STATES:
            button = ApprovalButton(self)
            button.set_approved(status == "Reviewed")
            button.hide()
            self._approval_buttons[status] = button
        self._column_count = None
        self._resize_anchor = None
        self._relayout_in_progress = False

    def begin_card_resize(self):
        stop_wheel_scrolling(self)
        self._resize_anchor = self._grid_anchor()

    def end_card_resize(self):
        self._resize_anchor = None

    def set_column_count(self, count):
        if self._column_count != count:
            self._column_count = count
            self._layout_cards()

    def resizeEvent(self, event):
        # Qt reflows during resizeEvent. Capture the photo in the outgoing
        # viewport first, before the narrower geometry can move it out of view.
        anchor = None
        if not self._relayout_in_progress and self._column_count is not None and event.oldSize().isValid():
            stop_wheel_scrolling(self)
            anchor = self._grid_anchor(QRect(QPoint(), event.oldSize()))
        super().resizeEvent(event)
        self._layout_cards(previous_anchor=anchor)

    def indexAt(self, position):
        index = super().indexAt(position)
        if index.isValid() and _card_bounds(self.visualRect(index)).contains(position):
            return index
        return QModelIndex()

    def _grid_anchor(self, viewport=None):
        if viewport is None:
            viewport = self.viewport().rect()
        center = viewport.center()
        current = self.currentItem()
        rect = self.visualItemRect(current) if current is not None and current.isSelected() else QRect()
        if viewport.intersects(rect):
            index = self.indexFromItem(current)
        else:
            # A short last row may leave the viewport center over an empty cell.
            leading_x = viewport.right() if self.isRightToLeft() else viewport.left()
            index = super().indexAt(center)
            if not index.isValid():
                index = super().indexAt(QPoint(leading_x, center.y()))
            if not index.isValid():
                index = super().indexAt(QPoint(leading_x, viewport.top()))
            rect = self.visualRect(index)
        visible = rect.intersected(viewport)
        if not visible.isEmpty():
            y = visible.center().y() + .5
            return QPersistentModelIndex(index), (y - rect.top()) / rect.height(), y / viewport.height()
        return None

    def _layout_cards(self, *, previous_anchor=None):
        if self._column_count is None or self._relayout_in_progress:
            return
        viewport = self.maximumViewportSize()
        # Reserve the scrollbar rail and one point before Qt's wrap boundary.
        # Each column gets the same integer width. The final partial row uses
        # those same columns from the leading edge.
        width = viewport.width() - self.verticalScrollBar().sizeHint().width() - 1
        cell_width = max(2 * _CARD_INSET + 1, width // self._column_count)
        photo_height = round((cell_width - 2 * _CARD_INSET) * 1.25)
        cell = QSize(cell_width, photo_height + _NAME_HEIGHT + _REVIEW_ROW_HEIGHT + 2 * _CARD_INSET)
        if cell == self.gridSize() and previous_anchor is None:
            return

        stop_wheel_scrolling(self)
        anchor = self._resize_anchor or previous_anchor or self._grid_anchor()
        self._relayout_in_progress = True
        try:
            if cell != self.gridSize():
                self.setGridSize(cell)
            self.doItemsLayout()
            if anchor is not None and anchor[0].isValid() and not self.isRowHidden(anchor[0].row()):
                index, card_fraction, viewport_fraction = anchor
                index = QModelIndex(index)
                rect = self.visualRect(index)
                height = self.viewport().height()
                top = round(viewport_fraction * height - card_fraction * rect.height())
                room = height - rect.height()
                if self.selectionModel().isSelected(index):
                    top = max(min(0, room), min(top, max(0, room)))
                bar = self.verticalScrollBar()
                bar.setValue(bar.value() + rect.top() - top)
        finally:
            self._relayout_in_progress = False

    def approval_button(self, card):
        return None if card["active"] else self._approval_buttons.get(card["status"])

    def update_card_approval(self, item, previous, revision, status):
        photo_id = item.data(PHOTO_ID)
        motion = self._approval_motion.get(photo_id)
        eligible = (previous.get("revision") == revision and previous.get("status") in _APPROVAL_STATES
                    and status in _APPROVAL_STATES and self.isVisible() and not item.isHidden()
                    and not reduce_motion_enabled())
        if not eligible:
            if motion is not None:
                motion.stop()
                self._approval_motion.pop(photo_id).deleteLater()
            return
        if previous["status"] == status:
            return
        if motion is None:
            motion = ApprovalMotion(self)
            motion.change(previous["status"] == "Reviewed", animate=False)
            motion.valueChanged.connect(lambda: self.viewport().update(self.visualItemRect(item)))
            motion.finished.connect(lambda: self._approval_motion.pop(photo_id).deleteLater())
            self._approval_motion[photo_id] = motion
        if not motion.change(status == "Reviewed", animate=True):
            self._approval_motion.pop(photo_id).deleteLater()

    def update_card_progress(self, item, revision, render, *, queued, complete=False, failed=False):
        photo_id = item.data(PHOTO_ID)
        previous = self._card_progress.get(photo_id)
        if previous and previous[2] == 1.0:
            if previous[0] == revision and render is None and not queued and not failed:
                return  # Keep painting the completed bar while the result replaces the old image.
            self._release_card_progress(photo_id, previous[1])
            previous = None
        complete = complete and self.isVisible() and not item.isHidden()
        visible = render is not None or queued or complete
        if previous and (not visible or revision != previous[0]):
            self._release_card_progress(photo_id, previous[1])
            previous = None
        if not visible or (render is None and previous is None and not complete):
            return
        # Finish can reach the window just before the rendered row is published.
        fraction = 1.0 if complete else render.fraction if render is not None else previous[2]
        if previous:
            motion = previous[1]
        else:
            motion = ProgressMotion(self)
            motion.changed.connect(lambda: self.viewport().update(self.visualItemRect(item)))
        running = render is not None or complete
        self._card_progress[photo_id] = revision, motion, fraction, running
        motion.update_target(fraction, animate=running and self.isVisible()
                             and not reduce_motion_enabled(),
                             reset=previous is None)
        if complete:
            QTimer.singleShot(COMPLETION_DISPLAY_MS, self, lambda: self._release_card_progress(photo_id, motion))

    def _release_card_progress(self, photo_id, motion):
        current = self._card_progress.get(photo_id)
        if current is not None and current[1] is motion:
            del self._card_progress[photo_id]
            motion.stop()
            motion.deleteLater()
            self.viewport().update()

    def showEvent(self, event):
        super().showEvent(event)
        window = self.window().windowHandle()
        if window is not None and window is not self._display_window:
            if self._display_window is not None:
                self._display_window.screenChanged.disconnect(self._sync_display_profile)
                self._display_window.removeEventFilter(self)
            self._display_window = window
            window.screenChanged.connect(self._sync_display_profile)
            window.installEventFilter(self)
        self._sync_display_profile()
        animate = not reduce_motion_enabled()
        for _, motion, fraction, running in self._card_progress.values():
            motion.update_target(fraction, animate=running and animate)

    def hideEvent(self, event):
        for _, motion, fraction, _ in self._card_progress.values():
            motion.update_target(fraction, animate=False)
        super().hideEvent(event)

    def _sync_display_profile(self, *_):
        if self._display_window is None:
            return
        profile = DisplayTarget.for_window(self._display_window).profile or srgb_profile()
        if profile != self.display_profile:
            self.display_profile = profile
            self.viewport().update()

    def eventFilter(self, watched, event):
        if watched is self._display_window and event.type() in (
            QEvent.Type.DevicePixelRatioChange, QEvent.Type.WindowActivate,
        ):
            QTimer.singleShot(0, self._sync_display_profile)
        return super().eventFilter(watched, event)

    def event(self, event):
        # The frame inset is outside the viewport that normally handles
        # empty-space selection gestures.
        kind = event.type()
        if kind in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseMove, QEvent.Type.MouseButtonRelease):
            pos = self.viewport().mapFrom(self, event.position().toPoint())
            if not self.viewport().rect().contains(pos):
                if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                    self._empty_press = pos if event.modifiers() == Qt.KeyboardModifier.NoModifier else None
                elif kind == QEvent.Type.MouseMove:
                    self._check_empty_press_drag(pos)
                elif kind == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                    if self._empty_press is not None:
                        self.deselect_photos()
                    self._empty_press = None
                event.accept()
                return True
        return super().event(event)

    def draw_card_progress(self, photo_id, painter, row):
        progress = self._card_progress.get(photo_id)
        extent = progress[1].extent if progress else (0.0, 0.0)
        bar = QRectF(row.left() + 2, row.center().y() - 2, row.width() - 4, 4)
        paint_progress(painter, bar, extent, theme_for(self))

    def approval_rect(self, cell, button):
        size = button.sizeHint()
        row = _status_row(cell)
        left = row.left()
        width = size.width()
        if row.width() < width:
            width = min(32, row.width())
            left += (row.width() - width) // 2
        return QRect(left, cell.bottom() + 1 - _CARD_GAP - size.height(), width, size.height())

    def _badge_at(self, pos):
        item = self.itemAt(pos)
        if item is None:
            return None
        photo_id = item.data(PHOTO_ID)
        if photo_id in self._card_progress:
            return None
        card = item.data(CARD)
        if card and card["toggleable"]:
            button = self.approval_button(card)
            if button is not None:
                cell = self.visualItemRect(item)
                badge = self.approval_rect(cell, button)
                target = badge.united(_status_rect(cell, card, self.font()))
                target.setTop(badge.top())
                target.setBottom(badge.bottom())
                if target.contains(pos):
                    return photo_id, card["revision"], card["status"]
        return None

    def deselect_photos(self):
        self.selectionModel().clear()

    def mousePressEvent(self, event):
        # Intercept before QListWidget collapses a multi-selection on press.
        self._pressed_badge = None
        self._empty_press = None
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            self._pressed_badge = self._badge_at(pos)
            if self._pressed_badge:
                self.viewport().update()
                event.accept()
                return
            if self.itemAt(pos) is None and event.modifiers() == Qt.KeyboardModifier.NoModifier:
                self._empty_press = pos
        super().mousePressEvent(event)

    def _check_empty_press_drag(self, pos):
        if (self._empty_press is not None
                and (pos - self._empty_press).manhattanLength() >= QApplication.startDragDistance()):
            self._empty_press = None

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        self._check_empty_press_drag(pos)
        hovered = self._badge_at(pos)
        if hovered != self._hovered_badge:
            self._hovered_badge = hovered
            self.viewport().update()
        if hovered:
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().unsetCursor()
        if not self._pressed_badge:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        empty_press, self._empty_press = self._empty_press, None
        pos = event.position().toPoint()
        if self._pressed_badge and event.button() == Qt.MouseButton.LeftButton:
            pressed, self._pressed_badge = self._pressed_badge, None
            if self._badge_at(pos) == pressed:
                self.approval_clicked.emit(pressed[0])
            self.viewport().update()
            event.accept()
            return
        super().mouseReleaseEvent(event)
        if (empty_press is not None and event.button() == Qt.MouseButton.LeftButton
                and self.itemAt(pos) is None):
            self.deselect_photos()

    def leaveEvent(self, event):
        self._hovered_badge = None
        self.viewport().unsetCursor()
        self.viewport().update()
        super().leaveEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._badge_at(event.position().toPoint()):
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class CardDelegate(QStyledItemDelegate):
    def __init__(self, cache, parent):
        super().__init__(parent)
        self.cache = cache

    def sizeHint(self, option, index):
        return self.parent().gridSize()

    def _thumbnail(self, path, size):
        return self.cache.get(path, grid_size=size, large_thumbnail=max(size) > THUMBNAIL_PREVIEW_EDGES[0],
                              display_profile=self.parent().display_profile)

    def _selection_image(self, image):
        if image is None or self.cache is None:
            return image
        return self.cache.display_image(image, self.parent().display_profile)

    def paint(self, painter, option, index):
        card = index.data(CARD)
        if not card:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = _card_bounds(option.rect)
        bounds = QRectF(rect).adjusted(.5, .5, -.5, -.5)
        radius = 7
        silhouette = QPainterPath()
        silhouette.addRoundedRect(bounds, radius, radius)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus)
        theme = theme_for(self.parent())
        painter.save()
        painter.setClipPath(silhouette, Qt.ClipOperation.IntersectClip)
        painter.fillPath(silhouette, QColor(theme.card))
        status = _status_rect(option.rect, card, self.parent().font())
        frame = QRect(rect.left(), rect.top(), rect.width(), status.top() - _NAME_HEIGHT - rect.top())
        painter.fillRect(frame, QColor(theme.inset))
        interim = card.get("selection_preview")
        loading_path = card.get("loading_path")
        ratio = painter.device().devicePixelRatioF()
        size = max(1, round(frame.width() * ratio)), max(1, round(frame.height() * ratio))
        outline = card.get("selection_outline")
        image = None
        overlay = None
        if loading_path or interim is None:
            image = self._thumbnail(card["path"], size)
        if image is None or image.isNull():
            if outline is not None:
                image = self._thumbnail(loading_path or card["path"], size)
                if image and not image.isNull():
                    overlay = self._selection_image(outline)
            if (image is None or image.isNull()) and interim is not None:
                image = self._selection_image(interim)
            if (image is None or image.isNull()) and loading_path:
                image = self._thumbnail(loading_path, size)
            if (image is None or image.isNull()) and card.get("thumbnail"):
                image = self.cache.get(card["thumbnail"], display_profile=self.parent().display_profile)
        if image and not image.isNull():
            _photo(painter, frame, image, overlay)
        else:
            painter.save()
            painter.setClipRect(frame, Qt.ClipOperation.IntersectClip)
            painter.setPen(QColor(theme.text_muted))
            if image is not None:
                placeholder = "Preview unavailable"
            else:
                placeholder = "Loading preview" if card["path"] else card["status"]
            label = painter.fontMetrics().elidedText(placeholder, Qt.TextElideMode.ElideRight, frame.width() - 6)
            painter.drawText(frame, Qt.AlignmentFlag.AlignCenter, label)
            painter.restore()

        grid = self.parent()
        processing = card["active"] or index.data(PHOTO_ID) in grid._card_progress
        button = None if processing else grid.approval_button(card)
        name_row = QRect(rect.left() + 8, frame.bottom() + 1, rect.width() - 16, _NAME_HEIGHT)
        if button:
            badge = grid.approval_rect(option.rect, button)
            name_row.setBottom(min(name_row.bottom(), badge.top() - 1))
        painter.setFont(_status_font(self.parent().font(), True))
        ordinal_text = str(card["position"])
        ordinal_width = painter.fontMetrics().horizontalAdvance(ordinal_text)
        name_area = name_row.adjusted(0, 0, -(10 + ordinal_width), 0)
        show_name = name_area.width() >= 34
        if show_name:
            painter.setPen(QColor(theme.text))
            self._text(painter, name_area, card["name"])
        painter.setPen(QColor(theme.text_muted))
        alignment = Qt.AlignmentFlag.AlignRight if show_name else Qt.AlignmentFlag.AlignHCenter
        painter.drawText(name_row, alignment | Qt.AlignmentFlag.AlignVCenter, ordinal_text)
        if processing:
            grid.draw_card_progress(index.data(PHOTO_ID), painter, _status_row(option.rect))
        elif button:
            key = index.data(PHOTO_ID), card["revision"], card["status"]
            hovered = grid._hovered_badge == key
            motion = grid._approval_motion.get(key[0])
            compact = badge.width() < button.sizeHint().width()
            button.paint_badge(painter, badge, enabled=card["toggleable"], hovered=hovered,
                               pressed=hovered and grid._pressed_badge == key,
                               fraction=motion.currentValue() if motion else None,
                               compact=compact)
            # Match the filter names at thumbnail widths. The full handoff
            # message and any recovery instructions remain in the tooltip.
            detail = card.get("delivery") or card["message"].partition(" · ")[2]
            if detail and not compact:
                painter.setFont(grid.font())
                painter.setPen(QColor(theme.text_muted))
                detail_rect = QRect(badge.right() + 7, badge.top(),
                                    rect.right() - badge.right() - 14, badge.height())
                self._text(painter, detail_rect, detail)
        else:
            self._paint_status(painter, status, card, theme)
        painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        focus = QColor(theme.focus)
        delivery = {
            "Exported": "#53996f",
            "Exporting": "#ca9c48",
            "Failed Delivery": "#c97170",
        }.get(card.get("delivery"))
        if delivery:
            rim = QColor(delivery)
            if selected:
                layers = ((6, 36), (4, 65))
            elif focused:
                layers = ((6, 18), (4, 40), (2, 75))
            else:
                layers = ((6, 10), (4, 24), (2, 50))
            width = 3.2 if selected else 1
        else:
            rim = focus if selected or focused else QColor(theme.border)
            layers = ((4, 55),) if selected else ()
            width = 1.6 if selected else 1

        glow = QColor(rim)
        for stroke, alpha in layers:
            glow.setAlpha(alpha)
            painter.setPen(QPen(glow, stroke))
            painter.drawPath(silhouette)
        painter.setPen(QPen(rim, width))
        painter.drawPath(silhouette)
        painter.restore()

    def _paint_status(self, painter, status, card, theme):
        icon = QRectF(status.left() + 4, status.center().y() - 9, 18, 18)
        painter.setFont(self.parent().font())
        painter.setPen(_badge(painter, icon, card["status"], theme))
        self._text(painter, status.adjusted(_STATUS_TEXT_OFFSET, 0, -7, 0), card["message"])

    @staticmethod
    def _text(painter, rect, text):
        if rect.width() > 0:
            text = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, rect.width())
            painter.drawText(rect, Qt.AlignmentFlag.AlignVCenter, text)



def review_points(metrics):
    """Read source-coordinate issue centers from the renderer's review boxes."""
    boxes = metrics.get("review_boxes", [])
    if not isinstance(boxes, list):
        boxes = []
    analysis = metrics.get("analysis")
    issues = analysis.get("issues") if isinstance(analysis, dict) else None
    if isinstance(issues, list):
        boxes = [*boxes, *(issue.get("box") for issue in issues if isinstance(issue, dict))]
    return tuple(
        QPointF((x0 + x1) / 2, (y0 + y1) / 2)
        for x0, y0, x1, y1 in dict.fromkeys(
            tuple(box) for box in boxes
            if isinstance(box, list) and len(box) == 4 and all(type(v) is int for v in box)
            and 0 <= box[0] < box[2] and 0 <= box[1] < box[3]
        )
    )


@dataclass(frozen=True)
class RefinementTicket:
    job: dict
    alpha: str
    geometry: dict
    mode: str


class RefinementPreview:
    """Keep asynchronous proposals separate from the committed review revision."""

    def __init__(self):
        self.reject()

    def request(self, job, alpha, geometry, mode):
        self.candidate = None
        self.ticket = RefinementTicket(job, alpha, geometry, mode)
        return self.ticket

    def publish(self, ticket, candidate):
        if ticket is not self.ticket:
            return False
        self.candidate = candidate
        return True

    def reject(self):
        self.ticket = self.candidate = None

    def accept(self):
        candidate = self.candidate
        self.reject()
        if candidate is not None:
            return {"action": "add", "edit": candidate["edit"]}
        return None


class SamplePicker(QLabel):
    """Pick a full-source coordinate from the color-managed rendition thumbnail."""

    def __init__(self, source, cache, selected, parent):
        super().__init__(parent)
        self.setText("Loading source preview…")
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setAccessibleName("Click the source backdrop to sample its color")
        self.source, self.cache, self.selected = source, cache, selected
        cache.updated.connect(self.refresh)
        self.refresh((source, 384, False))

    def refresh(self, key):
        if key == (self.source, 384, False):
            image = self.cache.get(self.source)
            if image is not None and not image.isNull():
                self.setPixmap(QPixmap.fromImage(image))

    def mousePressEvent(self, event):
        image = self.pixmap()
        x, y = event.position().x(), event.position().y()
        if not image.isNull() and 0 <= x < image.width() and 0 <= y < image.height():
            self.selected(normalized_point(x, y, image.width(), image.height()))


class BackgroundDialog(QDialog):
    """Choose a background look for the selected photo."""

    def __init__(self, job, finished, cache, parent):
        super().__init__(parent)
        self.setWindowTitle("Background")
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.job, self.values = job, None
        initial = job.get("background_settings", {})
        self.sample = initial.get("sample")
        self.image = initial.get("image")
        self.solid = initial.get("color", "#d6d6d6")
        self.form = QFormLayout(self)
        self.mode = AnchoredComboBox()
        for key, name in MODES.items():
            self.mode.addItem(name, key)
        self.form.addRow("Mode", self.mode)
        self.kind = AnchoredComboBox()
        for key, name in REPLACEMENTS.items():
            self.kind.addItem(name, key)
        self.form.addRow("Replacement", self.kind)
        self.reference = AnchoredComboBox()
        if initial.get("reference"):
            self.reference.addItem("Current frozen reference", initial["reference"])
        for name, snapshot in finished:
            self.reference.addItem(name, snapshot)
        self.form.addRow("Finished reference", self.reference)
        self.color_button = QPushButton(self.solid)
        self.color_button.clicked.connect(self._choose_color)
        self.form.addRow("Color", self.color_button)
        self.sample_label = QLabel("Click the backdrop to sample.")
        if self.sample:
            self._select_sample(self.sample)
        self.form.addRow(self.sample_label)
        self.picker = SamplePicker(job["input"], cache, self._select_sample, self)
        self.form.addRow(self.picker)
        self.image_button = QPushButton("Choose Image…")
        self.image_button.clicked.connect(self._choose_image)
        self.form.addRow(self.image_button)
        self.image_label = QLabel("No image selected")
        self.image_label.setTextFormat(Qt.TextFormat.PlainText)
        if self.image:
            self.image_label.setText(self.image.split("/")[-1])
        self.form.addRow(self.image_label)

        self.points = QTableWidget(0, 3)
        enable_wheel_scrolling(self.points)
        self.points.setHorizontalHeaderLabels(("X %", "Y %", "Color"))
        self.points.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.points.setMinimumHeight(160)
        self.form.addRow("Gradient points", self.points)
        self.add_point = QPushButton("Add Point")
        self.add_point.clicked.connect(lambda: self._append_point(.5, .5, "#999999"))
        self.form.addRow(self.add_point)
        self.remove_point = QPushButton("Remove Selected Point")
        self.remove_point.clicked.connect(self._remove_point)
        self.form.addRow(self.remove_point)
        for point in initial.get("stops", [[0, .5, "#4d4d4d"], [1, .5, "#dddddd"], [.5, 1, "#888888"]]):
            self._append_point(*point)
        self.error = QLabel()
        self.error.setTextFormat(Qt.TextFormat.PlainText)
        self.error.setWordWrap(True)
        self.form.addRow(self.error)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
        )
        self.buttons.accepted.connect(self._apply)
        self.buttons.rejected.connect(self.reject)
        self.form.addRow(self.buttons)
        self.mode.setCurrentIndex(self.mode.findData(initial.get("mode", "seamless")))
        self.kind.setCurrentIndex(self.kind.findData(initial.get("kind", "solid")))
        self.mode.currentIndexChanged.connect(self._update_rows)
        self.kind.currentIndexChanged.connect(self._update_rows)
        self._update_rows()

    def _select_sample(self, point):
        self.sample = point
        self.sample_label.setText(f"Sample at {point[0]:.0%} across, {point[1]:.0%} down")

    def _choose_color(self):
        selected = QColorDialog.getColor(QColor(self.solid), self, "Replacement Color")
        if selected.isValid():
            self.solid = selected.name()
            self.color_button.setText(self.solid)

    def _choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Import Background", "", "Images (*.tif *.tiff *.png *.jpg *.jpeg)")
        if path:
            self.image = path
            self.image_label.setText(path.split("/")[-1])

    def _append_point(self, x, y, rgb):
        row = self.points.rowCount()
        if row < 12:
            self.points.insertRow(row)
            for column, text in enumerate((f"{x * 100:g}", f"{y * 100:g}", rgb)):
                self.points.setItem(row, column, QTableWidgetItem(text))

    def _remove_point(self):
        row = self.points.currentRow()
        if self.points.rowCount() > 3 and row >= 0:
            self.points.removeRow(row)

    def _update_rows(self):
        mode, kind = self.mode.currentData(), self.kind.currentData()
        replacement = mode == "replacement"
        for widget, shown in (
            (self.reference, mode == "reference"), (self.kind, replacement),
            (self.color_button, replacement and kind == "solid"),
            (self.picker, replacement and kind == "sampled"),
            (self.sample_label, replacement and kind == "sampled"),
            (self.image_button, replacement and kind == "image"),
            (self.image_label, replacement and kind == "image"),
            (self.points, replacement and kind in {"linear", "radial", "multipoint"}),
            (self.add_point, replacement and kind == "multipoint"),
            (self.remove_point, replacement and kind == "multipoint"),
        ):
            self.form.setRowVisible(widget, shown)
        for row in range(2, self.points.rowCount()):
            self.points.setRowHidden(row, kind != "multipoint")
        self.error.clear()
        self.adjustSize()

    def _apply(self):
        mode, kind = self.mode.currentData(), self.kind.currentData()
        values = {} if mode == "seamless" else {"mode": mode}
        try:
            if mode == "reference":
                snapshot = self.reference.currentData()
                if not snapshot:
                    raise ValueError("Process another frame in this batch to use it as a reference.")
                values = match(snapshot, self.job)["background_settings"]
            elif mode == "replacement":
                values["kind"] = kind
                if kind == "solid":
                    values["color"] = self.solid
                elif kind == "sampled":
                    if self.sample is None:
                        raise ValueError("Click the source backdrop to choose a sample.")
                    values["sample"] = list(self.sample)
                elif kind == "image":
                    if not self.image:
                        raise ValueError("Choose an image for the replacement.")
                    values["image"] = self.image
                else:
                    rows = self.points.rowCount() if kind == "multipoint" else 2
                    values["stops"] = [
                        [float(self.points.item(i, 0).text()) / 100,
                         float(self.points.item(i, 1).text()) / 100, self.points.item(i, 2).text()]
                        for i in range(rows)
                    ]
                Replacement(values)
        except ValueError as exc:
            self.error.setText(str(exc))
            return
        self.values = values
        self.accept()


class SurfaceDialog(QDialog):
    """Edit a photo's sweep, cleanup and shadow parameters in one revision."""

    def __init__(self, settings, parent, *, title="Backdrop and Floor", photo_name=""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        style_dialog(self, "workspace")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.setMinimumWidth(420)

        header = QWidget(objectName="dialogHeader")
        heading = QVBoxLayout(header)
        heading.setContentsMargins(16, 14, 16, 12)
        heading.setSpacing(4)
        heading.addWidget(QLabel(title, objectName="dialogTitle"))
        if photo_name:
            name = ElidedLabel()
            name.setObjectName("muted")
            name.setText(photo_name)
            heading.addWidget(name)
        layout.addWidget(header)

        tabs = QTabWidget(objectName="surfaceTabs")
        layout.addWidget(tabs)
        forms = {label: QGridLayout() for label in ("Sweep and Wall", "Floor", "Shadows")}
        for label, form in forms.items():
            page = QWidget()
            page.setLayout(form)
            form.setContentsMargins(16, 10, 16, 16)
            form.setVerticalSpacing(7)
            form.setColumnStretch(0, 1)
            tabs.addTab(page, label)

        self.controls = {}
        sections = {"sweep_position": "Sweep", "wall_smoothing": "Wall", "floor_scuffs": "Surface marks",
                    "floor_lighting": "Lighting", "shadow_density": "Cast shadows", "wall_shadow_removal": "Wall"}
        digits = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        digits.setPointSize(self.font().pointSize())
        for key, (label, default) in CONTROLS.items():
            control = QDoubleSpinBox()
            control.setObjectName(key)
            control.setAccessibleName(label)
            control.setFont(digits)
            control.setAlignment(Qt.AlignmentFlag.AlignRight)
            control.setFixedWidth(100)
            control.setDecimals(1)
            control.setRange(-1 if default is None else 0, 100)
            if default is None:
                control.setSpecialValueText("Auto")
            control.setSuffix("%")
            control.setSingleStep(1)
            control.setKeyboardTracking(False)
            form = forms["Floor" if key.startswith("floor_") else
                         "Shadows" if "shadow" in key else "Sweep and Wall"]
            if key in sections:
                section = QLabel(sections[key])
                section.setProperty("heading", True)
                section.setContentsMargins(0, 8 if form.count() else 0, 0, 1)
                form.addWidget(section, form.rowCount() if form.count() else 0, 0, 1, 2)
            row = form.rowCount()
            reset_value = control.minimum() if default is None else default * 100
            caption = NumericLabel(label, control, reset=lambda box=control, value=reset_value: box.setValue(value))
            form.addWidget(caption, row, 0)
            form.addWidget(control, row, 1)
            self.controls[key] = control
        for form in forms.values():
            form.setRowStretch(form.rowCount(), 1)
        self.set_settings(settings)

        footer = QWidget(objectName="dialogFooter")
        actions = QHBoxLayout(footer)
        actions.setContentsMargins(16, 12, 16, 12)
        reset = QPushButton("Reset All Tabs")
        reset.setAutoDefault(False)
        reset.setToolTip("Restore defaults across all three tabs")
        set_tool_icon(self, reset, "reset_crop")
        reset.clicked.connect(lambda: self.set_settings({}))
        actions.addWidget(reset)
        actions.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        apply = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply.setText("Apply Cleanup" if title == "Background Cleanup" else "Apply Surfaces")
        apply.setProperty("primary", True)
        apply.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        actions.addWidget(buttons)
        layout.addWidget(footer)

    def set_settings(self, values):
        for key, value in settings_for(values).items():
            control = self.controls[key]
            control.setValue(control.minimum() if value is None else value * 100)

    def settings(self):
        values = {}
        for key, control in self.controls.items():
            value = None if control.value() < 0 else round(control.value() / 100, 3)
            if value != CONTROLS[key][1]:
                values[key] = value
        return values


class RepairDialog(QDialog):
    """Controls for a new repair or an existing stack entry."""

    def __init__(self, kind, settings, parent):
        super().__init__(parent)
        self.setWindowTitle(REPAIR_LABELS[kind])
        self.controls = {}
        layout = QFormLayout(self)
        self.protect = ThemeSwitch("Protect Subject")
        self.protect.setChecked(kind in SELECTION_TOOLS or settings.get("protect_subject", True))
        self.protect.setEnabled(kind not in SELECTION_TOOLS)
        layout.addRow(self.protect)
        fields = [("opacity", "Opacity", 0, 100, 100, 100, "%")]
        if kind == "adaptive":
            fields.extend(
                (key, key.title(), 0, 100, 100, 100, "%")
                for key in ("influence", "color", "luminance", "texture")
            )
        self.aligned = None
        if kind == "clone":
            self.aligned = ThemeSwitch("Aligned")
            self.aligned.setChecked(settings.get("aligned", False))
            layout.addRow(self.aligned)
            fields += [
                ("scale", "Scale", 10, 400, 100, 100, "%"),
                ("rotation", "Rotation", -180, 180, 0, 1, "°"),
            ]
        for key, label, minimum, maximum, default, multiplier, suffix in fields:
            control = QDoubleSpinBox()
            control.setDecimals(0)
            control.setRange(minimum, maximum)
            control.setSuffix(suffix)
            control.setValue(settings.get(key, default / multiplier) * multiplier)
            self.controls[key] = control, multiplier
            layout.addRow(NumericLabel(label, control,
                                       reset=lambda box=control, value=default: box.setValue(value)), control)
        self.feather = QDoubleSpinBox()
        self.feather.setDecimals(2)
        self.feather.setSingleStep(0.5)
        self.feather.setRange(0, 2000)
        self.feather.setSuffix(" px")
        self.feather.setValue(settings.get("target", {}).get("feather", 0))
        self.feather.setEnabled(settings.get("target", {}).get("kind") != "brush_selection")
        layout.addRow(NumericLabel("Feather", self.feather,
                                   reset=lambda: self.feather.setValue(0)), self.feather)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def settings(self):
        values = {key: control.value() / multiplier
                  for key, (control, multiplier) in self.controls.items()}
        values["protect_subject"] = self.protect.isChecked()
        if self.aligned is not None:
            values["aligned"] = self.aligned.isChecked()
        return values


@dataclass
class LassoFeedback:
    photo: tuple
    revision: int
    master: str
    target: object
    outline_key: tuple | None
    patch: tuple
    final_master: str | None = None


_SURROUND_TITLE = "Viewing Background"
_SURROUND_TOOLTIP = "Change the neutral area around the photo"


class _SurroundMenu(QMenu):
    """Paint the canvas popup while Qt handles the shared actions and input."""

    def __init__(self, parent):
        super().__init__(_SURROUND_TITLE, parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setMinimumWidth(174)
        # Reserve space for the title without putting a disabled item in the menu.
        # Qt still owns the item rectangles used for painting and hit testing.
        self.setContentsMargins(0, 30, 0, 0)
        self.setStyleSheet("""
            QMenu { background: transparent; border: 0; padding: 6px; }
            QMenu::item { min-height: 28px; padding: 0; border: 0; }
        """)

    def paintEvent(self, event):
        theme = theme_for(self)
        item_font = self.font()
        item_font.setPixelSize(13)
        header_font = QFont(item_font)
        header_font.setPixelSize(12)
        header_font.setWeight(QFont.Weight.DemiBold)
        align = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QColor(theme.panel))
            painter.setPen(QColor(theme.border))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 8, 8)

            painter.setFont(header_font)
            painter.setPen(QColor(theme.text_muted))
            painter.drawText(QRectF(15, 5, self.width() - 30, 25), align, self.title())
            painter.fillRect(10, 31, self.width() - 20, 1, QColor(theme.separator))

            painter.setFont(item_font)
            active = self.activeAction()
            for action in self.actions():
                row = QRectF(self.actionGeometry(action))
                hover = action is active
                if hover:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(theme.primary))
                    painter.drawRoundedRect(row, 5, 5)

                level = action.data()
                center_y = row.center().y()
                bounds = QRectF(row.left() + 7, center_y - 10, 20, 20)
                ink = theme.on_primary if hover else theme.text
                paint_tool_symbol(painter, f"surround_{level}", bounds, ink)
                painter.setPen(QColor(ink))
                painter.drawText(row.adjusted(34, 0, -24, 0), align, action.text())
                if action.isChecked():
                    paint_tool_symbol(painter, "surround_check", QRectF(row.right() - 23, center_y - 8, 16, 16), ink)


class RetouchCanvas(PhotoCanvas):
    """Review canvas with source-coordinate polygon selection."""

    selection_ready = Signal(bool)
    selection_finished = Signal(tuple)
    brush_finished = Signal(object)
    brush_adjusted = Signal(int, int)
    brush_preview_changed = Signal()
    surround_color_changed = Signal(int)
    _outline_ready = Signal(tuple, tuple)
    outline_prepared = Signal()
    CLOSE_RADIUS = 9

    def __init__(self):
        super().__init__(space_zoom=True)
        self.crop_preview = None
        colors = QActionGroup(self)
        self._surround_actions = {}
        for level, label in RETOUCH_SURROUND_COLORS.items():
            action = colors.addAction(label)
            action.setToolTip(f"Set the viewing background to {label.lower()}")
            action.setData(level)
            action.setCheckable(True)
            action.setIcon(self._surround_swatch(level))
            action.setIconVisibleInMenu(True)
            self._surround_actions[level] = action
        colors.triggered.connect(lambda action: self.set_surround_color(action.data()))
        self.set_surround_color(DEFAULT_RETOUCH_SURROUND)
        self.lasso_enabled = False
        self.freehand = False
        self.brush_enabled = False
        self.input_enabled = True
        self.holding_navigation = False
        self.brush_options = {}
        self.pending_brush = ()
        self.show_eraser_draft = False
        self.paint_color = QColor("#ffe772")
        self.paint_opacity = .5
        self.show_center_mark = False
        self._brush_pointer = None
        self._brush_modifiers = Qt.KeyboardModifier.NoModifier
        self._adjustment = None
        self._right_press_adjusts_brush = False
        self._brush_tool = None
        self._brush_subject = None
        self._protect_brush_subject = False
        self._resize_preview = None
        self._resize_timer = QTimer(self, interval=650, singleShot=True)
        self._resize_timer.timeout.connect(self._clear_resize_preview)
        self._brush_preview_timer = QTimer(self, interval=75, singleShot=True)
        self._brush_preview_timer.timeout.connect(self.brush_preview_changed)
        self._brush_layer_key = None
        self._brush_layer = QImage()
        self._brush_layer_origin = None
        self.selection_operation = None
        self._stroke = []
        self._freehand_drag = False
        self._freehand_radius = 0.0
        self._freehand_pointer = None
        self._freehand_distance = 0.0
        self._freehand_catch = QVariantAnimation(self, startValue=0.0, endValue=1.0)
        self._freehand_catch.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._freehand_catch.valueChanged.connect(self._catch_up_freehand)
        self._freehand_catch_origin = QPointF()
        self._freehand_catch_tail = False
        self._gesture = self._gesture_identity()
        self._drag_transform = None
        self._stroke_options = {}
        self.change_overlay = QImage()
        self.smooth_patches = None
        self.refine_patches = None
        self.lasso_preview = None
        self.selection_points = []
        self.selection_highlight = True
        self.selection_closed = False
        self.frame = None
        self._selection_pointer = None
        self.lasso_operation = "subtract"
        self.lasso_smoothing = 0
        self._lasso_cursors = {}
        self._lasso_modifiers = Qt.KeyboardModifier.NoModifier
        self._subject_outlines = (QPainterPath(), QPainterPath())
        self._outline_key = None
        self._requested_outline = None
        self._outline_flight = None
        self._prepared_outline = None
        self._pending_outline = None
        self._outline_pool = QThreadPool(self)
        self._outline_pool.setMaxThreadCount(1)
        self._outline_ready.connect(self._store_subject_outline, Qt.ConnectionType.QueuedConnection)
        self._ants_phase = 0
        self._ants_timer = QTimer(self, interval=90)
        self._ants_timer.timeout.connect(self._advance_ants)
        self.setMouseTracking(True)

    @staticmethod
    def _surround_swatch(level):
        swatch = QPixmap(28, 28)
        swatch.setDevicePixelRatio(2)
        swatch.fill(Qt.GlobalColor.transparent)
        bounds = QRectF(0, 0, 14, 14)
        with QPainter(swatch) as painter:
            paint_tool_symbol(painter, f"surround_{level}", bounds, "#848484")
        # Qt can use the icon in place of the menu's standard checkmark.
        checked = swatch.copy()
        with QPainter(checked) as painter:
            mark = "#181818" if level >= 130 else "#f5f5f5"
            paint_tool_symbol(painter, "surround_native_check", bounds, mark)
        icon = QIcon(swatch)
        icon.addPixmap(checked, QIcon.Mode.Normal, QIcon.State.On)
        return icon

    def populate_surround_menu(self, menu):
        menu.setTitle(_SURROUND_TITLE)
        menu.setAccessibleName(_SURROUND_TITLE)
        menu.setToolTip(_SURROUND_TOOLTIP)
        menu.menuAction().setToolTip(_SURROUND_TOOLTIP)
        menu.setToolTipsVisible(True)
        menu.addActions(list(self._surround_actions.values()))

    def set_surround_color(self, level):
        self._surround_actions[level].setChecked(True)
        color = QColor(level, level, level)
        if self.surround != color:
            self.surround = color
            super()._redraw()
            self.surround_color_changed.emit(level)

    def _crop_preview_bounds(self, frame):
        scale = min(max(1, self.width() - 36) / frame.width,
                    max(1, self.height() - 36) / frame.height)
        width, height = frame.width * scale, frame.height * scale
        return QRectF((self.width() - width) / 2, (self.height() - height) / 2, width, height)

    def hold_for_navigation(self):
        if not self.holding_navigation:
            self.holding_navigation = True
            self._end_pan()
            self._interrupt_zoom_motion()
            self._redraw()

    def zoom_at(self, point, scale, *, animate=False):
        if not self.holding_navigation:
            super().zoom_at(point, scale, animate=animate)

    def _toggle_recent_zoom(self):
        if not self.holding_navigation:
            super()._toggle_recent_zoom()

    def _pan_by(self, delta):
        if not self.holding_navigation:
            super()._pan_by(delta)

    def contextMenuEvent(self, event):
        if (event.reason() != QContextMenuEvent.Reason.Mouse or self._space
                or self._right_press_adjusts_brush or self._adjustment is not None
                or self._stroke or self._freehand_drag):
            event.ignore()
            return
        if self.crop_preview is not None and not self._comparison:
            bounds = self._crop_preview_bounds(self.crop_preview[2])
        else:
            size = self.working_size
            bounds = self.source_transform.mapRect(QRectF(QPointF(), QSizeF(size)))
        if bounds.contains(QPointF(event.pos())):
            event.ignore()
            return

        menu = _SurroundMenu(self)
        self.populate_surround_menu(menu)
        menu.aboutToHide.connect(menu.deleteLater)
        event.accept()
        menu.popup(event.globalPos())

    def set_source(self, photo_key, revision, path, proxy, mask, *, frame=None,
                   use_tiles=True, native_mask=None, local_proxy=None, comparison=False,
                   source_revision=None, comparison_transform=None, working_size=None,
                   brush_subject=None):
        if photo_key != self._photo_key or comparison != self._comparison or frame != self.frame:
            self.lasso_preview = None
            self.hide_subject_outline()
            self.abort_brush(keep_pointer=True)
        if (photo_key, revision) != self._gesture_identity():
            if self.selection_points:
                self.clear_selection()
            elif ((self._stroke and self._gesture != (photo_key, revision))
                  or self._adjustment is not None):
                self.abort_brush(keep_pointer=True)
        self.frame = frame
        self._brush_subject = brush_subject
        super().set_source(photo_key, revision, path, proxy, mask,
                           use_tiles=use_tiles, native_mask=native_mask,
                           origin=QPointF(frame.x, frame.y) if frame else None,
                           local_proxy=local_proxy, comparison=comparison,
                           source_revision=source_revision, comparison_transform=comparison_transform,
                           working_size=working_size)
        self.holding_navigation = False

    def set_subject_outline(self, *paths):
        size = self.oriented_size
        paths = tuple(dict.fromkeys(path for path in paths if path))
        if not paths or size.isEmpty():
            self.hide_subject_outline()
            return
        key = self._photo_key, paths, size.width(), size.height()
        if key != self._requested_outline:
            self.hide_subject_outline()
            self._requested_outline = key
        self._show_subject_outline()

    def prepare_subject_outline(self, photo_key, size, *paths):
        paths = tuple(dict.fromkeys(path for path in paths if path))
        key = photo_key, paths, size.width(), size.height()
        if not paths or size.isEmpty() or self._outline_key == key:
            return True
        if self._prepared_outline is not None and self._prepared_outline[0] == key:
            return True
        self._pending_outline = key
        if self._outline_flight is None:
            self._outline_flight = key
            self._outline_pool.start(_ReadOutline(key, self._outline_ready))
        return False

    def _show_subject_outline(self):
        key = self._requested_outline
        if key is None:
            return
        if self._prepared_outline is not None and self._prepared_outline[0] == key:
            self._outline_key, self._subject_outlines = self._prepared_outline
            self._prepared_outline = None
        if self.lasso_preview and not self._ants_timer.isActive():
            self._ants_timer.start()
        if key != self._outline_key:
            if self._outline_flight is None:
                self._outline_flight = key
                self._outline_pool.start(_ReadOutline(key, self._outline_ready))
        elif not self._subject_outlines[0].isEmpty() and not self._ants_timer.isActive():
            self._ants_timer.start()
            super()._redraw()

    @Slot(tuple, tuple)
    def _store_subject_outline(self, key, outlines):
        self._outline_flight = None
        if self._pending_outline == key:
            self._pending_outline = None
            self._prepared_outline = key, outlines
            self.outline_prepared.emit()
        elif self._requested_outline in (None, key):
            self._outline_key = key
            self._subject_outlines = outlines
        if self._pending_outline is not None and self._outline_flight is None:
            self._outline_flight = self._pending_outline
            self._outline_pool.start(_ReadOutline(self._pending_outline, self._outline_ready))
        self._show_subject_outline()
        if self.lasso_preview:
            self._redraw()

    def hide_subject_outline(self):
        self._requested_outline = None
        if self._ants_timer.isActive():
            self._ants_timer.stop()
            super()._redraw()

    def shutdown(self):
        self.hide_subject_outline()
        self._outline_pool.waitForDone()
        super().shutdown()

    def _advance_ants(self):
        self._ants_phase = (self._ants_phase + 1) % 8
        super()._redraw()

    def _draw_ants(self, painter, path, *, cosmetic=False, dashed=True):
        black = QPen(Qt.GlobalColor.black, 1 if dashed else 2)
        white = QPen(Qt.GlobalColor.white, 1)
        if cosmetic:
            width = painter.device().devicePixelRatioF()
            black.setWidthF(width)
            white.setWidthF(width)
        black.setCosmetic(cosmetic)
        white.setCosmetic(cosmetic)
        painter.setPen(black)
        painter.drawPath(path)
        if dashed:
            white.setDashPattern([4, 4])
            white.setDashOffset(self._ants_phase)
        painter.setPen(white)
        painter.drawPath(path)

    def lasso_combination(self, modifiers):
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        option = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        return {(True, True): "intersect", (True, False): "add",
                (False, True): "subtract"}.get((shift, option), self.lasso_operation)

    def _lasso_cursor(self):
        operation = (self.selection_operation if self.selection_active
                     else self.lasso_combination(self._lasso_modifiers))
        dpr = self._display.dpr
        key = self.freehand, operation, dpr
        if key not in self._lasso_cursors:
            self._lasso_cursors[key] = lasso_cursor(freehand=self.freehand, operation=operation, dpr=dpr)
        return self._lasso_cursors[key]

    def update_lasso_modifiers(self, event):
        if not self.lasso_enabled or event.type() == QEvent.Type.ShortcutOverride:
            return
        modifier = {Qt.Key.Key_Shift: Qt.KeyboardModifier.ShiftModifier,
                    Qt.Key.Key_Alt: Qt.KeyboardModifier.AltModifier}.get(event.key())
        if modifier is not None:
            pressed = event.type() == QEvent.Type.KeyPress
            self._lasso_modifiers = (event.modifiers() | modifier if pressed else event.modifiers() & ~modifier)
            if (pressed and modifier == Qt.KeyboardModifier.AltModifier and not event.isAutoRepeat()
                    and self.input_enabled and self.selection_active):
                self.selection_operation = "subtract"
            self._redraw()

    @property
    def oriented_size(self):
        if self.frame:
            return QSize(self.frame.source_width, self.frame.source_height)
        return self._source.size if self._source is not None else QSize()

    def frame_transform(self):
        if not self.frame:
            return QTransform()
        a, b = self.frame.matrix()
        return QTransform(a[0], b[0], a[1], b[1], a[2], b[2])

    def original_point(self, displayed):
        if self.frame and self.frame.angle:
            return self.frame_transform().inverted()[0].map(displayed)
        if self.frame:
            return displayed + QPointF(self.frame.x, self.frame.y)
        return displayed

    def framed_point(self, original):
        if self.frame and self.frame.angle:
            return self.frame_transform().map(original)
        if self.frame:
            return original - QPointF(self.frame.x, self.frame.y)
        return original

    @property
    def selection_active(self):
        return bool(self.selection_points) and not self.selection_closed

    @property
    def point_tool_active(self):
        return self.input_enabled and self.lasso_enabled and not self.freehand

    def _gesture_identity(self):
        return self._photo_key, self._revision

    def clear_selection(self):
        self._stroke.clear()
        self._adjustment = None
        self._clear_resize_preview()
        self._freehand_drag = False
        self._freehand_catch.stop()
        self._freehand_pointer = None
        self._selection_pointer = None
        self.selection_operation = None
        self.selection_points.clear()
        self.selection_closed = False
        self.selection_ready.emit(False)
        self._redraw()

    def abort_brush(self, *, keep_pointer=False):
        self._schedule_brush_preview()
        self._stroke.clear()
        self._adjustment = None
        if not keep_pointer:
            self._reset_brush_pointer()
        self._clear_resize_preview()
        self._redraw()

    def set_brush_options(self, values, *, tool, protect_subject=False):
        if tool in {"remove", "refine_mask"}:
            values = {"size": values["size"]}
        elif tool == "smooth_mask":
            values = {"size": values["size"], "strength": values.get("strength", 100)}
        elif tool == "soften_mask":
            values = {"size": values["size"], "shift_edge": values.get("shift_edge", -1.5),
                      "feather": values.get("feather", 0)}
        resized = (self._brush_tool == tool and self.brush_options
                   and any(values.get(key) != self.brush_options.get(key)
                           for key in ("size", "softness")))
        self.brush_options = values
        self._brush_tool = tool
        self._protect_brush_subject = protect_subject
        if (resized and self._shows_brush_cursor
                and not self._stroke and self._adjustment is None):
            self._resize_preview = self._cursor_point
            if self._resize_preview is None:
                photo = self._brush_photo_rect().intersected(QRectF(self.rect()))
                if photo.isEmpty():
                    return
                self._resize_preview = photo.center()
            self._resize_timer.start()
            self._redraw()

    def _clear_resize_preview(self):
        if self._resize_preview is not None:
            self._resize_preview = None
            self._resize_timer.stop()
            self._redraw()

    def set_pending_brush(self, strokes):
        self.pending_brush = strokes
        self._redraw()

    def active_eraser_stroke(self):
        if self._brush_tool == "eraser" and self._stroke and self._gesture == self._gesture_identity():
            return self._active_stroke()
        return None

    def _schedule_brush_preview(self):
        if self.active_eraser_stroke() and not self._brush_preview_timer.isActive():
            self._brush_preview_timer.start()

    def remove_last_vertex(self):
        if self.point_tool_active and self.selection_active:
            self.selection_points.pop()
            if not self.selection_points:
                self.clear_selection()
            else:
                self.selection_ready.emit(len(self.selection_points) >= 3)
                self._redraw()

    def finish_selection(self):
        if self.input_enabled and self.selection_active and len(self.selection_points) >= 3:
            self.selection_closed = True
            self._selection_pointer = None
            self.selection_ready.emit(False)
            self.selection_finished.emit(tuple(self.selection_points))
            self._redraw()

    def zoom_source(self, source):
        if self._source is None:
            return
        self.zoom_at(QPointF(self.rect().center()), 1)
        self._camera.source = source
        self._camera.anchor = QPointF(0.5, 0.5)
        self._redraw()

    def _input_point(self, position, *, clip=False, pixel_edges=False):
        if self._source is None:
            return None
        point = source_at(position, self.source_transform)
        if self._paints_extension and not pixel_edges:
            w, h = self.frame.width, self.frame.height
            if not clip and not (0 <= point.x() < w and 0 <= point.y() < h):
                return None
            point = QPointF(min(max(.5, point.x()), w-.5), min(max(.5, point.y()), h-.5))
            return self.original_point(point) - QPointF(.5, .5)
        if self.frame and self.frame.angle:
            w, h = self.frame.width, self.frame.height
            if not clip and not (0 <= point.x() < w and 0 <= point.y() < h):
                return None
            inset = 0 if pixel_edges else 1
            point = QPointF(min(max(0, point.x()), w-inset), min(max(0, point.y()), h-inset))
        point = self.original_point(point)
        x0, y0, x1, y1 = self.brush_bounds
        limit_x, limit_y = (x1, y1) if pixel_edges else (x1 - 1, y1 - 1)
        if x0 <= point.x() < x1 and y0 <= point.y() < y1:
            return QPointF(min(point.x(), limit_x), min(point.y(), limit_y))
        if clip:
            return QPointF(min(max(x0, point.x()), limit_x), min(max(y0, point.y()), limit_y))
        return None

    def _brush_input_point(self, position):
        point = self.original_point(source_at(position, self.source_transform))
        return point - QPointF(.5, .5) if self._paints_extension else point

    @property
    def _paints_extension(self):
        return self._brush_tool in {"smooth", "remove"} and self.frame is not None and self.frame.extends_source

    @property
    def brush_bounds(self):
        if self.frame:
            if self._paints_extension:
                frame = self.frame.envelope if self.frame.angle else self.frame
                return frame.x, frame.y, frame.x + frame.width, frame.y + frame.height
            return self.frame.intersection
        size = self.oriented_size
        return 0, 0, size.width(), size.height()

    def _reset_brush_pointer(self):
        self._brush_pointer = None
        self._brush_modifiers = Qt.KeyboardModifier.NoModifier

    @property
    def _cursor_point(self):
        if not self._shows_brush_cursor:
            return None
        if self._adjustment is not None:
            return self._adjustment[0]
        position = self._brush_pointer
        if position is not None and QRectF(self.rect()).contains(position):
            return position
        return None

    @property
    def _shows_brush_cursor(self):
        return (self.brush_enabled and not self._comparison and not self._space
                and self._source is not None and self.crop_preview is None)

    @staticmethod
    def _brush_sample(point):
        # Inverting the viewport can turn 225 into 225.00000000000003.
        # Canonicalize before duplicate detection, loop closure and recording.
        return round(point.x(), 9), round(point.y(), 9)

    def _begin_stroke(self, point, modifiers):
        if modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            return
        erase = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        if erase and not self.pending_brush:
            return
        if not self.brush_options.get("strength", 100):
            return
        self._clear_resize_preview()
        self._stroke = [self._brush_sample(point)]
        connected = False
        if (modifiers & Qt.KeyboardModifier.ShiftModifier
                and self.pending_brush and self.pending_brush[-1].erase == erase):
            previous = self.pending_brush[-1].points[-1]
            if previous != self._stroke[0]:
                self._stroke.insert(0, previous)
                connected = True
        self._stroke_options = {**self.brush_options, "erase": erase, "connected": connected}
        self._gesture = self._gesture_identity()
        self._drag_transform = self.source_transform
        self.setFocus()
        self._schedule_brush_preview()
        self._redraw()

    def _drag_point(self, position):
        # A drag may finish after navigation, but cannot sample in the new viewport.
        if self._space or self._drag_transform != self.source_transform:
            self._drag_transform = None
            return None
        if self._freehand_drag:
            return self._input_point(position, clip=True, pixel_edges=True)
        return self._brush_input_point(position)

    def _extend_freehand(self, point, *, catching_up=True):
        max_radius = self._freehand_radius
        if not max_radius:
            if point != self.selection_points[-1]:
                self.selection_points.append(point)
            return

        # Pull the visible outline behind the pointer with a distance measured
        # in screen pixels. Subdivide sparse events so the leash rounds bends
        # consistently instead of jumping across them on a fast drag.
        start = self._freehand_pointer
        travel = point - start
        length = hypot(travel.x(), travel.y())
        if not length:
            return
        self._freehand_catch.stop()
        if self._freehand_catch_tail:
            gap = start - self.selection_points[-1]
            self._freehand_distance = min(self._freehand_distance, 4 * hypot(gap.x(), gap.y()))
            self._freehand_catch_tail = False
        self._freehand_pointer = point
        spacing = max(max_radius / 6, 2 / self._drag_transform.m11())
        count = max(1, ceil(length / spacing))
        for index in range(1, count + 1):
            progress = index / count
            pointer = start + travel * progress
            pull = pointer - self.selection_points[-1]
            distance = hypot(pull.x(), pull.y())
            # Ramp up on the initial path so a small outline can still form.
            radius = min(max_radius, (self._freehand_distance + progress * length) / 4)
            if distance > radius:
                self.selection_points.append(pointer - pull * (radius / distance))
        self._freehand_distance += length
        if catching_up and point != self.selection_points[-1]:
            self._freehand_catch_origin = self.selection_points[-1]
            self._freehand_catch.start()

    def _catch_up_freehand(self, progress):
        if self._freehand_catch.state() != self._freehand_catch.State.Running:
            return
        if (not self._freehand_drag or not self.input_enabled or not self.lasso_enabled or self._comparison
                or self._space or self._drag_transform != self.source_transform
                or self._gesture != self._gesture_identity()):
            self._freehand_catch.stop()
            return
        if progress <= 0:
            return
        pointer = self._freehand_pointer
        origin = self._freehand_catch_origin
        tip = pointer if progress >= 1 else origin + (pointer - origin) * progress
        if self._freehand_catch_tail:
            self.selection_points[-1] = tip
        else:
            movement = tip - origin
            if progress < 1 and hypot(movement.x(), movement.y()) * self._drag_transform.m11() < 1:
                return
            self.selection_points.append(tip)
            self._freehand_catch_tail = True
        self._redraw()

    def _move_stroke(self, point):
        if self._gesture != self._gesture_identity():
            self._stroke.clear()
            return
        sample = self._brush_sample(point)
        if sample != self._stroke[-1]:
            self._stroke.append(sample)
            self._schedule_brush_preview()
        self._redraw()

    def _active_stroke(self, *, release=False):
        values = self._stroke_options
        radius = values["size"] / 2
        closed = None
        if self._brush_tool == "remove":
            closed = (release and not values["erase"] and not values["connected"]
                      and closes_remove_loop(self._stroke, radius))
        default_softness = SMOOTH_SELECTION_SOFTNESS if self._brush_tool == "smooth_mask" else 0
        return Stroke(tuple(self._stroke), radius, values.get("strength", 100),
                      values.get("softness", default_softness), values.get("shift_edge", 0),
                      erase=values["erase"], closed_loop=closed, feather=values.get("feather"),
                      flow=values.get("flow", 100))

    def _end_stroke(self, position):
        point = self._drag_point(position)
        if point is not None:
            self._move_stroke(point)
        if self._stroke:
            released_in_canvas = point is not None and QRectF(self.rect()).contains(position)
            stroke = self._active_stroke(release=released_in_canvas)
            self._stroke = []
            if (self._gesture == self._gesture_identity() and self.brush_enabled
                    and self._brush_overlaps_photo(stroke)):
                self.brush_finished.emit(stroke)
        self._redraw()

    def tabletEvent(self, event):
        if self.brush_enabled and self.input_enabled and not self._space:
            kind = event.type()
            if kind in {event.Type.TabletMove, event.Type.TabletRelease}:
                if event.position() != self._brush_pointer:
                    self._clear_resize_preview()
                self._brush_pointer = event.position()
                self._brush_modifiers = event.modifiers()
            if kind == event.Type.TabletPress and QRectF(self.rect()).contains(event.position()):
                self._brush_pointer = event.position()
                self._brush_modifiers = event.modifiers()
                self._begin_stroke(self._brush_input_point(event.position()), event.modifiers())
                self._redraw()
                event.accept()
                return
            if self._stroke and kind in {event.Type.TabletMove, event.Type.TabletRelease}:
                if kind == event.Type.TabletMove:
                    point = self._drag_point(event.position())
                    if point is not None:
                        self._move_stroke(point)
                else:
                    self._end_stroke(event.position())
                self._redraw()
                event.accept()
                return
            if kind == event.Type.TabletMove:
                self._redraw()
        super().tabletEvent(event)

    def mousePressEvent(self, event):
        button = event.button()
        secondary = button == Qt.MouseButton.RightButton
        self._interrupt_zoom_motion()
        if secondary:
            self._right_press_adjusts_brush = False
        if not self._space and self.input_enabled and button in (
            Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton
        ):
            if self.brush_enabled and QRectF(self.rect()).contains(event.position()):
                self._brush_pointer = event.position()
                modifiers = self._brush_modifiers = event.modifiers()
                physical_control = (Qt.KeyboardModifier.MetaModifier if platform == "darwin"
                                    else Qt.KeyboardModifier.ControlModifier)
                # AppKit can deliver Control-click as a right press with Control consumed.
                if modifiers & Qt.KeyboardModifier.AltModifier and (
                    modifiers & physical_control or (platform == "darwin" and secondary)
                ):
                    self._clear_resize_preview()
                    self._adjustment = (event.position(), dict(self.brush_options), button)
                    # Context menus can be requested after mouseReleaseEvent clears the adjustment.
                    self._right_press_adjusts_brush = secondary
                    self.setFocus()
                elif not secondary:
                    self._begin_stroke(self._brush_input_point(event.position()), modifiers)
                self._redraw()
                event.accept()
                return
            if button != Qt.MouseButton.LeftButton:
                super().mousePressEvent(event)
                return
            if self.point_tool_active and self._can_close_at(event.position()):
                self.finish_selection()
                event.accept()
                return
            point = self._input_point(event.position(), pixel_edges=True) if self.lasso_enabled else None
            if point is not None:
                self.setFocus()
                if self.selection_closed or self.freehand:
                    self.clear_selection()
                self._lasso_modifiers = event.modifiers()
                if not self.selection_points:
                    self.selection_operation = self.lasso_combination(event.modifiers())
                self._freehand_drag = self.freehand
                self._gesture = self._gesture_identity()
                if self._freehand_drag:
                    self._drag_transform = self.source_transform
                    self._freehand_radius = 36 * self.lasso_smoothing / (100 * self._drag_transform.m11())
                    self._freehand_pointer = point
                    self._freehand_distance = 0.0
                    self._freehand_catch_tail = False
                    self._freehand_catch.setDuration(220 + round(4.1 * self.lasso_smoothing))
                self.selection_points.append(point)
                if self.point_tool_active:
                    self._selection_pointer = event.position()
                    # Qt's ControlModifier is Command on macOS and Ctrl on Windows.
                    if (len(self.selection_points) >= 3
                            and event.modifiers() & Qt.KeyboardModifier.ControlModifier):
                        self.finish_selection()
                        event.accept()
                        return
                self.selection_ready.emit(len(self.selection_points) >= 3)
                self._redraw()
                event.accept()
                return
        super().mousePressEvent(event)

    def _can_close_at(self, position):
        if not self.selection_active or len(self.selection_points) < 3:
            return False
        first = self.source_transform.map(self.framed_point(self.selection_points[0]))
        delta = position - first
        return QPointF.dotProduct(delta, delta) <= self.CLOSE_RADIUS ** 2

    def mouseDoubleClickEvent(self, event):
        if (self.point_tool_active and not self._space
                and event.button() == Qt.MouseButton.LeftButton):
            if self.selection_active:
                point = self._input_point(event.position(), pixel_edges=True)
                if point is not None:
                    # A native double click normally follows the first press at the same vertex.
                    last = self.source_transform.map(self.framed_point(self.selection_points[-1]))
                    if (event.position() - last).manhattanLength() > 2:
                        self.selection_points.append(point)
                    self.finish_selection()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def brush_size_for_drag(self, initial_size, horizontal_delta):
        return round(initial_size + horizontal_delta / self.source_transform.m11())

    def mouseMoveEvent(self, event):
        if event.position() != self._brush_pointer:
            self._clear_resize_preview()
        self._brush_pointer = event.position()
        self._brush_modifiers = event.modifiers()
        if self._space and self._adjustment is not None:
            super().mouseMoveEvent(event)
            return
        if self._adjustment is not None:
            origin, values, _ = self._adjustment
            delta = event.position() - origin
            softness = values.get("softness")
            if softness is None and not delta.x() and self.brush_options["size"] == values["size"]:
                event.accept()
                return
            self.brush_adjusted.emit(self.brush_size_for_drag(values["size"], delta.x()),
                                     0 if softness is None else round(softness - delta.y()))
            self._redraw()
            event.accept()
            return
        if self.brush_enabled:
            self._redraw()
        if self._stroke or self._freehand_drag:
            point = self._drag_point(event.position())
            if point is not None:
                if self._stroke:
                    self._move_stroke(point)
                elif self._gesture == self._gesture_identity():
                    self._extend_freehand(point)
                    self._redraw()
            event.accept()
            return
        if self.lasso_enabled:
            self._lasso_modifiers = event.modifiers()
            self._selection_pointer = event.position()
            if not self._space:
                self._redraw()
        super().mouseMoveEvent(event)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        self.update_brush_modifiers(event)

    def keyReleaseEvent(self, event):
        super().keyReleaseEvent(event)
        self.update_brush_modifiers(event)

    def update_brush_modifiers(self, event):
        if self._brush_pointer is None:
            return False
        modifier = {
            Qt.Key.Key_Alt: Qt.KeyboardModifier.AltModifier,
            Qt.Key.Key_Control: Qt.KeyboardModifier.ControlModifier,
            Qt.Key.Key_Meta: Qt.KeyboardModifier.MetaModifier,
        }.get(event.key())
        if modifier is not None and event.type() != QEvent.Type.ShortcutOverride:
            self._brush_modifiers = (event.modifiers() | modifier if event.type() == QEvent.Type.KeyPress
                                     else event.modifiers() & ~modifier)
            self._redraw()
        return (modifier == Qt.KeyboardModifier.AltModifier
                and not event.modifiers() & ~modifier and self._cursor_point is not None)

    def event(self, event):
        if event.type() in {QEvent.Type.WindowDeactivate, QEvent.Type.Hide}:
            if self._freehand_drag:
                self.clear_selection()
            self.abort_brush()
        return super().event(event)

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.abort_brush(keep_pointer=True)

    def enterEvent(self, event):
        self._brush_pointer = event.position()
        self._brush_modifiers = QGuiApplication.keyboardModifiers()
        self._redraw()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._selection_pointer = None
        self._reset_brush_pointer()
        self._clear_resize_preview()
        self._redraw()
        super().leaveEvent(event)

    def _redraw(self):
        if not self._space:
            target = self._selection_pointer
            if self.point_tool_active and self.selection_active and target is not None:
                self.setCursor(Qt.CursorShape.PointingHandCursor if self._can_close_at(target)
                               else self._lasso_cursor())
            elif self._cursor_point is not None:
                self.setCursor(Qt.CursorShape.ArrowCursor if self._adjustment is not None
                               else Qt.CursorShape.BlankCursor)
            elif self.input_enabled and self.lasso_enabled:
                self.setCursor(self._lasso_cursor())
            else:
                self.unsetCursor()
        super()._redraw()

    def mouseReleaseEvent(self, event):
        if self._adjustment is not None and event.button() == self._adjustment[2]:
            self._adjustment = None
            self._brush_pointer = event.position()
            self._brush_modifiers = event.modifiers()
            self._redraw()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self.lasso_enabled:
                self._lasso_modifiers = event.modifiers()
            if self._stroke:
                self._brush_pointer = event.position()
                self._brush_modifiers = event.modifiers()
                self._end_stroke(event.position())
                event.accept()
                return
            if self._freehand_drag:
                self._freehand_catch.stop()
                point = self._drag_point(event.position())
                if point is not None:
                    self._extend_freehand(point, catching_up=False)
                self._freehand_drag = False
                if self._gesture == self._gesture_identity() and len(self.selection_points) >= 3:
                    self.finish_selection()
                else:
                    self.clear_selection()
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def _draw(self, painter):
        if self.holding_navigation:
            super()._draw(painter, photo_only=True)
            return
        if self.crop_preview is not None and not self._comparison:
            _, _, frame, image = self.crop_preview
            painter.fillRect(self.rect(), self.surround)
            bounds = self._crop_preview_bounds(frame)
            scale = bounds.width() / frame.width
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.translate(bounds.topLeft())
            painter.scale(scale, scale)
            painter.setClipRect(QRectF(0, 0, frame.width, frame.height))
            a, b = frame.matrix()
            painter.setWorldTransform(QTransform(a[0], b[0], a[1], b[1], a[2], b[2]), True)
            painter.drawImage(QRectF(0, 0, frame.source_width, frame.source_height), image)
            painter.restore()
            return
        super()._draw(painter)
        # A prepared patch can cover the previous frame only until its
        # replacement arrives, including while native tiles are loading.
        if self.smooth_patches and not self._comparison and self._source:
            (key, _, master, target), patches = self.smooth_patches
            if (key.photo == self._photo_key and self.displayed_path == master
                    and self._revision in (key.revision, key.revision + 1)
                    and target == self._display):
                painter.save()
                painter.setOpacity(1)
                painter.setWorldTransform(self.source_transform, True)
                size = self._source.size
                painter.setClipRect(QRectF(0, 0, size.width(), size.height()))
                painter.setWorldTransform(self.frame_transform(), True)
                for bounds, image in patches:
                    if (key.tool == "smooth" and not self.is_fit
                            and (image.width(), image.height()) != bounds[2:]):
                        # A Fit-only patch must never cover native inspection tiles.
                        continue
                    painter.drawImage(QRectF(*bounds), image)
                painter.restore()
        if not self.change_overlay.isNull() and self._source is not None:
            size = self._source.size
            bounds = self.source_transform.mapRect(QRectF(0, 0, size.width(), size.height()))
            painter.setOpacity(self.opacity)
            painter.drawImage(bounds, self.change_overlay)
        painter.setOpacity(1)
        if not self._draw_lasso_preview(painter) and self._ants_timer.isActive() and self._source is not None:
            painter.save()
            size = self._source.size
            painter.setWorldTransform(self.source_transform, True)
            painter.setClipRect(QRectF(0, 0, size.width(), size.height()))
            painter.setWorldTransform(self.frame_transform(), True)
            detail, fit = self._subject_outlines
            self._draw_ants(painter, fit if self.is_fit else detail, cosmetic=True)
            painter.restore()
        self._draw_refinement(painter)
        self._draw_brush(painter)
        if not self.selection_highlight or not self.lasso_enabled or not self.selection_points:
            return
        polygon = QPolygonF([self.source_transform.map(self.framed_point(point))
                             for point in self.selection_points])
        painter.setOpacity(1)
        path = QPainterPath()
        path.addPolygon(polygon)
        if self.selection_closed:
            path.closeSubpath()
            self._draw_ants(painter, path)
            return
        markers = []
        if self.point_tool_active and self._selection_pointer is not None and not self._space:
            snapping = self._can_close_at(self._selection_pointer)
            end = polygon[0] if snapping else self._selection_pointer
            path.lineTo(end)
            if snapping:
                markers.append((polygon[0], 6))
        self._draw_ants(painter, path, dashed=False)
        if (self._freehand_drag and self._freehand_radius
                and self._freehand_pointer != self.selection_points[-1]):
            pointer = self.source_transform.map(self.framed_point(self._freehand_pointer))
            painter.setPen(QPen(QColor(255, 255, 255, 170), 1, Qt.PenStyle.DotLine))
            painter.drawLine(polygon[-1], pointer)
        if not self.freehand:
            markers.extend((point, 2) for point in polygon)
            for color, width in ((Qt.GlobalColor.black, 3), (Qt.GlobalColor.white, 1)):
                painter.setPen(QPen(color, width))
                for point, radius in markers:
                    painter.drawEllipse(point, radius, radius)


    def _brush_photo_rect(self):
        if self._paints_extension:
            return self.source_transform.mapRect(QRectF(0, 0, self.frame.width, self.frame.height))
        x0, y0, x1, y1 = self.brush_bounds
        rect = self.frame_transform().mapRect(QRectF(x0, y0, x1-x0, y1-y0))
        if self.frame:
            rect = rect.intersected(QRectF(0, 0, self.frame.width, self.frame.height))
        return self.source_transform.mapRect(rect)

    def _brush_photo_path(self):
        photo = QPainterPath()
        photo.addRect(self._brush_photo_rect())
        if self.frame and self.frame.angle and not self._paints_extension:
            x0, y0, x1, y1 = self.brush_bounds
            original = QPainterPath()
            original.addRect(QRectF(x0, y0, x1 - x0, y1 - y0))
            photo = photo.intersected(self.source_transform.map(self.frame_transform().map(original)))
        return photo

    def _brush_overlaps_photo(self, stroke):
        # All six brushes have a round footprint. Only Remove can also fill a loop.
        removing = self._brush_tool == "remove"
        footprint = remove_path(stroke.record(), fill=removing)
        if removing or self._paints_extension:
            footprint.translate(.5, .5)
        footprint = self.source_transform.map(self.frame_transform().map(footprint))
        return self._brush_photo_path().intersects(footprint)

    def _render_brush_layer(self, strokes, transform, photo, viewport, dpr, *, live=False):
        if self._brush_tool == "refine_mask":
            return self._edge_brush_layer(strokes, transform, photo, viewport, dpr)
        removing = self._brush_tool == "remove"
        # Matching erasers also remove coverage at the stroke's antialiased boundary.
        erased_radii = {}
        paths = []
        extent = QRectF()
        for index, stroke in enumerate(reversed(strokes)):
            if stroke.erase and not stroke.strength and not removing:
                continue
            erased_radius = erased_radii.get(stroke.points, 0)
            if stroke.erase and (removing or (not stroke.softness and stroke.strength == 100)):
                erased_radii[stroke.points] = max(stroke.radius, erased_radius)
            elif not stroke.erase and not removing and stroke.radius <= erased_radius:
                continue
            x0, y0, x1, y1 = stroke.bounds()
            affected = transform.mapRect(self.frame_transform().mapRect(QRectF(x0, y0, x1-x0, y1-y0)))
            affected = affected.intersected(photo).intersected(viewport)
            if affected.isEmpty():
                continue
            if removing:
                record = stroke.record()
                path = remove_path(record, fill=not stroke.erase and not (live and index == 0))
                if not stroke.erase and stroke.radius <= erased_radius:
                    matching_eraser = remove_path({**record, "radius": erased_radius}, fill=False)
                    if path.subtracted(matching_eraser).isEmpty():
                        continue
                geometry = transform.map(self.frame_transform().map(path.translated(.5, .5)))
            else:
                center = .5 if self._paints_extension else 0
                passes = (overlap_segments(stroke.points, stroke.radius) if stroke.softness and not stroke.erase
                          else ((stroke.points, True),))
                geometry = [([transform.map(self.framed_point(QPointF(x + center, y + center)))
                              for x, y in points], begins_pass) for points, begins_pass in passes]
            if not stroke.erase:
                extent = extent.united(affected)
            paths.append((stroke, geometry, affected))
        if extent.isEmpty():
            return None, QImage()

        bounds = extent.toAlignedRect()
        width, height = ceil(bounds.width() * dpr), ceil(bounds.height() * dpr)
        coverage = (QImage(width, height, QImage.Format.Format_RGB32) if removing
                    else brush_mask(bounds, dpr))
        if removing:
            coverage.setDevicePixelRatio(dpr)
            coverage.fill(Qt.GlobalColor.black)
        with QPainter(coverage) as mask:
            mask.setRenderHint(QPainter.RenderHint.Antialiasing)
            mask.translate(-bounds.topLeft())
            mask.setClipRect(photo)
            has_paint = False
            for stroke, geometry, affected in reversed(paths):
                if removing:
                    mode = (QPainter.CompositionMode.CompositionMode_SourceOver if stroke.erase
                            else QPainter.CompositionMode.CompositionMode_Lighten)
                    mask.setCompositionMode(mode)
                    mask.setPen(Qt.PenStyle.NoPen)
                    mask.setBrush(Qt.GlobalColor.black if stroke.erase else Qt.GlobalColor.white)
                    mask.drawPath(geometry)
                    continue
                radius = max(stroke.radius * transform.m11(), .25 / dpr)
                if stroke.softness:
                    hardness = 1 - stroke.softness / 100
                    if stroke.erase:
                        blend_feather(mask, geometry[0][0], radius, hardness, affected, bounds, dpr,
                                      subtraction=stroke.strength / 100)
                    else:
                        for points, begins_pass in geometry:
                            if has_paint:
                                reach = radius + 1 / dpr
                                region = QPolygonF(points).boundingRect().adjusted(-reach, -reach, reach, reach)
                                blend_feather(mask, points, radius, hardness, region, bounds, dpr,
                                              continuing=not begins_pass)
                            else:
                                draw_feather(mask, points, radius, hardness, dpr)
                                has_paint = True
                    continue
                points, _ = geometry[0]
                mode = (QPainter.CompositionMode.CompositionMode_SourceOver if stroke.erase
                        else QPainter.CompositionMode.CompositionMode_Screen)
                mask.setCompositionMode(mode)
                mask.setOpacity(stroke.strength / 100 if stroke.erase else 1)
                gray = Qt.GlobalColor.black if stroke.erase else Qt.GlobalColor.white
                if len(points) == 1:
                    mask.setPen(Qt.PenStyle.NoPen)
                    mask.setBrush(gray)
                    mask.drawEllipse(points[0], radius, radius)
                else:
                    path = QPainterPath(points[0])
                    for point in points[1:]:
                        path.lineTo(point)
                    mask.strokePath(path, QPen(gray, 2 * radius, Qt.PenStyle.SolidLine,
                                               Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                mask.setOpacity(1)
                has_paint |= not stroke.erase

        if not removing:
            dither = any(stroke.softness for stroke, _, _ in paths)
            layer = tint_brush_mask(coverage, bounds, self.paint_color, self.paint_opacity, dither=dither)
        else:
            # Convert peak coverage once so opacity applies once across the layer.
            levels = np.arange(256, dtype=np.uint16)
            color = self.paint_color
            table = np.column_stack(
                [(levels * channel + 127) // 255 for channel in (color.blue(), color.green(), color.red())]
                + [levels]
            ).astype(np.uint8)
            gray = np.frombuffer(coverage.constBits(), dtype=np.uint8).reshape(height, width, 4)[:, :, 0]
            layer = QImage(width, height, QImage.Format.Format_ARGB32_Premultiplied)
            layer.setDevicePixelRatio(dpr)
            np.frombuffer(layer.bits(), dtype=np.uint8).reshape(height, width, 4)[:] = table[gray]

        subject = self._active_brush_subject()
        if subject is not None:
            if subject.isNull():
                return None, QImage()
            # Smooth has a display-frame alpha proxy. Remove uses a boolean
            # source-pixel mask, transformed with the same frame as the stroke.
            size = self.oriented_size if removing else self.working_size
            with QPainter(layer) as painter:
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, not removing or transform.m11() * dpr < 1)
                painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
                painter.translate(-bounds.topLeft())
                painter.setWorldTransform(transform, True)
                if removing:
                    painter.setWorldTransform(self.frame_transform(), True)
                painter.drawImage(QRectF(0, 0, size.width(), size.height()), subject)
        return bounds.topLeft(), layer

    def _active_brush_subject(self):
        if self._brush_tool == "smooth":
            return self._brush_subject
        if self._brush_tool == "remove" and self._protect_brush_subject:
            return self._brush_subject if self._brush_subject is not None else QImage()
        return None

    def _edge_brush_layer(self, strokes, transform, photo, viewport, dpr):
        from .refine_edge import ALGORITHM, effective_coverage

        size = self.oriented_size
        coverage = effective_coverage((size.height(), size.width()), strokes,
                                      clip=self.brush_bounds, algorithm=ALGORITHM)
        bounds = QRectF()
        frame = self.frame_transform()
        for (rows, columns), _ in coverage:
            rect = QRectF(columns.start - .5, rows.start - .5, columns.stop - columns.start, rows.stop - rows.start)
            mapped = transform.mapRect(frame.mapRect(rect))
            bounds = bounds.united(mapped.intersected(photo).intersected(viewport))
        if bounds.isEmpty():
            return None, QImage()
        display = bounds.toAlignedRect()
        image = QImage(ceil(display.width()*dpr), ceil(display.height()*dpr), QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(dpr)
        image.fill(Qt.GlobalColor.transparent)
        color = self.paint_color
        rgba = np.array([color.blue(), color.green(), color.red(), 255], np.uint8)
        with QPainter(image) as painter:
            painter.translate(-display.topLeft())
            painter.setClipRect(photo)
            painter.setWorldTransform(transform, True)
            painter.setWorldTransform(frame, True)
            for (rows, columns), covered in coverage:
                pixels = np.ascontiguousarray(covered[..., None] * rgba)
                tile = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                              QImage.Format.Format_ARGB32_Premultiplied)
                painter.drawImage(QPointF(columns.start - .5, rows.start - .5), tile)
        return display.topLeft(), image


    def _draw_refinement(self, painter):
        if not self.refine_patches or self._comparison or not self._source or self._brush_tool != "refine_mask":
            return False
        (key, _, master, target), patches = self.refine_patches
        if (key.photo != self._photo_key or target != self._display or master != self.displayed_path
                or self._revision not in (key.revision, key.revision + 1)
                or self.pending_brush):
            return False
        painter.save()
        painter.setWorldTransform(self.source_transform, True)
        size = self._source.size
        painter.setClipRect(QRectF(0, 0, size.width(), size.height()))
        painter.setWorldTransform(self.frame_transform(), True)
        for bounds, origin, image, mask, outline, changed in patches:
            painter.save()
            if self._requested_outline is not None:
                # Clear the old dashed contour on both sides of the changed pixels.
                painter.setClipRect(QRectF(*bounds).adjusted(-2, -2, 2, 2), Qt.ClipOperation.IntersectClip)
            else:
                painter.setClipPath(changed, Qt.ClipOperation.IntersectClip)
            painter.translate(*origin)
            painter.drawImage(0, 0, image)
            if self._requested_outline is not None:
                self._draw_ants(painter, outline, cosmetic=True)
            elif self._native_mask or not self.overlay.isNull():
                painter.setOpacity(self.opacity)
                painter.drawImage(0, 0, mask)
            painter.restore()
        painter.restore()
        return True

    def _draw_lasso_preview(self, painter):
        preview = self.lasso_preview
        if (not preview or not self.is_inspecting or not self._source or self._comparison
                or preview.photo != self._photo_key or preview.target != self._display
                or self._revision not in (preview.revision, preview.revision + 1)):
            return False
        old_pixels = self.displayed_path == preview.master
        final_pixels = bool(preview.final_master and self.displayed_path == preview.final_master)
        ants = self._requested_outline is not None
        if final_pixels and (not ants or self._outline_key == self._requested_outline):
            self.lasso_preview = None
            if self._subject_outlines[0].isEmpty():
                self._ants_timer.stop()
            return False
        if not old_pixels and not final_pixels:
            return False
        bounds, origin, image, mask, outline, changed = preview.patch
        painter.save()
        painter.setWorldTransform(self.source_transform, True)
        size = self._source.size
        painter.setClipRect(QRectF(0, 0, size.width(), size.height()))
        painter.setWorldTransform(self.frame_transform(), True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        if old_pixels:
            painter.save()
            painter.setClipPath(changed, Qt.ClipOperation.IntersectClip)
            painter.drawImage(*origin, image)
            if not ants and (self._native_mask or not self.overlay.isNull()):
                painter.setOpacity(self.opacity)
                painter.drawImage(*origin, mask)
            painter.restore()
        if ants:
            # Splice the native contour into the previous outline. Its artificial
            # closing edges are outside the clip, even when a subject spans it.
            seam = QRectF(*bounds).adjusted(-2, -2, 2, 2)
            if preview.outline_key == self._outline_key:
                painter.save()
                outside = QPainterPath()
                original = self.oriented_size
                outside.addRect(QRectF(0, 0, original.width(), original.height()))
                outside.addRect(seam)
                painter.setClipPath(outside, Qt.ClipOperation.IntersectClip)
                self._draw_ants(painter, self._subject_outlines[0], cosmetic=True)
                painter.restore()
            painter.setClipRect(seam, Qt.ClipOperation.IntersectClip)
            painter.translate(*origin)
            self._draw_ants(painter, outline, cosmetic=True)
        painter.restore()
        return True

    def _draw_brush(self, painter):
        paint_draft = self._brush_tool != "eraser" or self.show_eraser_draft
        strokes = self.pending_brush if paint_draft else ()
        live = bool(self._stroke and self._gesture == self._gesture_identity())
        if live and paint_draft:
            strokes = (*strokes, self._active_stroke())
        transform = self.source_transform
        if strokes and self._source is not None:
            photo = self._brush_photo_rect()
            dpr = painter.device().devicePixelRatioF()
            subject = self._active_brush_subject()
            key = (self._brush_tool, live, strokes, transform, photo, self.rect(), dpr,
                   subject.cacheKey() if subject is not None else None,
                   self.paint_color.rgba(), self.paint_opacity)
            if key != self._brush_layer_key:
                self._brush_layer_origin, self._brush_layer = self._render_brush_layer(
                    strokes, transform, photo, QRectF(self.rect()), dpr, live=live
                )
                self._brush_layer_key = key
            if not self._brush_layer.isNull():
                painter.save()
                painter.setClipPath(self._brush_photo_path())
                if self._brush_tool in {"remove", "refine_mask"}:
                    painter.setOpacity(self.paint_opacity)
                painter.drawImage(self._brush_layer_origin, self._brush_layer)
                painter.restore()
        else:
            self._brush_layer_key = None
            self._brush_layer = QImage()

        adjusting = self._adjustment is not None
        resizing = self._shows_brush_cursor and not self._stroke
        preview = self._resize_preview if resizing else None
        position = self._cursor_point if adjusting or preview is None else preview
        if position is None:
            return
        radius = max(1, self.brush_options["size"] * transform.m11() / 2)
        if adjusting or preview is not None:
            self._draw_brush_adjustment(painter, position, radius)
            return
        erase = self._adjustment is None and (
            self._stroke_options["erase"] if self._stroke
            else bool(self._brush_modifiers & Qt.KeyboardModifier.AltModifier)
            and not self._brush_modifiers & (
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
            )
        )
        painter.save()
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for color, width in ((QColor("#1e1e1e"), 2.5), (QColor("#ffffff"), 1)):
            painter.setPen(QPen(color, width))
            painter.drawEllipse(position, max(1, radius), max(1, radius))
            if erase or self.show_center_mark:
                painter.drawLine(position - QPointF(4, 0), position + QPointF(4, 0))
            if not erase and self.show_center_mark:
                painter.drawLine(position - QPointF(0, 4), position + QPointF(0, 4))
        painter.restore()

    def _draw_brush_adjustment(self, painter, position, radius):
        size = self.brush_options["size"]
        default_softness = SMOOTH_SELECTION_SOFTNESS if self._brush_tool == "smooth_mask" else 0
        softness = self.brush_options.get("softness", default_softness)
        hardness = 1 - softness / 100
        opacity = (self.brush_options.get("strength", 100) / 100
                   if self._brush_tool == "eraser" else self.paint_opacity)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        red = QColor("#ff3737")
        red.setAlphaF(opacity)
        painter.setPen(Qt.PenStyle.NoPen)
        if softness:
            origin, feather = radial_preview(
                QRectF(self.rect()), position, radius, hardness, red, opacity,
                painter.device().devicePixelRatioF(),
            )
            if not feather.isNull():
                painter.drawImage(origin, feather)
        else:
            painter.setBrush(red)
            painter.drawEllipse(position, radius, radius)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#efefef"), 1))
        painter.drawEllipse(position, radius, radius)

        rows = [("Diameter", f"{size} px")]
        if "softness" in self.brush_options:
            rows.append(("Hardness", f"{100 - softness}%"))
        rows.append(("Opacity", f"{round(opacity * 100)}%"))
        if self._brush_tool == "eraser":
            rows.append(("Flow", f"{self.brush_options.get('flow', 100)}%"))
        elif "strength" in self.brush_options:
            rows.append(("Strength", f"{self.brush_options['strength']}%"))
        metrics = painter.fontMetrics()
        labels = max(metrics.horizontalAdvance(label) for label, _ in rows)
        values = max(metrics.horizontalAdvance(value) for _, value in rows)
        width = labels + values + 30
        height = len(rows) * metrics.height() + 12
        x = max(4, min(position.x() + 14, self.width() - width - 4))
        y = max(4, min(position.y() - height - 9, self.height() - height - 4))
        rect = QRectF(x, y, width, height)
        painter.setPen(Qt.PenStyle.NoPen)
        theme = theme_for(self)
        background = QColor(theme.window)
        background.setAlpha(235)
        painter.setBrush(background)
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QColor(theme.text))
        for index, (label, value) in enumerate(rows):
            baseline = y + 6 + metrics.ascent() + index * metrics.height()
            painter.drawText(QPointF(x + 8, baseline), label)
            painter.drawText(QPointF(x + width - 8 - metrics.horizontalAdvance(value), baseline), value)
        painter.restore()


class FramePreview(QWidget):
    """Draw the proposed frame and let each edge adjust its margin."""

    dragged = Signal(str, float)
    MAX_PIXELS = 2_000_000

    def __init__(self):
        super().__init__()
        self.setMinimumSize(460, 280)
        self.photo = self.alpha = None
        self.frame = None
        self.rendered = QImage()
        self._rect = QRectF()
        self._scale = 1
        self._drag = None

    def set_images(self, photo, coverage):
        photo = photo.convertToFormat(QImage.Format.Format_RGB888)
        coverage = coverage.convertToFormat(QImage.Format.Format_Grayscale8)
        self.photo = np.frombuffer(photo.bits(), np.uint8).reshape(photo.height(), photo.bytesPerLine())[
            :, :photo.width() * 3
        ].reshape(photo.height(), photo.width(), 3).copy()
        alpha = np.frombuffer(coverage.bits(), np.uint8).reshape(coverage.height(), coverage.bytesPerLine())[
            :, :coverage.width()
        ]
        self.alpha = cv2.resize(alpha, (photo.width(), photo.height()), interpolation=cv2.INTER_NEAREST)

    def render_frame(self, frame):
        self.frame = frame
        self.rendered = QImage()
        self.update()
        if self.photo is None:
            return
        ph, pw = self.photo.shape[:2]
        sx, sy = pw / frame.source_width, ph / frame.source_height
        width, height = frame.width * sx, frame.height * sy
        scale = min(1., sqrt(self.MAX_PIXELS / (width * height)),
                    self.MAX_PIXELS / max(width, height))
        width, height = max(1, int(width * scale)), max(1, int(height * scale))
        size = max(1, round(pw * scale)), max(1, round(ph * scale))
        photo, alpha = self.photo, self.alpha
        if size != (pw, ph):
            photo = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
            alpha = cv2.resize(alpha.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        sx, sy = size[0] / frame.source_width, size[1] / frame.source_height
        # The full frame overlaps the source. Keep at least one preview pixel
        # when that overlap falls between rounded thumbnail coordinates.
        x = min(size[0] - 1, max(1 - width, round(frame.x * sx)))
        y = min(size[1] - 1, max(1 - height, round(frame.y * sy)))
        small = Frame(x, y, width, height, *size)
        self.rendered = self._image(small.render(photo, alpha))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(theme_for(self).preview))
        if not self.frame or self.photo is None:
            return
        f = self.frame
        left, top = min(f.x, 0), min(f.y, 0)
        width = max(f.x + f.width, f.source_width) - left
        height = max(f.y + f.height, f.source_height) - top
        scale = self._scale = min((self.width() - 32) / width, (self.height() - 32) / height)
        origin = QPointF((self.width() - width * scale) / 2 - left * scale,
                         (self.height() - height * scale) / 2 - top * scale)
        self._rect = QRectF(origin + QPointF(f.x * scale, f.y * scale),
                            QSizeF(f.width * scale, f.height * scale))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setOpacity(.35)
        painter.drawImage(QRectF(origin, QSizeF(f.source_width * scale, f.source_height * scale)),
                          self._image(self.photo))
        painter.setOpacity(1)
        if not self.rendered.isNull():
            painter.drawImage(self._rect, self.rendered)
        painter.setPen(QPen(QColor("#8bc7ff"), 1.5))
        painter.drawRect(self._rect)
        painter.setBrush(QColor("#8bc7ff"))
        for point in self._handles().values():
            painter.drawRect(QRectF(point.x() - 4, point.y() - 4, 8, 8))

    @staticmethod
    def _image(pixels):
        pixels = np.ascontiguousarray(pixels)
        height, width = pixels.shape[:2]
        return QImage(pixels.data, width, height, pixels.strides[0], QImage.Format.Format_RGB888).copy()

    def _handles(self):
        r = self._rect
        return {"left": QPointF(r.left(), r.center().y()), "top": QPointF(r.center().x(), r.top()),
                "right": QPointF(r.right(), r.center().y()), "bottom": QPointF(r.center().x(), r.bottom())}

    def mousePressEvent(self, event):
        if self.frame and event.button() == Qt.MouseButton.LeftButton:
            for edge, point in self._handles().items():
                if (point - event.position()).manhattanLength() <= 13:
                    axis = "x" if edge in {"left", "right"} else "y"
                    self._drag = edge, axis, self._scale, getattr(event.position(), axis)(), 0
                    event.accept()
                    return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            edge, axis, scale, start, prior = self._drag
            delta = (getattr(event.position(), axis)() - start) / scale
            delta = round(delta * (-1 if edge in {"left", "top"} else 1))
            if delta != prior:
                self.dragged.emit(edge, delta - prior)
            self._drag = edge, axis, scale, start, delta
            event.accept()

    def mouseReleaseEvent(self, event):
        if self._drag is not None:
            self.mouseMoveEvent(event)
            self._drag = None
            event.accept()
            return
        super().mouseReleaseEvent(event)


class FrameDialog(QDialog):
    def __init__(self, job, result, shape, cache, parent):
        super().__init__(parent)
        self.setWindowTitle("Frame Photo")
        self.shape = shape
        self.cache = cache
        self._paths = (result.get("source_master", result["master"]),
                       result.get("source_alpha", result["alpha"]))
        options = job.get("frame_settings", {})
        try:
            validate_frame_settings(options)
        except ValueError:
            options = {}
        self._preview_failed = False
        layout = QVBoxLayout(self)
        self.preview = FramePreview()
        self.preview.dragged.connect(self._drag)
        layout.addWidget(self.preview)
        controls = QFormLayout()
        self.units = AnchoredComboBox()
        self.units.addItem("Pixels", "px")
        self.units.addItem("Percent of canvas (relative scale)", "%")
        self.units.setCurrentIndex(int(options.get("units") == "%"))
        self._units = self.units.currentData()
        controls.addRow("Margins", self.units)
        self.margins = {}
        for edge in EDGES:
            margin = QDoubleSpinBox()
            margin.setRange(-MAX_MARGIN, MAX_MARGIN)
            margin.setDecimals(3)
            margin.setValue(options.get(edge, 0))
            margin.valueChanged.connect(self._update)
            self.margins[edge] = margin
            title = f"{edge.title()} Margin"
            caption = NumericLabel(title, margin, reset=lambda box=margin: box.setValue(0))
            margin.setAccessibleName(title)
            controls.addRow(caption, margin)
        self.aspect = AnchoredComboBox()
        self.aspect.addItem("Unlocked", None)
        for name, ratio in (("1:1", 1.), ("4:5", .8), ("5:4", 1.25), ("3:2", 1.5),
                            ("2:3", 2/3), ("16:9", 16/9), ("9:16", 9/16)):
            self.aspect.addItem(name, ratio)
        ratio = options.get("aspect")
        index = self.aspect.findData(ratio)
        if index < 0 and ratio is not None:
            self.aspect.addItem(f"{ratio:g}:1", ratio)
            index = self.aspect.count() - 1
        self.aspect.setCurrentIndex(max(0, index))
        controls.addRow("Lock aspect", self.aspect)
        self.alignment = AnchoredComboBox()
        for key, label in (("start", "Left / top"), ("center", "Centered"), ("end", "Right / bottom")):
            self.alignment.addItem(label, key)
        self.alignment.setCurrentIndex(max(0, self.alignment.findData(options.get("alignment", "center"))))
        controls.addRow("Aspect alignment", self.alignment)
        layout.addLayout(controls)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok |
                                        QDialogButtonBox.StandardButton.Cancel |
                                        QDialogButtonBox.StandardButton.Reset)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Apply Frame")
        self.buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self._reset)
        center = self.buttons.addButton("Center Margins", QDialogButtonBox.ButtonRole.ActionRole)
        center.clicked.connect(self._center)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.units.currentIndexChanged.connect(self._unit_change)
        self.aspect.currentIndexChanged.connect(self._update)
        self.alignment.currentIndexChanged.connect(self._update)
        cache.updated.connect(self._load)
        self._update()
        self._load()

    def _length(self, edge):
        return self.shape[1 if edge in {"left", "right"} else 0]

    def _unit_change(self):
        new = self.units.currentData()
        for edge, spin in self.margins.items():
            ratio = self._length(edge) / 100
            spin.setValue(spin.value() * (ratio if new == "px" else 1 / ratio))
        self._units = new
        self._update()

    def _reset(self):
        for spin in self.margins.values():
            spin.setValue(0)
        self.aspect.setCurrentIndex(0)
        self.alignment.setCurrentIndex(1)

    def _center(self):
        for first, second in (("left", "right"), ("top", "bottom")):
            a, b = self.margins[first], self.margins[second]
            margin = (a.value() + b.value()) / 2
            a.setValue(margin)
            b.setValue(margin)
        self.alignment.setCurrentIndex(1)

    def _drag(self, edge, delta):
        spin = self.margins[edge]
        if self._units == "%":
            delta *= 100 / self._length(edge)
        spin.setValue(spin.value() + delta)

    def settings(self):
        values = {edge: spin.value() for edge, spin in self.margins.items()}
        aspect = self.aspect.currentData()
        if aspect is None and not any(values.values()):
            return {}
        return {**values, "units": self._units, "aspect": aspect,
                "alignment": self.alignment.currentData(), "extension_version": CURRENT_EXTENSION_VERSION}

    def _update(self):
        ready = False
        try:
            frame = Frame.from_settings(self.settings(), self.shape)
            self.preview.render_frame(frame)
        except ValueError as error:
            message = str(error)
        else:
            ready = not self.preview.rendered.isNull()
            if self._preview_failed:
                message = "Preview unavailable"
            elif not ready:
                message = "Loading preview…"
            else:
                message = f"{frame.width} × {frame.height} pixels"
                height, width = self.preview.alpha.shape
                sx, sy = width / frame.source_width, height / frame.source_height
                preview_frame = Frame(round(frame.x * sx), round(frame.y * sy),
                                      max(1, round(frame.width * sx)), max(1, round(frame.height * sy)),
                                      width, height)
                if preview_frame.clips_anatomy(self.preview.alpha.astype(np.uint16) * 257):
                    message += " · Possible clipped anatomy at the frame edge"
        self.status.setText(message)
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(ready)

    def _load(self, *_):
        if self.preview.photo is not None:
            return
        photo = self.cache.get(self._paths[0])
        mask = self.cache.get(self._paths[1], mask="coverage")
        if photo is not None and mask is not None:
            self._preview_failed = photo.isNull() or mask.isNull()
            if not self._preview_failed:
                self.preview.set_images(photo, mask)
            self._update()
