"""Fit proxies and revision-scoped inspection tiles on an oriented source canvas."""

from collections import OrderedDict
from dataclasses import dataclass, field
from math import ceil, floor

import numpy as np
import tifffile
from PySide6.QtCore import (
    QEasingCurve, QEvent, QPointF, QRectF, QRunnable, QSize, Qt, QThreadPool, QTimer,
    QVariantAnimation, Signal, Slot,
)
from PySide6.QtGui import (
    QColor, QColorSpace, QCursor, QGuiApplication, QImage, QInputDevice, QOpenGLContext,
    QPainter, QTransform,
)
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QWidget
from studio_backdrop import image_io

from .display import DisplayTarget, tile_image, to_display
from .motion import reduce_motion_enabled
from .worker import _tiff_format


TILE = 512
TILE_LIMIT = 176


def source_at(point: QPointF, transform: QTransform) -> QPointF:
    """Map a logical viewport position to continuous oriented source pixels."""
    inverse, valid = transform.inverted()
    if not valid:
        raise ValueError("Source transform must be invertible")
    return inverse.map(point)


@dataclass
class Camera:
    scale: float = 0.0  # Zero represents Fit, otherwise physical pixels per source pixel.
    source: QPointF = field(default_factory=QPointF)  # Oriented, before framing.
    anchor: QPointF = field(default_factory=lambda: QPointF(0.5, 0.5))
    last_scale: float = 0.0


@dataclass(frozen=True)
class _SharpFrame:
    identity: tuple
    epoch: int
    image: QImage
    overlay: QImage
    tiles: OrderedDict


@dataclass(frozen=True)
class _FitFrame:
    identity: tuple
    image: QImage
    overlay: QImage
    optimistic_revision: int | None


def _compatible_frame(previous, requested):
    previous_mask, requested_mask = previous[3], requested[3]
    if (previous[:3] == requested[:3] and previous_mask is None
            and requested_mask and requested_mask[1] == "subject"):
        # Keep the same native RGB tiles on screen while the first subject
        # layer loads for this rendition.
        return True
    return (
        (previous == requested or previous[1] != requested[1])
        and (previous_mask and previous_mask[1]) == (requested_mask and requested_mask[1])
    )


@dataclass(frozen=True)
class Source:
    path: str
    size: QSize
    profile: bytes
    orientation: int

    @classmethod
    def open(cls, path):
        shape, profile, orientation, _ = _tiff_format(path)
        return cls(path, QSize(shape[1], shape[0]), profile, orientation)

    def tile(self, x, y, target):
        try:
            pixels = tifffile.memmap(self.path, mode="r")
        except ValueError:
            rgb = image_io.read(self.path).rgb
            return tile_image(rgb[y:y + TILE, x:x + TILE], self.profile, target)
        # Match image_io.orient without copying the entire mapped rendition.
        rgb = pixels if pixels.shape[-1] == 3 else pixels.transpose(1, 2, 0)
        if self.orientation >= 5:
            rgb = rgb.swapaxes(0, 1)
        if self.orientation in (2, 3, 6, 7):
            rgb = rgb[:, ::-1]
        if self.orientation in (3, 4, 7, 8):
            rgb = rgb[::-1]
        return tile_image(rgb[y:y + TILE, x:x + TILE], self.profile, target)


def mask_image(alpha, kind):
    values = np.rint(alpha * (255 / np.iinfo(alpha.dtype).max)).astype(np.uint8)
    pixels = np.empty((*alpha.shape, 4), dtype=np.uint8)
    if kind == "coverage":
        pixels[:, :, :3] = values[..., None]
        pixels[:, :, 3] = 255
    else:
        pixels[:, :, :3] = (35, 216, 255) if kind == "changes" else (255, 32, 32)
        pixels[:, :, 3] = values
    height, width = alpha.shape
    image = QImage(pixels.data, width, height, pixels.strides[0],
                   QImage.Format.Format_RGBA8888).copy()
    image.setColorSpace(QColorSpace(QColorSpace.NamedColorSpace.SRgb))
    return image


@dataclass(frozen=True)
class MaskSource:
    path: str
    kind: str
    size: QSize

    def tile(self, x, y, target):
        mask = tifffile.memmap(self.path, mode="r")
        if mask.shape != (self.size.height(), self.size.width()) or mask.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected source-sized grayscale coverage")
        return to_display(mask_image(mask[y:y+TILE, x:x+TILE], self.kind), target)


class _ReadTile(QRunnable):
    def __init__(self, key, source, target, finished):
        super().__init__()
        self.key = key
        self.source = source
        self.target = target
        self.finished = finished

    def run(self):
        try:
            image = self.source.tile(*self.key[2:], self.target)
        except (OSError, ValueError, RuntimeError, MemoryError):
            image = QImage()
        self.finished.emit(self.key, image)


class _GLSurface(QOpenGLWidget):
    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def paintGL(self):
        with QPainter(self) as painter:
            self.canvas._draw(painter)


class PhotoCanvas(QWidget):
    _tile_ready = Signal(tuple, QImage)
    zoom_changed = Signal(bool)
    displayed_mask_changed = Signal()
    displayed_path_changed = Signal()

    def __init__(self, parent=None, *, cameras=None, space_zoom=False):
        super().__init__(parent)
        self.image = QImage()
        self.overlay = QImage()
        self.overlay_visible = False
        self.opacity = 0.48
        self.surround = QColor("#595959")
        self.message = ""
        self.displayed_revision = None
        self.displayed_mask = None
        self.displayed_path = None
        self._revision = None
        self._photo_key = None
        self._identity = None
        self._comparison = False
        self._source = None
        self._use_tiles = True
        self._native_mask = None
        self._proxy = QImage()
        self._local_proxy = QImage()
        self._local_image = QImage()
        self._mask = QImage()
        self.cameras = cameras
        self._camera = Camera()
        self._comparison_transform = QTransform()
        self._working_size = QSize()
        self._reported_zoom = (True, None)
        self._source_origin = QPointF()
        self._display = DisplayTarget()
        self._window = None
        self._epoch = 0
        self._tiles = OrderedDict()
        self._tile_limit = TILE_LIMIT
        self._failed_tiles = set()
        self._native_ready = False
        self._sharp_frame = None
        self._comparison_tiles = None
        self._fit_frame = None
        self._flight = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._tile_ready.connect(self._store_tile, Qt.ConnectionType.QueuedConnection)
        self._space_zoom = space_zoom
        self._zoom_motion = QVariantAnimation(self, duration=180, startValue=0.0, endValue=1.0)
        self._zoom_motion.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self._zoom_motion.valueChanged.connect(self._step_zoom_motion)
        self._zoom_motion.finished.connect(self._end_zoom_motion)
        self._zoom_start = None
        self._zoom_position = None
        self._space = False
        self._space_tap = False
        self._drag = None
        self._gl = None
        if QGuiApplication.platformName() not in ("offscreen", "minimal"):
            context = QOpenGLContext()
            if context.create():
                self._gl = _GLSurface(self)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(260, 220)

    @property
    def is_fit(self):
        return self._camera.scale == 0

    @property
    def zoom_percent(self):
        if self._source is None and self.image.isNull():
            return None
        return 100 * self.source_transform.m11() * self._display.dpr

    def _notify_zoom(self, *, force=False):
        state = self.is_fit, self.zoom_percent
        if force or state != self._reported_zoom:
            self._reported_zoom = state
            self.zoom_changed.emit(self.is_fit)

    @property
    def is_inspecting(self):
        return self._use_tiles and self._camera.scale >= 1

    @property
    def can_use_inspection_proxy(self):
        return not self.image.isNull() and self._sharp_frame is None and not self._failed_tiles

    @property
    def working_size(self):
        if not self._working_size.isEmpty():
            return self._working_size
        return self._source.size if self._source is not None else self.image.size()

    @property
    def source_transform(self):
        if self._zoom_position is not None:
            return self._zoom_position
        return self._camera_transform()

    def _camera_transform(self):
        size = self.working_size
        if size.isEmpty():
            return QTransform()
        if self.is_fit:
            scale = min(max(1, self.width() - 36) / size.width(),
                        max(1, self.height() - 36) / size.height())
            source = QPointF(size.width() / 2, size.height() / 2)
            anchor = QPointF(self.width() / 2, self.height() / 2)
        else:
            scale = self._camera.scale / self._display.dpr
            source = self._camera.source - self._source_origin
            anchor = QPointF(self.width() * self._camera.anchor.x(),
                             self.height() * self._camera.anchor.y())
        return QTransform(scale, 0, 0, scale,
                          anchor.x() - source.x() * scale, anchor.y() - source.y() * scale)

    def set_source(self, photo_key, revision, path, proxy, mask, *, use_tiles=True,
                   native_mask=None, origin=None, local_proxy=None, comparison=False,
                   source_revision=None, comparison_transform=None, working_size=None):
        origin = QPointF() if origin is None else origin
        working_size = QSize() if working_size is None else working_size
        comparison_transform = QTransform() if comparison_transform is None else comparison_transform
        same_view = photo_key == self._photo_key and comparison == self._comparison
        switching_rendition = photo_key == self._photo_key and not same_view
        if self._use_tiles != use_tiles:
            self._use_tiles = use_tiles
            self._sharp_frame = None
        if photo_key != self._photo_key:
            self._end_zoom_motion(update=False)
            self._comparison_tiles = None
            self._photo_key = photo_key
            self._camera = Camera() if self.cameras is None else self.cameras.setdefault(photo_key, Camera())
        self._revision = revision
        identity = (photo_key, revision if source_revision is None else source_revision, path, native_mask)
        previous_source = self._source
        same_geometry = (same_view and origin == self._source_origin
                         and working_size == self._working_size
                         and comparison_transform == self._comparison_transform)
        if identity != self._identity or not same_geometry:
            previous_identity = self._identity
            restored_tiles = None
            if switching_rendition and use_tiles:
                cached = self._comparison_tiles
                if cached and cached[0] == identity:
                    restored_tiles = cached[1]
                self._comparison_tiles = ((previous_identity, self._tiles)
                                          if self._native_ready else None)
            if self._native_ready:
                self._sharp_frame = _SharpFrame(
                    previous_identity, self._epoch, self.image, self.overlay, self._tiles
                )
            self._identity = identity
            try:
                self._source = Source.open(path) if path else None
            except (OSError, ValueError, RuntimeError, MemoryError):
                self._source = None
            self._native_mask = MaskSource(*native_mask, self._source.size) if native_mask and self._source else None
            same_geometry = (
                same_geometry and previous_source is not None and self._source is not None
                and previous_source.size == self._source.size
            )
            compatible = (
                same_geometry and use_tiles and self._sharp_frame is not None
                and _compatible_frame(self._sharp_frame.identity, identity)
            )
            keep_displayed = restored_tiles or (same_geometry and self._fit_frame is not None)
            self._invalidate_tiles(keep_sharp=compatible, clear_displayed=not keep_displayed)
            if restored_tiles:
                self._tiles.update(((self._epoch, *key[1:]), image)
                                   for key, image in restored_tiles.items())
        self._source_origin = origin
        self._comparison = comparison
        self._comparison_transform = comparison_transform
        self._working_size = working_size
        if self._proxy.cacheKey() != proxy.cacheKey():
            self._proxy = proxy
            self.image = to_display(proxy, self._display)
        local_proxy = QImage() if local_proxy is None else local_proxy
        if self._fit_frame is not None:
            retained = self._fit_frame
            matching_edit = (
                retained.optimistic_revision is None
                or retained.optimistic_revision == identity[1]
                or (retained.optimistic_revision == revision and not local_proxy.isNull())
            )
            if not (same_geometry and matching_edit and _compatible_frame(retained.identity, identity)):
                self._fit_frame = None
        if self._local_proxy.cacheKey() != local_proxy.cacheKey():
            self._local_proxy = local_proxy
            self._local_image = to_display(local_proxy, self._display)
        if self._mask.cacheKey() != mask.cacheKey():
            self._mask = mask
            self.overlay = to_display(mask, self._display)
        self.overlay_visible = not self.overlay.isNull()
        self._notify_zoom()
        self._redraw()

    def set_display(self, target):
        if target == self._display:
            return
        self._display = target
        self._end_zoom_motion(update=False)
        self._comparison_tiles = None
        self._fit_frame = None
        self._invalidate_tiles()
        self.image = to_display(self._proxy, target)
        self._local_image = to_display(self._local_proxy, target)
        self.overlay = to_display(self._mask, target)
        self._notify_zoom()
        self._redraw()

    def _invalidate_tiles(self, *, keep_sharp=False, clear_displayed=True):
        self._epoch += 1
        self._tiles = OrderedDict()
        self._failed_tiles.clear()
        self._native_ready = False
        if not keep_sharp:
            self._sharp_frame = None
            if clear_displayed:
                self._set_displayed(None)

    def _set_displayed(self, identity, *, proxy_only=False):
        self.displayed_revision = identity[1] if identity and not proxy_only else None
        path = identity[2] if identity else None
        native_mask = identity[3] if identity and not proxy_only else None
        self._set_displayed_mask(native_mask[0] if native_mask else None)
        if path != self.displayed_path:
            self.displayed_path = path
            self.displayed_path_changed.emit()

    def _set_displayed_mask(self, mask):
        if mask != self.displayed_mask:
            self.displayed_mask = mask
            self.displayed_mask_changed.emit()

    def _sync_display(self, *_):
        if self._window is not None:
            self.set_display(DisplayTarget.for_window(self._window))

    def showEvent(self, event):
        super().showEvent(event)
        window = self.window().windowHandle()
        if window is not None and window is not self._window:
            self._window = window
            window.screenChanged.connect(self._sync_display)
            window.installEventFilter(self)
            self._sync_display()
        if self._gl is not None:
            QTimer.singleShot(0, self._check_gl)

    def _check_gl(self):
        if self.isVisible() and self._gl is not None and not self._gl.isValid():
            self._gl.hide()
            self._gl.deleteLater()
            self._gl = None
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._end_zoom_motion(update=False)
        if self._gl is not None:
            self._gl.setGeometry(self.rect())
        self._notify_zoom()

    def hideEvent(self, event):
        self._end_zoom_motion(update=False)
        super().hideEvent(event)

    def eventFilter(self, watched, event):
        if watched is self._window and event.type() == QEvent.Type.DevicePixelRatioChange:
            QTimer.singleShot(0, self._sync_display)
        return super().eventFilter(watched, event)

    def _redraw(self):
        self.update()
        if self._gl is not None:
            self._gl.update()

    def zoom_at(self, point, scale, *, animate=False):
        if self._source is None:
            return
        start = self.source_transform
        self._camera.source = source_at(point, start) + self._source_origin
        self._end_zoom_motion(update=False)
        self._camera.anchor = QPointF(point.x() / self.width(), point.y() / self.height())
        self._set_zoom_scale(scale, motion_start=start if animate else None)

    def _set_zoom_scale(self, scale, *, motion_start=None):
        self._camera.scale = min(16, max(0.05, scale))
        self._start_zoom_motion(motion_start)
        if (self._use_tiles and self._camera.scale >= 1
                and not self._native_ready and self._sharp_frame is None):
            self._set_displayed(None)
        self._notify_zoom(force=True)
        self._redraw()

    def fit(self, *, animate=False):
        start = self.source_transform if animate else None
        self._end_zoom_motion(update=False)
        if self._failed_tiles:
            self._invalidate_tiles(keep_sharp=self._sharp_frame is not None)
        if not self.is_fit:
            self._camera.last_scale = self._camera.scale
        self._camera.scale = 0.0
        self._start_zoom_motion(start)
        self._notify_zoom(force=True)
        self._redraw()

    def reset_camera(self):
        self._camera = Camera()
        self.fit()

    def toggle_zoom(self):
        if self.is_fit:
            self.actual_pixels()
        else:
            self.fit()

    def _toggle_recent_zoom(self):
        start = self.source_transform
        self._end_zoom_motion(update=False)
        if not self.is_fit:
            self._camera.last_scale = self._camera.scale
            self._camera.scale = 0.0
            if self._failed_tiles:
                self._invalidate_tiles(keep_sharp=self._sharp_frame is not None)
        else:
            if self._source is None:
                return
            position = self.mapFromGlobal(QCursor.pos())
            size = self.working_size
            fitted = self._camera_transform()
            photo = fitted.mapRect(QRectF(0, 0, size.width(), size.height()))
            if self.rect().contains(position) and photo.contains(QPointF(position)):
                anchor = QPointF(position)
            elif self._camera.last_scale:
                anchor = None
            else:
                anchor = QPointF(self.width() / 2, self.height() / 2)
            if anchor is not None:
                self._camera.source = source_at(anchor, fitted) + self._source_origin
                self._camera.anchor = QPointF(anchor.x() / self.width(), anchor.y() / self.height())
            self._camera.scale = self._camera.last_scale or 1.0

        self._start_zoom_motion(start)
        self._notify_zoom()
        self._redraw()

    def _start_zoom_motion(self, start):
        if start is not None and start != self._camera_transform() and not reduce_motion_enabled():
            self._zoom_start = self._zoom_position = start
            self._zoom_motion.start()

    def _step_zoom_motion(self, progress):
        if self._zoom_start is None:
            return
        start = self._zoom_start
        end = self._camera_transform()
        scale = start.m11() * (end.m11() / start.m11()) ** progress
        span = end.m11() - start.m11()
        # Interpolate translation by scale so a common source landmark stays anchored.
        fraction = (scale - start.m11()) / span if abs(span) > 1e-9 else progress
        self._zoom_position = QTransform(
            scale, 0, 0, scale,
            start.dx() + fraction * (end.dx() - start.dx()),
            start.dy() + fraction * (end.dy() - start.dy()),
        )
        self._redraw()

    def _end_zoom_motion(self, *, update=True):
        if self._zoom_start is not None:
            self._zoom_motion.stop()
            self._zoom_start = self._zoom_position = None
            if update:
                self._notify_zoom()
                self._redraw()

    def _interrupt_zoom_motion(self):
        if self._zoom_position is not None:
            current = self._zoom_position
            center = QPointF(self.width() / 2, self.height() / 2)
            self._end_zoom_motion(update=False)
            self._camera.scale = current.m11() * self._display.dpr
            self._camera.source = source_at(center, current) + self._source_origin
            self._camera.anchor = QPointF(.5, .5)
            self._notify_zoom()

    def actual_pixels(self, *, animate=False):
        if self._source is None:
            self._notify_zoom(force=True)
        else:
            self.zoom_at(QPointF(self.width() / 2, self.height() / 2), 1.0, animate=animate)

    def event(self, event):
        if (event.type() == QEvent.Type.NativeGesture
                and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture):
            scale = self.source_transform.m11() * self._display.dpr
            self.zoom_at(event.position(), scale * (1 + event.value()))
            return True
        return super().event(event)

    def wheelEvent(self, event):
        pixels = event.pixelDelta()
        angles = event.angleDelta()
        trackpad = (
            not pixels.isNull()
            or event.phase() != Qt.ScrollPhase.NoScrollPhase
            or event.deviceType() == QInputDevice.DeviceType.TouchPad
        )
        if trackpad and self._source is not None:
            # Some drivers send only eighths of a degree for trackpad scrolling.
            delta = QPointF(pixels) if not pixels.isNull() else QPointF(angles) / 3
            if (not self.is_fit or self._zoom_start is not None) and not delta.isNull():
                self._pan_by(delta)
            event.accept()
            return
        if self._source is not None and angles.y():
            scale = self.source_transform.m11() * self._display.dpr
            self.zoom_at(event.position(), scale * 1.2 ** (angles.y() / 120))
            event.accept()
            return
        super().wheelEvent(event)

    def _pan_by(self, delta):
        self._interrupt_zoom_motion()
        self._camera.source -= delta / self.source_transform.m11()
        self._redraw()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Space:
            if not event.isAutoRepeat() and not self._space:
                self._space = True
                self._space_tap = (self._space_zoom and event.modifiers() in (
                    Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
                                   and not QApplication.mouseButtons())
                self.setCursor(Qt.CursorShape.OpenHandCursor)
                self._redraw()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key.Key_Space and self._space:
            if not event.isAutoRepeat():
                toggle = (self._space_tap and not QApplication.activePopupWidget()
                          and not QApplication.activeModalWidget())
                self._end_pan()
                if toggle:
                    self._toggle_recent_zoom()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event):
        self._end_pan()
        super().focusOutEvent(event)

    def _end_pan(self):
        was_panning = self._space
        self._space = False
        self._space_tap = False
        self._drag = None
        self.unsetCursor()
        if was_panning:
            self._redraw()

    def mousePressEvent(self, event):
        self._interrupt_zoom_motion()
        if self._space:
            self._space_tap = False
            if not self.is_fit and event.button() == Qt.MouseButton.LeftButton:
                self._drag = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            delta = event.position() - self._drag
            self._drag = event.position()
            self._pan_by(delta)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            return
        super().mouseReleaseEvent(event)

    def _visible_tiles(self, transform, bounds):
        inverse, _ = transform.inverted()
        visible = inverse.mapRect(QRectF(self.rect())).intersected(bounds)
        for y in range(floor(visible.top() / TILE), ceil(visible.bottom() / TILE)):
            for x in range(floor(visible.left() / TILE), ceil(visible.right() / TILE)):
                yield x * TILE, y * TILE

    @Slot(tuple, QImage)
    def _store_tile(self, key, image):
        self._flight = None
        if key[0] == self._epoch:
            if image.isNull():
                self._failed_tiles.add(key)
            else:
                self._tiles[key] = image
                self._trim_tiles()

        self._redraw()

    def _trim_tiles(self):
        while len(self._tiles) > self._tile_limit:
            self._tiles.popitem(last=False)

    def _draw_inspection_error(self, painter, failed):
        message = (
            "Full-resolution preview unavailable. Switch to Fit, then back to 100% to retry."
            if failed else ""
        )
        if self.accessibleDescription() != message:
            self.setAccessibleDescription(message)
        if message:
            painter.setOpacity(1)
            painter.setPen(QColor("#ffffff"))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            available = QRectF(self.rect()).adjusted(28, 0, -28, 0)
            text = painter.boundingRect(available, flags, message)
            text.moveBottom(self.height() - 20)
            painter.fillRect(text.adjusted(-10, -6, 10, 6), QColor("#242424"))
            painter.drawText(text, flags, message)

    def _queue_visible_tiles(self, layers, positions):
        complete = bool(positions)
        failed = False
        for source in layers:
            for x, y in positions:
                key = (self._epoch, isinstance(source, MaskSource), x, y)
                if key in self._tiles:
                    self._tiles.move_to_end(key)
                    continue
                complete = False
                if key in self._failed_tiles:
                    failed = True
                elif self._flight is None:
                    self._flight = key
                    self._pool.start(_ReadTile(key, source, self._display, self._tile_ready))
        return complete, failed

    def _paint_tiles(self, painter, tiles, epoch, positions, transform, native_mask):
        painter.save()
        painter.setWorldTransform(transform, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        coverage_only = native_mask and native_mask[1] == "coverage"
        for x, y in positions:
            rgb = tiles.get((epoch, False, x, y))
            mask = tiles.get((epoch, True, x, y)) if native_mask else None
            if (rgb is None and not coverage_only) or (native_mask and mask is None):
                continue
            if not coverage_only:
                painter.setOpacity(1)
                painter.drawImage(QRectF(x, y, rgb.width(), rgb.height()), rgb)
            if mask is not None:
                painter.setOpacity(1 if coverage_only else self.opacity)
                painter.drawImage(QRectF(x, y, mask.width(), mask.height()), mask)
        painter.restore()

    def _draw(self, painter, *, photo_only=False):
        painter.fillRect(self.rect(), self.surround)
        moving = self._zoom_start is not None
        native = (self.is_inspecting or (moving and self._native_ready)) and self._source is not None
        local = not (native or photo_only) and not self._local_image.isNull()
        image = self._local_image if local else self.image
        overlay = self.overlay
        identity = self._identity if not (local or image.isNull()) else None
        fallback = self._sharp_frame
        if not (native or photo_only):
            if not image.isNull():
                self._fit_frame = _FitFrame(self._identity, image, overlay, self._revision if local else None)
            elif self._fit_frame is not None:
                fit_frame = self._fit_frame
                image, overlay = fit_frame.image, fit_frame.overlay
                identity = fit_frame.identity if fit_frame.optimistic_revision is None else None
            elif fallback is not None:
                image, overlay, identity = fallback.image, fallback.overlay, fallback.identity
        if image.isNull() and not native:
            painter.setPen(Qt.GlobalColor.black if self.surround.lightnessF() > 0.5
                           else Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
            self._draw_inspection_error(painter, False)
            self._set_displayed(None)
            return
        size = self._source.size if self._source is not None else image.size()
        bounds = QRectF(0, 0, size.width(), size.height())
        viewport = self.source_transform
        transform = self._comparison_transform * viewport
        target = viewport.mapRect(QRectF(0, 0, self.working_size.width(), self.working_size.height()))
        painter.save()
        painter.setClipRect(target, Qt.ClipOperation.IntersectClip)
        painter.fillRect(target, self.surround if self._comparison else QColor("#242424"))

        failed = False
        mask = None
        if photo_only:
            if native:
                positions = tuple(self._visible_tiles(transform, bounds))
                tiles, epoch = self._tiles, self._epoch
                # A held frame uses the complete resident RGB set or its fit image.
                native = bool(positions) and all((epoch, False, x, y) in tiles for x, y in positions)
        elif native:
            layers = [self._source]
            if self._native_mask:
                layers = ([self._native_mask] if self._native_mask.kind == "coverage"
                          else [self._source, self._native_mask])
            positions = tuple(self._visible_tiles(transform, bounds))
            self._tile_limit = max(TILE_LIMIT, len(positions) * len(layers))
            if moving:
                # Read at the settled viewport. During motion reuse resident tiles
                # when they cover the whole view, or draw the matched proxy pair.
                complete = self._native_ready and bool(positions) and all(
                    (self._epoch, isinstance(layer, MaskSource), x, y) in self._tiles
                    for layer in layers for x, y in positions
                )
            else:
                complete, failed = self._queue_visible_tiles(layers, positions)
            if complete:
                # All the visible RGB and mask tiles are ready for an atomic swap.
                self._native_ready = True
                self._sharp_frame = None
                fallback = None
            if failed:
                # A failed request may never complete. Only the requested
                # revision's proxy can stand in for its unavailable tiles.
                self._sharp_frame = None
                self._fit_frame = None
                identity = self._identity if not image.isNull() else None
                mask = None
            elif fallback is not None:
                image, overlay, identity = fallback.image, fallback.overlay, fallback.identity
                tiles, epoch = fallback.tiles, fallback.epoch
                mask = fallback.identity[3]
            elif moving and not complete:
                tiles, epoch, mask = {}, self._epoch, None
            elif not self._native_ready and not image.isNull():
                # Keep one sampling resolution until all visible tiles for this rendition arrive.
                tiles, epoch, mask, identity = {}, self._epoch, None, None
            else:
                tiles, epoch = self._tiles, self._epoch
                identity = self._identity if self._native_ready else None
                mask = self._identity[3]
        else:
            self._tile_limit = TILE_LIMIT

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if not image.isNull():
            painter.save()
            painter.setWorldTransform(transform, True)
            painter.drawImage(bounds, image)
            painter.restore()
        if native and not failed:
            self._paint_tiles(painter, tiles, epoch, positions, transform, mask)
        if not photo_only and not overlay.isNull() and mask is None and (not failed or not image.isNull()):
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setOpacity(self.opacity)
            painter.drawImage(target, overlay)
        painter.restore()
        if photo_only:
            self._set_displayed_mask(None)
            return
        self._draw_inspection_error(painter, failed)
        self._trim_tiles()
        self._set_displayed(identity, proxy_only=failed)

    def paintEvent(self, event):
        if self._gl is None or not self._gl.isValid():
            with QPainter(self) as painter:
                self._draw(painter)

    def shutdown(self):
        self._end_zoom_motion(update=False)
        self._pool.clear()
        self._pool.waitForDone()
