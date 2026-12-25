"""Shared paint and motion for the workspace and thumbnail progress bars."""

from PySide6.QtCore import QEasingCurve, QRectF, QTimer, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath
from PySide6.QtWidgets import QProgressBar

from .motion import reduce_motion_enabled
from .theme import theme_for


COMPLETION_DISPLAY_MS = 280


class ProgressMotion(QVariantAnimation):
    changed = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.extent = (0.0, 0.0)
        self._target = (0.0, False)
        self._start = 0.0
        self.setDuration(140)
        self.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.setStartValue(0.0)
        self.setEndValue(1.0)
        self.valueChanged.connect(self._advance)

    def update_target(self, fraction, *, animate=True, reset=False):
        floor = 0.0 if reset else self._target[0]
        target = max(floor, fraction or 0.0), animate
        if self._target == target and not reset:
            return
        self.stop()
        self._target = target
        self._start = self.extent[1]
        if reset or not animate or self._start == target[0]:
            self.extent = (0.0, target[0])
            self.changed.emit()
            return
        self.start()

    def _advance(self, progress):
        fraction, _ = self._target
        self.extent = (0.0, self._start + (fraction - self._start) * progress)
        self.changed.emit()


def paint_progress(painter, rect, extent, theme):
    start, span = extent
    radius = rect.height() / 2
    track = QPainterPath()
    track.addRoundedRect(rect, radius, radius)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.fillPath(track, QColor(theme.progress_track))
    if span > 0:
        fill = QRectF(rect.left() + start * rect.width(), rect.top(),
                      span * rect.width(), rect.height())
        painter.setClipPath(track, Qt.ClipOperation.IntersectClip)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.progress_fill))
        painter.drawRoundedRect(fill, radius, radius)
    painter.restore()


class ProcessingBar(QProgressBar):
    completion_dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Photo processing progress")
        self.setTextVisible(False)
        self._identity = None
        self._motion = ProgressMotion(self)
        self._motion.changed.connect(self.update)
        self._complete_timer = QTimer(self, singleShot=True, interval=COMPLETION_DISPLAY_MS)
        self._complete_timer.timeout.connect(self._dismiss_completion)

    @property
    def identity(self):
        return self._identity

    @property
    def completing(self):
        return self._complete_timer.isActive()

    def show_progress(self, identity, value, maximum, description, *, moving=True):
        if identity != self._identity:
            self._complete_timer.stop()
        previous = self.value() / self.maximum() if self._identity == identity else 0.0
        value = min(maximum - 1, max(value or 0, round(previous * maximum)))
        self.setRange(0, maximum)
        self.setValue(value)
        self.setToolTip(description)
        self.setAccessibleDescription(description)
        self._motion.update_target(
            value / maximum,
            animate=moving and not reduce_motion_enabled(), reset=identity != self._identity,
        )
        self._identity = identity
        self.show()

    def finish_progress(self):
        if self._identity is None or self.completing:
            return
        self.setValue(self.maximum())
        self._motion.update_target(1.0, animate=not reduce_motion_enabled())
        self._complete_timer.start()

    def _dismiss_completion(self):
        self.clear_progress()
        self.completion_dismissed.emit()

    def clear_progress(self):
        self.hide()
        self._complete_timer.stop()
        self._motion.stop()
        self._identity = None

    def paintEvent(self, event):
        with QPainter(self) as painter:
            paint_progress(painter, QRectF(self.rect()), self._motion.extent, theme_for(self))
