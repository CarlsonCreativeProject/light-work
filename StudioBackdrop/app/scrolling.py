"""Shared wheel scrolling for Lightwork's list, table, and panel viewports."""

from dataclasses import dataclass
from math import exp
from time import monotonic

from PySide6.QtCore import QEvent, QObject, QTimer, Qt
from PySide6.QtGui import QInputDevice
from PySide6.QtWidgets import (
    QAbstractItemView, QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox, QLineEdit,
    QScrollBar, QWidget,
)
from shiboken6 import isValid

from .motion import reduce_motion_enabled


_SCROLL_VIEW = "_lightworkWheelScrolling"
_HORIZONTAL_WHEEL = "_lightworkHorizontalWheel"
_STOP_INPUT = {
    QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride,
    QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick, QEvent.Type.TouchBegin,
    QEvent.Type.ApplicationDeactivate,
}
_STOP_LAYOUT = {QEvent.Type.Resize, QEvent.Type.Hide, QEvent.Type.Close}
_VALUE_CONTROLS = (QAbstractSpinBox, QComboBox, QLineEdit, QAbstractSlider)


def _clamp(bar, value):
    return min(bar.maximum(), max(bar.minimum(), value))


@dataclass
class _WheelMotion:
    position: float
    target: float
    written: int
    last_input: float = 0
    direction: int = 0
    gain: float = 1

    def add(self, bar, distance, now, step):
        direction = 1 if distance > 0 else -1
        if direction != self.direction or bar.value() != self.written:
            # Reverse from the position on screen, dropping any queued travel.
            self.position = self.target = self.written = bar.value()
            self.last_input = 0
        self.gain = min(2.2, self.gain + .4) if now - self.last_input < .16 else 1
        self.last_input = now
        self.direction = direction
        lead = max(abs(distance), min(3 * step, .8 * bar.pageStep()))
        goal = max(self.position - lead, min(self.position + lead, self.target + distance * self.gain))
        self.target = _clamp(bar, goal)

    def advance(self, bar, elapsed):
        if bar.value() != self.written:
            return False
        self.target = _clamp(bar, self.target)
        self.position += (self.target - self.position) * (1 - exp(-elapsed / .043))
        moving = abs(self.target - self.position) >= .75
        self.written = round(self.position if moving else self.target)
        bar.setValue(self.written)
        return moving


class _WheelScrolling(QObject):
    def __init__(self, app):
        super().__init__(app)
        self._area = None
        self._motion = {}
        self._last_frame = 0
        self._timer = QTimer(self, timerType=Qt.TimerType.PreciseTimer)
        self._timer.timeout.connect(self._tick)
        app.installEventFilter(self)

    def _stop(self):
        self._timer.stop()
        self._area = None
        self._motion.clear()

    def eventFilter(self, watched, event):
        kind = event.type()
        area = self._area
        if area is not None:
            if not isValid(area) or kind in _STOP_INPUT:
                self._stop()
            elif kind == QEvent.Type.WindowDeactivate and watched is area.window():
                self._stop()
            elif kind in _STOP_LAYOUT and watched in (area, area.viewport(), area.window()):
                self._stop()
        if kind == QEvent.Type.Wheel and isinstance(watched, QWidget):
            return self._wheel(watched, event)
        return False

    def _wheel(self, widget, event):
        modifiers = event.modifiers()
        if modifiers & ~Qt.KeyboardModifier.ShiftModifier:
            self._stop()
            return False

        phase = event.phase()
        pixels = event.pixelDelta()
        precise = not pixels.isNull()
        native = (precise or phase != Qt.ScrollPhase.NoScrollPhase
                  or event.device().type() == QInputDevice.DeviceType.TouchPad)
        delta = pixels if precise else event.angleDelta()
        if phase == Qt.ScrollPhase.ScrollBegin:
            self._stop()
        if delta.isNull():
            return False

        lines = QApplication.wheelScrollLines()
        shift = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        window = widget.window()
        found_view = False
        while widget is not None:
            if widget.property(_SCROLL_VIEW):
                found_view = True
                horizontal, vertical = widget.horizontalScrollBar(), widget.verticalScrollBar()
                x, y = delta.x(), delta.y()
                if x == 0 and (shift or (not native and widget.property(_HORIZONTAL_WHEEL))):
                    x, y = y, 0
                if widget.isRightToLeft():
                    x = -x
                distances = []
                for bar, amount in ((horizontal, x), (vertical, y)):
                    step = min(max(1, bar.pageStep()), 22 * lines)
                    distance = -amount if precise else -amount * step / 120
                    if distance and _clamp(bar, bar.value() + distance) != bar.value():
                        distances.append((bar, distance, step))
                if distances:
                    if native or reduce_motion_enabled():
                        self._stop()
                        for bar, distance, _ in distances:
                            bar.setValue(round(bar.value() + distance))
                    else:
                        self._animate(widget, distances)
                    event.accept()
                    return True
            elif isinstance(widget, _VALUE_CONTROLS) and not isinstance(widget, QScrollBar):
                # Let closed choices and value editors keep their normal wheel input.
                self._stop()
                return False
            if widget is window:
                break
            widget = widget.parentWidget()

        self._stop()
        if found_view:
            # An input at a boundary can reach an outer scroll area, never an unrelated control.
            event.accept()
        return found_view

    def _animate(self, area, distances):
        now = monotonic()
        if self._area is not area:
            self._stop()
            self._area = area
        for bar, distance, step in distances:
            state = self._motion.get(bar)
            if state is None:
                value = bar.value()
                state = self._motion[bar] = _WheelMotion(value, value, value)
            state.add(bar, distance, now, step)
        if not self._timer.isActive():
            refresh_rate = area.screen().refreshRate()
            self._timer.start(max(8, round(1000 / max(60, refresh_rate))))
            self._last_frame = now
            # Start moving on the same input event. Subsequent frames settle the remainder.
            self._advance(1 / 120)

    def _tick(self):
        if self._area is None or not isValid(self._area):
            self._stop()
            return
        now = monotonic()
        elapsed = min(.05, now - self._last_frame)
        self._last_frame = now
        self._advance(elapsed)

    def _advance(self, elapsed):
        for bar, state in tuple(self._motion.items()):
            if self._area is None:
                return
            if not state.advance(bar, elapsed):
                self._motion.pop(bar, None)
        if not self._motion:
            self._stop()


def enable_wheel_scrolling(view, *, horizontal_wheel=False):
    """Use pixel-based wheel scrolling while keeping the view's Qt input handlers."""
    if isinstance(view, QAbstractItemView):
        view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        view.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    view.setProperty(_SCROLL_VIEW, True)
    if horizontal_wheel:
        view.setProperty(_HORIZONTAL_WHEEL, True)
    app = QApplication.instance()
    if not hasattr(app, "_lightwork_wheel_scrolling"):
        app._lightwork_wheel_scrolling = _WheelScrolling(app)


def stop_wheel_scrolling(view):
    """Discard travel before changing a view's content geometry."""
    wheel_scrolling = getattr(QApplication.instance(), "_lightwork_wheel_scrolling", None)
    if wheel_scrolling is not None and wheel_scrolling._area is view:
        wheel_scrolling._stop()
