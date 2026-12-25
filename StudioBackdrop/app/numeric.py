"""Direct manipulation of an editable numeric control's caption."""

from weakref import ref

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import (
    QAbstractSlider, QAbstractSpinBox, QApplication, QKeySequenceEdit,
    QLabel, QLineEdit, QPlainTextEdit, QSlider, QTextEdit, QWidget,
)


def _arrow_direction(event):
    if not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier:
        return {Qt.Key.Key_Up: 1, Qt.Key.Key_Down: -1}.get(event.key(), 0)
    return 0


class _NumericControlEvents(QObject):
    """Handle hover stepping and click-away from toolbar number fields."""

    def eventFilter(self, watched, event):
        if not isinstance(watched, QWidget):
            return False
        kind = event.type()
        if kind in {QEvent.Type.FocusOut, QEvent.Type.Hide}:
            if getattr(watched, "_numeric_click_away", False):
                watched.lineEdit().deselect()
            return False
        if kind in {QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick}:
            focus = QApplication.focusWidget()
            # A click on toolbar whitespace leaves Qt's current focus in place.
            if (getattr(focus, "_numeric_click_away", False)
                    and not focus.rect().contains(focus.mapFromGlobal(event.globalPosition().toPoint()))):
                focus.clearFocus()
            return False
        if kind not in {QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress}:
            return False
        direction = _arrow_direction(event)
        if not direction or QApplication.activePopupWidget() or QApplication.mouseButtons():
            return False
        window = watched.window()
        modal = QApplication.activeModalWidget()
        if modal is not None and modal is not window:
            return False
        target = QApplication.widgetAt(QCursor.pos())
        if target is None or target.window() is not window:
            return False
        while target is not None:
            label_ref = getattr(target, "_numeric_label", None)
            label = label_ref() if label_ref is not None else None
            if label is not None:
                break
            target = target.parentWidget()
        else:
            return False
        control = label.buddy()
        if not control or not control.isEnabled() or not control.isVisible():
            return False
        # Let an active editor finish its own input before considering hover.
        focus = QApplication.focusWidget()
        focused = focus if focus is not None and watched.isAncestorOf(focus) else watched
        while focused is not None:
            if focused is control or isinstance(focused, (
                QAbstractSpinBox, QAbstractSlider, QLineEdit, QPlainTextEdit,
                QTextEdit, QKeySequenceEdit,
            )):
                return False
            focused = focused.parentWidget()
        event.accept()
        if event.type() == QEvent.Type.KeyPress:
            label._step_control(direction)
        return True


class NumericLabel(QLabel):
    def __init__(self, text, control, *, read=None, write=None, step=None, reset=None,
                 step_with_arrows=False, click_away=False, drag_value=None):
        super().__init__(text)
        self.setBuddy(control)
        self.setCursor(Qt.CursorShape.SizeHorCursor)
        self._read = control.value if read is None else read
        self._write = control.setValue if write is None else write
        self._step = control.singleStep if step is None else step
        self._drag_value = drag_value
        self._reset = reset
        self._slider = control if isinstance(control, QSlider) else None
        self._start = None
        self._changed = False
        self._numeric_label = control._numeric_label = ref(self)
        control._numeric_click_away = click_away
        app = QApplication.instance()
        if not hasattr(app, "_numeric_control_events"):
            app._numeric_control_events = _NumericControlEvents(app)
            app.installEventFilter(app._numeric_control_events)
        if step_with_arrows:
            control.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is self.buddy() and event.type() == QEvent.Type.KeyPress:
            if direction := _arrow_direction(event):
                self._step_control(direction)
                return True
        return super().eventFilter(watched, event)

    def _step_control(self, direction):
        control = self.buddy()
        if isinstance(control, QAbstractSpinBox):
            if not control.isReadOnly():
                control.stepBy(direction)
                # A spin box selects the value on step even without focus.
                if control._numeric_click_away and not control.hasFocus():
                    control.lineEdit().deselect()
        elif isinstance(control, QAbstractSlider):
            action = QAbstractSlider.SliderAction
            control.triggerAction(action.SliderSingleStepAdd if direction > 0 else action.SliderSingleStepSub)
        elif not control.isReadOnly():
            self._write(self._read() + direction * self._step())

    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or not self.buddy().isEnabled():
            super().mousePressEvent(event)
            return
        self._start = event.globalPosition().x(), self._read()
        if self._slider is not None:
            self._slider.setSliderDown(True)
        event.accept()

    def _update_value(self, event):
        x, value = self._start
        delta = event.globalPosition().x() - x
        if self._drag_value is None:
            target = value + int(delta / 2) * self._step()
        else:
            target = self._drag_value(value, delta)
        if target != value or self._changed:
            self._write(target)
            self._changed = True

    def mouseMoveEvent(self, event):
        if self._start is None:
            super().mouseMoveEvent(event)
            return
        self._update_value(event)
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if (event.button() != Qt.MouseButton.LeftButton or self._reset is None
                or not self.buddy().isEnabled()):
            super().mouseDoubleClickEvent(event)
            return
        self._start = None
        self._changed = False
        self._reset()
        if self._slider is not None:
            self._slider.setSliderDown(False)
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._start is None:
            super().mouseReleaseEvent(event)
            return
        self._update_value(event)
        self._start = None
        self._changed = False
        if self._slider is not None:
            self._slider.setSliderDown(False)
        event.accept()
