"""Reversible Photoshop-style framing in oriented source pixels."""
from dataclasses import replace
from math import atan2, degrees, radians, sin, cos

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal, QTimer
from PySide6.QtGui import (QBrush, QColor, QCursor, QPainter, QPainterPath,
                           QPen, QPixmap)
from PySide6.QtWidgets import (QComboBox, QDialog, QHBoxLayout, QLabel, QLayout, QLineEdit,
                               QPushButton, QSizePolicy, QVBoxLayout, QWidget,
                               QApplication)

from .dropdowns import AnchoredComboBox
from .composition import CURRENT_EXTENSION_VERSION, Frame
from .numeric import NumericLabel
from .theme import style_dialog, theme_for
from .tool_icons import set_tool_icon, tool_icon
from .actions import RETOUCH_DEFAULTS, RETOUCH_ENTRY_ACTIONS, event_key, route
from .workspace import (
    TOOLBAR_HEIGHT, _OptionsPopup, shortcut_hint, shortcut_tooltip,
)

LEFT = Qt.MouseButton.LeftButton
SHIFT = Qt.KeyboardModifier.ShiftModifier
ALT = Qt.KeyboardModifier.AltModifier
PAN_AXIS_LOCK_DISTANCE = 3  # Display points before the axis stops following pointer direction.
WHITE = QColor("white")
CROP_EXIT_ACTIONS = (RETOUCH_ENTRY_ACTIONS - {"crop"}) | {"grid", "retouch", "previous", "next"}
CROP_ACTIONS = CROP_EXIT_ACTIONS | {"crop", "apply_strokes", "cancel_strokes", "preferences", "help", "fullscreen"}


def rotated(point, angle):
    a = radians(angle)
    return QPointF(point.x()*cos(a)-point.y()*sin(a), point.x()*sin(a)+point.y()*cos(a))


def center(frame):
    return QPointF(frame.x+frame.width/2, frame.y+frame.height/2)


def centered(frame, point, width, height, angle=None):
    return replace(frame, x=round(point.x()-width/2), y=round(point.y()-height/2),
                   width=width, height=height, angle=frame.angle if angle is None else angle)


def rotate_frame(frame, delta):
    pivot = QPointF(frame.source_width/2, frame.source_height/2)
    location = pivot + rotated(center(frame)-pivot, delta)
    return centered(frame, location, frame.width, frame.height,
                    round((frame.angle+delta+180) % 360-180, 4))


def arrow_cursor(direction, curved):
    """Rotate a double-headed pointer in 45-degree steps, with a Retina outline."""
    pix = QPixmap(64, 64)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(16, 16)
    p.rotate(direction*45)
    if curved:
        # The base path sits above the frame and bends away from it.
        path = QPainterPath(QPointF(-9, 2))
        path.cubicTo(-5, -5, 5, -5, 9, 2)
        heads = [(-9, 2, 125), (9, 2, 55)]
    else:
        path = QPainterPath(QPointF(0, -10))
        path.lineTo(0, 10)
        heads = [(0, -10, -90), (0, 10, 90)]
    triangles = []
    for x, y, angle in heads:
        tip = QPointF(x, y)
        triangle = QPainterPath(tip)
        triangle.lineTo(tip+rotated(QPointF(-4.5, -3.6), angle))
        triangle.lineTo(tip+rotated(QPointF(-4.5, 3.6), angle))
        triangle.closeSubpath()
        triangles.append(triangle)
    for color, width in (("#ffffff", 3.3), ("#141414", 1.6)):
        pen = QPen(QColor(color), width)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)
        for triangle in triangles:
            pen.setWidthF(width-.8)
            p.setPen(pen)
            p.fillPath(triangle, QColor(color))
            p.drawPath(triangle)
    p.end()
    return QCursor(pix, 16, 16)


def busy_cursor(phase):
    pix = QPixmap(48,48)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.translate(12,12)
    p.rotate(phase*30)
    for i in range(12):
        for color, width in ((QColor(0,0,0,155), 2.8), (QColor(255,255,255,56+18*i), 1.65)):
            pen = QPen(color,width)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(0,5), QPointF(0,8))
        p.rotate(30)
    p.end()
    return QCursor(pix,12,12)


class CropCanvas(QWidget):
    leveled = Signal()
    resume = Signal()
    frame_changed = Signal()

    def __init__(self, image, frame):
        super().__init__()
        self.image = image
        self._frame = frame
        self.drag = None
        self._pan_axis = None
        self.ratio = None
        self.guide = "Thirds"
        self.shield = True
        self.straighten = False
        self.turn_cursors = [arrow_cursor(i, True) for i in range(8)]
        self.resize_cursors = [arrow_cursor(i, False) for i in range(4)]
        self.busy = False
        self.result = None
        self._cursor_override = False
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        tile = QPixmap(6, 6)
        tile.fill(WHITE)
        p = QPainter(tile)
        for i in (0, 3):
            p.fillRect(i, i, 3, 3, QColor("#cdcdcd"))
        p.end()
        self.checker = QBrush(tile)
        self.zoom = 1
        self.setMinimumSize(320, 240)

    @property
    def frame(self):
        return self._frame

    @frame.setter
    def frame(self, frame):
        if frame != self._frame:
            self._frame = frame
            self.frame_changed.emit()
            if self.isVisible():
                self.refresh_cursor()

    def resizeEvent(self, event):
        self.fit()

    def fit(self):
        f = self.frame
        self.zoom = min((self.width()-90)/max(f.width, f.source_width),
                        (self.height()-90)/max(f.height, f.source_height))
        if self.isVisible():
            self.refresh_cursor()
        self.update()

    @property
    def middle(self):
        return QPointF(self.width()/2, self.height()/2)

    @property
    def box(self):
        rect = QRectF(0, 0, self.frame.width*self.zoom, self.frame.height*self.zoom)
        rect.moveCenter(self.middle)
        return rect

    def hit(self, pos):
        if self.straighten:
            return "line"
        b = self.box
        if b.adjusted(-7, -7, 7, 7).contains(pos):
            x = -1 if abs(pos.x()-b.left()) <= 7 else int(abs(pos.x()-b.right()) <= 7)
            y = -1 if abs(pos.y()-b.top()) <= 7 else int(abs(pos.y()-b.bottom()) <= 7)
            return (x, y) if x or y else "pan"
        return "turn"

    def direction(self, pos):
        # Normalize by both half extents so every corner stays diagonal on wide crops.
        v = pos-self.middle
        b = self.box
        return round(degrees(atan2(v.x()/b.width(), -v.y()/b.height()))/45) % 8

    def set_crop_cursor(self, cursor):
        self.setCursor(cursor)
        editor = self.window()
        window = editor.windowHandle()
        if window is not None:
            window.setCursor(self.cursor())
        if (QApplication.platformName() != "cocoa"
                or QApplication.applicationState() != Qt.ApplicationState.ApplicationActive
                or QApplication.activeModalWidget() is not editor
                or QApplication.activePopupWidget()
                or not self.rect().contains(self.mapFromGlobal(QCursor.pos()))):
            self.release_cursor_override()
        elif self._cursor_override:
            QApplication.changeOverrideCursor(self.cursor())
        elif QApplication.overrideCursor() is None:
            # AppKit can reset the window cursor while the Crop dialog becomes key.
            # Use a temporary override only while the pointer is over its canvas.
            QApplication.setOverrideCursor(self.cursor())
            self._cursor_override = True

    def release_cursor_override(self):
        if self._cursor_override:
            QApplication.restoreOverrideCursor()
            self._cursor_override = False

    def hover(self, pos):
        if self.busy:
            return
        elif self.result is not None:
            self.set_crop_cursor(Qt.CursorShape.CrossCursor)
        else:
            hit = self.hit(pos)
            if isinstance(hit, tuple):
                x, y = hit
                self.set_crop_cursor(self.resize_cursors[round(degrees(atan2(x,-y))/45) % 4])
            elif hit == "turn":
                self.set_crop_cursor(self.turn_cursors[self.direction(pos)])
            else:
                self.set_crop_cursor(Qt.CursorShape.CrossCursor if hit == "line" else Qt.CursorShape.OpenHandCursor)

    def refresh_cursor(self):
        if not self.isVisible():
            return
        position = self.mapFromGlobal(QCursor.pos())
        if self.rect().contains(position):
            if self.drag or self.busy:
                self.set_crop_cursor(self.cursor())
            else:
                self.hover(QPointF(position))
        else:
            self.unsetCursor()
            self.release_cursor_override()

    def enterEvent(self, event):
        self.hover(event.position())
        super().enterEvent(event)

    def leaveEvent(self, event):
        self.release_cursor_override()
        if QApplication.platformName() == "cocoa" and QApplication.widgetAt(QCursor.pos()) is self:
            # Cocoa can send a Leave as the modal window becomes key, even
            # while the pointer is over this canvas.
            QTimer.singleShot(0, self, self.refresh_cursor)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if self.busy:
            return
        if self.result is not None:
            self.resume.emit()
            return
        if event.button() != LEFT:
            return
        self.setFocus()
        self.start = self.pointer = event.position()
        self.base = self.frame
        self.drag = self.hit(self.start)
        self.tip = ""
        if self.drag == "pan":
            self._pan_axis = None
            self.set_crop_cursor(Qt.CursorShape.ClosedHandCursor)

    def keyPressEvent(self, event):
        if self.drag == "pan" and event.key() == Qt.Key.Key_Shift:
            if not event.isAutoRepeat():
                self.move_to(self.pointer, event.modifiers() | SHIFT)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if self.drag == "pan" and event.key() == Qt.Key.Key_Shift:
            if not event.isAutoRepeat():
                self.move_to(self.pointer, event.modifiers() & ~SHIFT)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mouseMoveEvent(self, event):
        if self.drag:
            self.move_to(event.position(), event.modifiers())
            return
        self.hover(event.position())

    def move_to(self, pos, mods):
        self.pointer = pos
        if self.drag == "turn":
            self.set_crop_cursor(self.turn_cursors[self.direction(pos)])
        delta = pos-self.start
        d = delta/self.zoom
        f = self.base
        c = center(f)
        if self.drag == "pan":
            axis = None
            if mods & SHIFT:
                axis = self._pan_axis
                if axis is None:
                    x, y = abs(delta.x()), abs(delta.y())
                    axis = Qt.Orientation.Horizontal if x >= y else Qt.Orientation.Vertical
                    if max(x, y) >= PAN_AXIS_LOCK_DISTANCE:
                        self._pan_axis = axis
            else:
                self._pan_axis = None
            if axis == Qt.Orientation.Horizontal:
                d.setY(0)
            elif axis == Qt.Orientation.Vertical:
                d.setX(0)
            self.frame = centered(f, c-d, f.width, f.height)
            self.tip = f"X: {round(d.x())} px\nY: {round(d.y())} px"
        elif self.drag in ("turn", "line"):
            def angle(v):
                return degrees(atan2(v.y(), v.x()))
            if self.drag == "line":
                delta = 45 - (angle(d)+45) % 90
            else:
                delta = angle(pos-self.middle)-angle(self.start-self.middle)
                if mods & SHIFT:
                    delta = round(delta/15)*15
            self.frame = rotate_frame(f, delta) if self.drag == "turn" else f
            self.tip = f"{(f.angle+delta+180)%360-180:.1f}°"
        else:
            x, y = self.drag
            w, h = max(48, f.width+2*x*d.x()), max(48, f.height+2*y*d.y())
            ratio = self.ratio
            if mods & SHIFT and ratio is None:
                ratio = f.width/f.height
                if x and y and (w > h) != (ratio > 1):
                    ratio = 1/ratio
            if ratio:
                if not y or (x and abs(w-f.width) >= abs(h-f.height)):
                    h = w/ratio
                else:
                    w = h*ratio
                factor = max(1, 48/min(w, h))
                w, h = w*factor, h*factor
            w, h = round(w), round(h)
            if not mods & ALT:
                c += QPointF(x*(w-f.width)/2, y*(h-f.height)/2)
            self.frame = centered(f, c, w, h)
            self.tip = f"W: {w} px\nH: {h} px"
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag and event.button() == LEFT:
            self.move_to(event.position(), event.modifiers())
            if self.drag == "line":
                d = event.position()-self.start
                if d.manhattanLength() > 4:
                    self.frame = rotate_frame(self.base, 45-(degrees(atan2(d.y(), d.x()))+45)%90)
                self.straighten = False
                self.leveled.emit()
            self.drag = None
            self.hover(event.position())
            if self.box.width() > self.width()-40 or self.box.height() > self.height()-40:
                self.fit()
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme_for(self).preview))
        content = QPainterPath()
        f, b, z = self.frame, self.box, self.zoom
        if self.result is not None:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(b, self.result)
            p.end()
            return
        if self.busy:
            p.setClipRect(b)
        if isinstance(self.drag, tuple):
            previous = QRectF(0, 0, self.base.width*z, self.base.height*z)
            previous.moveCenter(self.middle + (center(self.base)-center(f))*z)
            p.fillRect(previous, self.checker)
            content.addRect(previous)
        else:
            p.fillRect(b, self.checker)
        p.save()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.translate(self.middle - center(f)*z)
        p.scale(z, z)
        p.translate(f.source_width/2, f.source_height/2)
        p.rotate(f.angle)
        photo = QRectF(-f.source_width/2, -f.source_height/2, f.source_width, f.source_height)
        p.drawImage(photo, self.image)
        footprint = QPainterPath()
        footprint.addRect(photo)
        content = content.united(p.transform().map(footprint))
        p.restore()
        if self.busy:
            p.end()
            return
        if self.shield:
            shade = QPainterPath()
            shade.addRect(QRectF(self.rect()))
            shade.addRect(b)
            p.save()
            p.setClipPath(shade)
            p.fillPath(content, QColor(0, 0, 0, 65))
            p.restore()
        grid = "Grid" if self.drag in ("turn", "line") else self.guide
        p.setPen(QPen(QColor(255,255,255,135), 1))
        if grid != "None":
            for vertical, size in ((True, b.width()), (False, b.height())):
                n = 3 if grid == "Thirds" else max(2, round(size/32))
                for i in range(1, n):
                    offset = size*i/n
                    if vertical:
                        p.drawLine(b.topLeft()+QPointF(offset,0), b.bottomLeft()+QPointF(offset,0))
                    else:
                        p.drawLine(b.topLeft()+QPointF(0,offset), b.topRight()+QPointF(0,offset))
        p.drawRect(b)
        for color, width in ((QColor(0,0,0,110), 5), (WHITE, 3)):
            pen = QPen(color, width)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p.setPen(pen)
            for x in (-1, 1):
                for y in (-1, 1):
                    corner = b.center()+QPointF(x*b.width()/2, y*b.height()/2)
                    p.drawLine(corner, corner-QPointF(x*min(16,b.width()/5),0))
                    p.drawLine(corner, corner-QPointF(0,y*min(16,b.height()/5)))
                for side, bar in ((QPointF(x*b.width()/2,0), QPointF(0,min(18,b.height()/6))),
                                  (QPointF(0,x*b.height()/2), QPointF(min(18,b.width()/6),0))):
                    p.drawLine(b.center()+side-bar, b.center()+side+bar)
        if self.drag == "line":
            for color, width in (("black", 3), ("white", 1)):
                p.setPen(QPen(QColor(color), width))
                p.drawLine(self.start, self.pointer)
                for point in (self.start, self.pointer):
                    p.drawEllipse(point, 3, 3)
        if self.drag and self.tip:
            font = p.font()
            font.setPixelSize(11)
            p.setFont(font)
            lines = self.tip.splitlines()
            width = max(map(p.fontMetrics().horizontalAdvance, lines))+14
            box = QRectF(min(self.width()-width, self.pointer.x()+14),
                         max(0, self.pointer.y()-40), width, 14*len(lines)+6)
            p.fillRect(box, QColor(12,12,12,230))
            p.setPen(WHITE)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.tip)
        p.end()


class CropEditor(QDialog):
    undo_requested = Signal()
    preferences_requested = Signal()

    def __init__(self, image, frame, parent=None):
        super().__init__(parent, Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setWindowTitle("Crop and Expand")
        self.initial = frame
        self.commit = None
        self.close_after_apply = False
        self.shortcut_bindings = lambda: RETOUCH_DEFAULTS
        self.exit_action = None
        style_dialog(self, "crop")
        self.canvas = c = CropCanvas(image, frame)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setSpacing(0)
        layout.setContentsMargins(0,0,0,0)
        self.bar = QWidget(objectName="cropBar")
        self.bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.bar.setFixedHeight(TOOLBAR_HEIGHT)
        self._options_row = QHBoxLayout(self.bar)
        self._options_row.setContentsMargins(12, 7, 12, 7)
        self._options_row.setSpacing(4)
        layout.addWidget(self.bar)
        layout.addWidget(c, 1)

        def group():
            widget = QWidget()
            widget.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
            row = QHBoxLayout(widget)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            return widget, row

        self._title, title = group()
        self._title_icon = QLabel()
        title.addWidget(self._title_icon)
        self._title_name = name = QLabel("Crop and Expand")
        self._title_icon.setAccessibleName(name.text())
        name.setProperty("heading", True)
        title.addWidget(name)

        def button(row, name, tip, fn, *, icon=None, icon_only=False, primary=False):
            btn = QPushButton("" if icon_only else name)
            if primary:
                btn.setProperty("primary", True)
            if icon:
                set_tool_icon(self, btn, icon)
                btn.setIconSize(QSize(17,17))
            btn.setFixedHeight(27)
            if icon_only:
                btn.setProperty("iconOnly", True)
                btn.setFixedWidth(26)
            btn.setAutoDefault(False)
            btn.setToolTip(name)
            btn.setAccessibleName(name)
            btn.setAccessibleDescription(tip)
            btn.clicked.connect(fn)
            row.addWidget(btn)
            return btn

        self._ratio_controls, ratio = group()
        self.presets = AnchoredComboBox()
        self.presets.setFixedSize(80, 27)
        self.presets.setAccessibleName("Aspect Ratio")
        self.presets.setToolTip("Aspect Ratio")
        self.presets.addItems(["Ratio", "Original", "1 : 1", "4 : 5", "2 : 3", "5 : 7", "16 : 9"])
        ratio.addWidget(self.presets)
        self.w, self.h = QLineEdit(), QLineEdit()
        for field, label in ((self.w, "Width"), (self.h, "Height")):
            field.setFixedHeight(27)
            field.setMaxLength(7)
            field.setAlignment(Qt.AlignmentFlag.AlignCenter)
            field.setPlaceholderText("—")
            field.setAccessibleName(f"{label} Ratio")
            field.setToolTip(f"{label} Ratio")
            field.textEdited.connect(self.custom)
            field.editingFinished.connect(self.constrain)
        ratio.addWidget(self._ratio_label(self.w, self.h, "Width"))
        ratio.addWidget(self.w)
        button(ratio, "Swap Ratio", "Swap the width and height of the frame", self.swap,
               icon="swap", icon_only=True)
        ratio.addWidget(self._ratio_label(self.h, self.w, "Height"))
        ratio.addWidget(self.h)
        self.clear_button = button(ratio, "Clear Ratio", "Unlock the ratio and keep the current frame", self.clear)

        self._level_controls, leveling = group()
        self.level = button(leveling, "Straighten", "Drag along a line that should be level or vertical",
                            self.straighten, icon="straighten")
        self.level.setObjectName("level")
        self.level.setCheckable(True)
        c.leveled.connect(lambda: self.level.setChecked(False))
        self._guide_controls, guides = group()
        self.guide = AnchoredComboBox()
        self.guide.setFixedSize(68, 27)
        self.guide.addItems(["Thirds", "Grid", "None"])
        self.guide.setAccessibleName("Crop Guides")
        self.guide.setToolTip("Crop Guides")
        self.guide.currentTextChanged.connect(self.overlay)
        guides.addWidget(self.guide)
        self.shield = button(guides, "Shade Outside Crop", "Dim the area outside the crop frame", self.shade,
                             icon="shade", icon_only=True)
        self.shield.setCheckable(True)
        self.shield.setChecked(True)
        self.fill = QLabel("Fills exposed background", c)
        self.fill.setObjectName("feedback")
        self.fill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        canvas_notice = QVBoxLayout(c)
        canvas_notice.setContentsMargins(12, 12, 12, 12)
        canvas_notice.addStretch()
        canvas_notice.addWidget(self.fill, alignment=Qt.AlignmentFlag.AlignLeft)
        self._crop_actions, actions = group()
        self.reset_button = button(actions, "Reset Frame", "Restore the full canvas and clear rotation and ratio",
                                   self.reset)
        self.cancel_button = button(actions, "Cancel", "Exit Crop and Expand", self.reject)
        self.apply_button = button(actions, "Apply Crop", "Preview the crop and preserve an adjustable frame",
                                   self.accept, icon="apply_crop", primary=True)
        self.presets.activated.connect(self.preset)
        self.done_button = button(actions, "Done", "Return to Retouch with the adjusted frame", self.reject,
                                  primary=True)
        self.set_shortcut_hints()
        self.done_button.hide()
        row = self._options_row
        for group_widget in (self._title, self._ratio_controls, self._level_controls, self._guide_controls):
            row.addWidget(group_widget)
        self.more = button(row, "More options", "Additional crop controls", self._show_options, icon="more", icon_only=True)
        self.more.setIconSize(QSize(21, 21))
        self.more.setFixedWidth(28)
        self._more_popup = _OptionsPopup(self.bar)
        self._more_popup.dismissed.connect(lambda: QTimer.singleShot(0, self, self._restore_focus))
        self._overflow = ()
        row.addStretch()
        row.addWidget(self._crop_actions)
        for field in (self.w, self.h):
            field.textChanged.connect(self._refresh_options)
        self._arrange_options(self.width())
        self._update_title_icon()
        self._update_fill()
        c.frame_changed.connect(self._update_fill)
        self.error = QLabel(c)
        self.error.setObjectName("feedback")
        self.error.move(12,12)
        self.error.hide()
        c.resume.connect(self.edit_again)
        self.phases = [busy_cursor(i) for i in range(12)]
        self.phase = 0
        self.spinner = QTimer(self)
        self.spinner.timeout.connect(self.spin)
        self.notice = QTimer(self)
        self.notice.setSingleShot(True)
        self.notice.timeout.connect(self.show_wait)
        c.setFocus()

    def set_shortcut_hints(self):
        bindings = self.shortcut_bindings()
        self._title.setAccessibleDescription("Reframe or extend the backdrop")
        cancel_key = shortcut_hint(bindings, "cancel_strokes", primary=True)
        self.cancel_button.setToolTip(shortcut_tooltip("Cancel", cancel_key))
        self.done_button.setToolTip(shortcut_tooltip("Done", cancel_key))

    def _show_options(self):
        self._more_popup.open_below(self.more)
        self.guide.setFocus(Qt.FocusReason.PopupFocusReason)

    def _restore_focus(self):
        if not self.isVisible() or QApplication.activePopupWidget():
            return
        self.activateWindow()
        target = self.canvas if self.canvas.straighten or not self.more.isVisible() else self.more
        target.setFocus(Qt.FocusReason.PopupFocusReason)

    def _refresh_options(self):
        self._arrange_options(self.width())

    def _arrange_options(self, width):
        row = self._options_row
        margins = row.contentsMargins()
        gap = row.spacing()
        available = width - margins.left() - margins.right()
        fields = (self.w, self.h)
        preferred = [max(57, field.fontMetrics().horizontalAdvance("8" * field.maxLength()) + 14)
                     for field in fields]
        minimum = [size if field.hasFocus() else field.fontMetrics().horizontalAdvance(field.text() or "—") + 14
                   for field, size in zip(fields, preferred)]
        minimum = [min(size, max(26, needed)) for size, needed in zip(preferred, minimum)]

        # Measure the full row even when controls are already in the popup.
        groups = (self._title, self._ratio_controls, self._level_controls,
                  self._guide_controls, self._crop_actions)
        required = sum(group.layout().sizeHint().width() for group in groups) + 4 * gap
        if self._title_name.isHidden():
            required += self._title_name.sizeHint().width() + gap
        required += sum(preferred) - sum(field.width() for field in fields)
        for button in (self.clear_button, self.reset_button):
            if button in self._overflow:
                required += button.sizeHint().width() + gap
        for field, size, limit in zip(fields, preferred, minimum):
            shrink = min(size - limit, max(0, required - available))
            field.setFixedWidth(size - shrink)
            required -= shrink

        self._title_name.setVisible(required <= available)
        if required > available:
            required -= self._title_name.sizeHint().width() + gap
        overflow = []
        for control in (self._guide_controls, self._level_controls, self.reset_button, self.clear_button):
            if required <= available:
                break
            if not overflow:
                required += self.more.width() + gap
            overflow.append(control)
            required -= control.sizeHint().width() + gap
        if tuple(overflow) != self._overflow:
            self._more_popup.hide()
            for control in reversed(self._overflow):
                if control is self.reset_button:
                    self._crop_actions.layout().insertWidget(0, control)
                elif control is self.clear_button:
                    self._ratio_controls.layout().addWidget(control)
                else:
                    row.insertWidget(2, control)
                control.show()
            for control in overflow:
                self._more_popup.layout().addWidget(control)
                control.show()
            self._overflow = tuple(overflow)
        self.more.setVisible(bool(overflow))

    def resizeEvent(self, event):
        self._arrange_options(event.size().width())
        super().resizeEvent(event)

    def show_over(self, workspace):
        """Show the editor over the workspace without the macOS sheet transition."""
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        self.set_shortcut_hints()
        self.setGeometry(workspace.geometry())
        self.ensurePolished()
        self._arrange_options(self.width())
        self.layout().activate()
        self.show()
        self.canvas.refresh_cursor()

    def event(self, event):
        if event.type() == QEvent.Type.WindowActivate:
            QTimer.singleShot(0, self.canvas, self.canvas.refresh_cursor)
        elif event.type() == QEvent.Type.WindowDeactivate:
            self.canvas.release_cursor_override()
        return super().event(event)

    def showEvent(self, event):
        QApplication.instance().installEventFilter(self)
        super().showEvent(event)
        self._refresh_options()
        self.layout().activate()
        self._options_row.activate()
        self._ratio_controls.layout().activate()

    def hideEvent(self, event):
        QApplication.instance().removeEventFilter(self)
        self.canvas.release_cursor_override()
        super().hideEvent(event)

    def _update_title_icon(self):
        icon = tool_icon("crop", theme=theme_for(self))
        self._title_icon.setPixmap(icon.pixmap(QSize(17, 17), self.devicePixelRatioF()))

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange and hasattr(self, "_title_icon"):
            self._update_title_icon()
        if event.type() in {QEvent.Type.FontChange, QEvent.Type.StyleChange} and hasattr(self, "_overflow"):
            self._arrange_options(self.width())

    def _update_fill(self):
        self.fill.setVisible(self.canvas.result is None and not self.canvas.busy
                             and self.canvas.frame.extends_source)

    def eventFilter(self, watched, event):
        if not isinstance(watched, QWidget):
            return super().eventFilter(watched, event)
        kind = event.type()
        if (kind in {QEvent.Type.Enter, QEvent.Type.MouseMove}
                and watched not in (self, self.canvas) and not self.canvas.isAncestorOf(watched)):
            self.canvas.release_cursor_override()
        elif kind in {QEvent.Type.Show, QEvent.Type.Hide} and watched.isWindow() and watched is not self:
            if kind == QEvent.Type.Show:
                self.canvas.release_cursor_override()
            else:
                QTimer.singleShot(0, self.canvas, self.canvas.refresh_cursor)
        elif kind in (QEvent.Type.FocusIn, QEvent.Type.FocusOut) and watched in (self.w, self.h):
            QTimer.singleShot(0, self, self._refresh_options)
        elif (kind == QEvent.Type.KeyPress and watched in (self.w, self.h)
              and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)):
            if not event.isAutoRepeat():
                if self.constrain():
                    self.error.hide()
                else:
                    self.message("Enter two positive ratio values or click Clear.")
            event.accept()
            return True
        elif (kind == QEvent.Type.KeyPress and self.bar.isAncestorOf(watched)
                and not isinstance(watched, QLineEdit) and not QApplication.activePopupWidget()):
            action = route(event_key(event), "Crop", self.shortcut_bindings())
            combo_navigation = isinstance(watched, QComboBox) and action in {"previous", "next"}
            if action in CROP_ACTIONS and not combo_navigation:
                self.keyPressEvent(event)
                return True
        return super().eventFilter(watched, event)

    def _ratio_label(self, field, other, name):
        start_frame = None

        def value(control, fallback):
            try:
                amount = float(control.text())
            except ValueError:
                return fallback
            return amount if .01 <= amount <= 100_000 else fallback

        def read():
            nonlocal start_frame
            start_frame = self.canvas.frame
            width, height = start_frame.width, start_frame.height
            relative = width / height if field is self.w else height / width
            return value(field, relative * value(other, 1))

        def write(amount):
            reference = value(other, 1)
            amount = max(reference / 20, min(reference * 20, amount))
            field.setText(f"{amount:.6g}")
            other.setText(f"{reference:.6g}")
            self.custom()
            self.constrain(start_frame)

        label = NumericLabel(name, field, read=read, write=write, step=lambda: .1,
                             reset=self.clear, step_with_arrows=True)
        label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        label.setAccessibleName(name)
        label.setToolTip(f"{name} Ratio")
        return label

    def custom(self):
        self.presets.setCurrentIndex(0)
        self.error.hide()
        self.edit_again()

    def edit_again(self):
        if self.canvas.result is not None:
            self.canvas.result = None
            self._update_fill()
            self.done_button.hide()
            self.apply_button.show()
            self.cancel_button.show()
            self._refresh_options()
            self.canvas.refresh_cursor()
            self.canvas.update()

    def show_wait(self):
        if self.canvas.busy:
            self.message("Applying crop…   Esc returns to Retouch while processing continues.")

    def message(self, text):
        self.error.setText(text)
        self.error.adjustSize()
        self.error.show()

    def spin(self):
        position = self.canvas.mapFromGlobal(QCursor.pos())
        cursor = self.phases[self.phase]
        if self.canvas.rect().contains(position):
            self.canvas.set_crop_cursor(cursor)
        else:
            self.canvas.setCursor(cursor)
        self.phase = (self.phase+1)%len(self.phases)

    def working(self, busy, *, preview=False):
        c = self.canvas
        c.busy = busy
        self._update_fill()
        self._more_popup.hide()
        self.bar.setEnabled(not busy or preview)
        for controls in (self._ratio_controls, self._guide_controls, self._level_controls, self.reset_button):
            controls.setEnabled(not busy)
        self.apply_button.setVisible(not busy and c.result is None)
        self.cancel_button.setVisible(not busy and c.result is None)
        self.done_button.setVisible(preview or (not busy and c.result is not None))
        self._refresh_options()
        self.error.hide()
        if busy:
            self.level.setChecked(False)
            c.straighten = False
            c.setFocus()
            if preview:
                c.set_crop_cursor(Qt.CursorShape.ArrowCursor)
            else:
                self.spin()
                self.spinner.start(70)
                self.notice.start(1200)
        else:
            self.spinner.stop()
            self.notice.stop()
            c.refresh_cursor()
        c.update()

    def reveal(self, image):
        c = self.canvas
        self.initial = c.frame
        c.result = image
        self._update_fill()
        self.working(False)
        c.setFocus()

    def preset(self, index):
        self.edit_again()
        self.error.hide()
        if not index:
            return self.clear()
        f = self.canvas.frame
        a, b = (f.source_width, f.source_height) if index == 1 else self.presets.currentText().split(" : ")
        self.w.setText(str(a))
        self.h.setText(str(b))
        self.constrain()

    def constrain(self, reference_frame=None):
        if not self.w.text() and not self.h.text():
            self.canvas.ratio = None
            return True
        try:
            w, h = float(self.w.text()), float(self.h.text())
            if min(w, h) <= 0:
                raise ValueError
            r = w/h
            if not .05 <= r <= 20:
                raise ValueError
        except (ValueError, ZeroDivisionError):
            return False
        c = self.canvas
        if c.ratio != r:
            f = reference_frame if reference_frame is not None else c.frame
            h = max(48, 48/r, min(f.width/r, f.height))
            c.frame = centered(f, center(f), round(h*r), round(h))
            c.ratio = r
            if c.box.width() > c.width()-40 or c.box.height() > c.height()-40:
                c.fit()
            c.update()
        return True

    def swap(self):
        self.custom()
        c = self.canvas
        if not self.constrain():
            self.message("Enter two positive ratio values or click Clear.")
            return
        f = c.frame
        w, h = self.w.text() or str(f.width), self.h.text() or str(f.height)
        self.w.setText(h)
        self.h.setText(w)
        c.ratio = float(h)/float(w)
        c.frame = centered(f, center(f), f.height, f.width)
        c.fit()

    def clear(self):
        self.custom()
        self.w.clear()
        self.h.clear()
        self.canvas.ratio = None
        self._more_popup.hide()
        self.canvas.setFocus()

    def straighten(self):
        self.edit_again()
        self._more_popup.hide()
        self.canvas.straighten = self.level.isChecked()
        self.canvas.refresh_cursor()
        self.canvas.setFocus()

    def overlay(self, text):
        self.edit_again()
        self.canvas.guide = text
        self.canvas.update()

    def shade(self, checked):
        self.edit_again()
        self.canvas.shield = checked
        self.canvas.update()

    def reset(self):
        self.clear()
        c = self.canvas
        f = c.frame
        c.frame = Frame(0, 0, f.source_width, f.source_height, f.source_width, f.source_height)
        c.straighten = False
        self.level.setChecked(False)
        c.unsetCursor()
        self.error.hide()
        c.fit()

    def settings(self):
        f = self.canvas.frame
        if f.identity:
            return {}
        return dict(left=-f.x, top=-f.y, right=f.x+f.width-f.source_width,
                    bottom=f.y+f.height-f.source_height, angle=f.angle,
                    extension_version=CURRENT_EXTENSION_VERSION)

    def keyPressEvent(self, event):
        typing = isinstance(self.focusWidget(), QLineEdit)
        action = route(event_key(event), "text" if typing else "Crop", self.shortcut_bindings())
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
        elif action in {"crop", "cancel_strokes"}:
            if not event.isAutoRepeat():
                self.reject()
        elif action in CROP_EXIT_ACTIONS and not QApplication.activePopupWidget():
            if not event.isAutoRepeat() and not self.canvas.drag:
                self.finish_edit(action)
        elif action in {"preferences", "help"}:
            if not event.isAutoRepeat():
                self.preferences_requested.emit()
        elif action == "fullscreen":
            if not event.isAutoRepeat():
                self.showNormal() if self.isFullScreen() else self.showFullScreen()
        elif action == "undo" and self.canvas.result is not None:
            self.undo_requested.emit()
            self.reject()
        elif self.canvas.busy:
            event.accept()
        elif event.key() in (Qt.Key.Key_Enter, Qt.Key.Key_Return) or action == "apply_strokes":
            if not event.isAutoRepeat():
                self.finish_edit()
        else:
            super().keyPressEvent(event)

    def accept(self):
        self.exit_action = None
        self._apply(close_after_apply=False)

    def finish_edit(self, exit_action=None):
        if self.canvas.busy:
            if exit_action:
                self.exit_action = exit_action
        else:
            self.exit_action = None
            self._apply(close_after_apply=True, exit_action=exit_action)

    def _apply(self, *, close_after_apply, exit_action=None):
        c = self.canvas
        if c.busy or c.drag:
            return
        try:
            if not self.constrain():
                raise ValueError("Enter two positive ratio values or click Clear.")
            Frame.from_settings(self.settings(), (c.frame.source_height, c.frame.source_width))
        except ValueError as error:
            self.message(str(error))
            return
        self.exit_action = exit_action
        if self.commit and (c.frame != self.initial or close_after_apply and not c.frame.identity):
            self.close_after_apply = close_after_apply
            self.commit()
        else:
            super().accept()
