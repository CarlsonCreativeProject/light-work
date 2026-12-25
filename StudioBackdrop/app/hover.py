"""Rounded hover hints for the Lightwork workspace."""

from math import ceil

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QRectF, QTimer, Qt
from PySide6.QtGui import (
    QAbstractTextDocumentLayout, QColor, QFont, QFontMetrics, QGuiApplication, QKeySequence, QPainter,
    QPalette, QTextDocument, QTextOption,
)
from PySide6.QtWidgets import QAbstractButton, QAbstractItemView, QApplication, QComboBox, QMenu, QWidget
from shiboken6 import isValid

from .theme import theme_for, uses_workspace_theme


_SHADOW = 5
_PAD_X = 10
_PAD_Y = 7
_MAX_WIDTH = 360
_KEY_GAP = 7


def _document(text, font, width):
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setDefaultFont(font)
    option = doc.defaultTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    doc.setDefaultTextOption(option)
    doc.setPlainText(text)
    doc.setTextWidth(min(ceil(doc.idealWidth()), width))
    return doc


def _position(anchor, size, screen):
    x = anchor.x() + 10
    y = anchor.y() + 18
    if y + size.height() > screen.bottom() + 1:
        y = anchor.y() - size.height() - 7
    return QPoint(
        max(screen.left(), min(x, screen.right() + 1 - size.width())),
        max(screen.top(), min(y, screen.bottom() + 1 - size.height())),
    )


class _HoverPopup(QWidget):
    def __init__(self, parent):
        flags = (
            Qt.WindowType.ToolTip | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint
        )
        super().__init__(parent, flags)
        self.setObjectName("workspaceHover")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def set_content(self, text, theme, available, *, allow_shortcut):
        self._theme = theme
        self.setAccessibleName(text)
        font = QApplication.font()
        font.setPixelSize(13)
        self._key_font = QFont(font)
        self._key_font.setPixelSize(11)
        self._key_font.setWeight(QFont.Weight.Medium)

        name, _, key = text.rpartition(" · ")
        width = max(1, min(available.width(), _MAX_WIDTH) - 2 * (_SHADOW + _PAD_X))
        key_width = QFontMetrics(self._key_font).horizontalAdvance(key) + 10
        self._key = ""
        if allow_shortcut and name and "\n" not in text and 0 < len(key) <= 16 and key_width + _KEY_GAP < width / 2:
            shortcut = QKeySequence.fromString(key, QKeySequence.SequenceFormat.NativeText)
            if shortcut.count() == 1 and shortcut[0].key() != Qt.Key.Key_unknown:
                self._key = key
        self._key_width = key_width if self._key else 0
        key_space = self._key_width + _KEY_GAP if self._key else 0
        self._heading = _document(name if self._key else text, font, width - key_space)
        self._heading_height = max(self._heading.size().height(), 17 if self._key else 0)
        self.resize(
            min(available.width(), ceil(self._heading.textWidth() + key_space) + 2 * (_SHADOW + _PAD_X)),
            min(available.height(), ceil(self._heading_height) + 2 * (_SHADOW + _PAD_Y)),
        )

    def paintEvent(self, event):
        theme = self._theme
        frame = QRectF(self.rect()).adjusted(_SHADOW + .5, _SHADOW + .5, -_SHADOW - .5, -_SHADOW - .5)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            for spread, opacity in ((4, 10), (3, 15), (2, 20), (1, 25)):
                painter.setBrush(QColor(0, 0, 0, opacity))
                shadow = frame.adjusted(-spread, -spread, spread, spread).translated(0, 1)
                painter.drawRoundedRect(shadow, 8 + spread, 8 + spread)
            painter.setBrush(QColor(theme.panel))
            painter.setPen(QColor(theme.border))
            painter.drawRoundedRect(frame, 8, 8)

            painter.setClipRect(frame.adjusted(_PAD_X - .5, _PAD_Y - .5, -_PAD_X + .5, -_PAD_Y + .5))
            painter.translate(_SHADOW + _PAD_X, _SHADOW + _PAD_Y)
            context = QAbstractTextDocumentLayout.PaintContext()
            context.palette.setColor(QPalette.ColorRole.Text, QColor(theme.text))
            painter.save()
            painter.translate(0, (self._heading_height - self._heading.size().height()) / 2)
            self._heading.documentLayout().draw(painter, context)
            painter.restore()

            if self._key:
                key_rect = QRectF(self._heading.textWidth() + _KEY_GAP + .5, .5, self._key_width - 1, 16)
                painter.setBrush(QColor(theme.inset))
                painter.setPen(QColor(theme.border))
                painter.drawRoundedRect(key_rect, 4, 4)
                painter.setPen(QColor(theme.text))
                painter.setFont(self._key_font)
                painter.drawText(key_rect, Qt.AlignmentFlag.AlignCenter, self._key)


def _hint_at(widget, pos):
    if isinstance(widget, QMenu) and widget.toolTipsVisible():
        action = widget.actionAt(pos)
        if action is not None and action.toolTip():
            return action.toolTip(), widget.actionGeometry(action)
    view = widget.parentWidget()
    if isinstance(view, QAbstractItemView) and view.viewport() is widget:
        index = view.indexAt(pos)
        if index.isValid():
            tip = index.data(Qt.ItemDataRole.ToolTipRole)
            if tip:
                return str(tip), view.visualRect(index)
    return widget.toolTip(), widget.rect()


class _HoverController(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.popup = None
        self.owner = None
        self.anchor_rect = QRect()
        self.expiry = QTimer(self, singleShot=True)
        self.expiry.timeout.connect(self.hide)
        app.installEventFilter(self)

    def show(self, owner, anchor, text, anchor_rect, *, allow_shortcut=False):
        if not text:
            self.hide()
            return
        screen = QGuiApplication.screenAt(anchor) or owner.screen()
        available = screen.availableGeometry()
        window = owner.window()
        if self.popup is None or not isValid(self.popup) or self.popup.parentWidget() is not window:
            if self.popup is not None and isValid(self.popup):
                self.popup.hide()
                self.popup.deleteLater()
            self.popup = _HoverPopup(window)
        self.owner = owner
        self.anchor_rect = QRect(owner.mapToGlobal(anchor_rect.topLeft()), anchor_rect.size())
        self.popup.set_content(text, theme_for(owner), available, allow_shortcut=allow_shortcut)
        self.popup.move(_position(anchor, self.popup.size(), available))
        self.popup.show()
        duration = owner.toolTipDuration()
        self.expiry.start(duration if duration >= 0 else 10000 + 40 * max(0, len(text) - 100))

    def hide(self):
        self.expiry.stop()
        self.owner = None
        if self.popup is not None and isValid(self.popup):
            self.popup.hide()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.ToolTip and isinstance(watched, QWidget) and uses_workspace_theme(watched):
            tip, rect = _hint_at(watched, event.pos())
            if tip:
                allow_shortcut = type(watched) is QWidget or isinstance(watched, (QAbstractButton, QComboBox, QMenu))
                if isinstance(watched.parentWidget(), QAbstractItemView):
                    allow_shortcut = False
                self.show(watched, event.globalPos(), tip, rect, allow_shortcut=allow_shortcut)
                return True
            self.hide()
        elif self.owner is not None:
            if kind in (
                QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonDblClick,
                QEvent.Type.KeyPress, QEvent.Type.ShortcutOverride, QEvent.Type.Wheel, QEvent.Type.WindowDeactivate,
                QEvent.Type.ApplicationDeactivate,
            ):
                self.hide()
            elif kind in (QEvent.Type.MouseMove, QEvent.Type.HoverMove):
                if not self.anchor_rect.contains(event.globalPosition().toPoint()):
                    self.hide()
            elif kind in (QEvent.Type.Leave, QEvent.Type.Hide, QEvent.Type.Move, QEvent.Type.ToolTipChange):
                if isValid(self.owner) and watched in (self.owner, self.owner.window()):
                    self.hide()
        return False


def install_hover():
    app = QApplication.instance()
    if not hasattr(app, "_workspace_hover"):
        app._workspace_hover = _HoverController(app)
    return app._workspace_hover


def show_hover(owner, anchor, text):
    """Show the same hover panel when a control opens its help explicitly."""
    install_hover().show(owner, anchor, text, owner.rect())
