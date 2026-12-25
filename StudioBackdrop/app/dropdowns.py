"""Common dropdown controls with a menu anchored below the selected value."""

from PySide6.QtCore import QPoint, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox, QListWidget, QListWidgetItem, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from .scrolling import enable_wheel_scrolling
from .theme import theme_for
from .tool_icons import paint_tool_symbol


class _ChoiceRow(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return QSize(super().sizeHint(option, index).width(), max(28, option.fontMetrics.height() + 10))

    def paint(self, painter, option, index):
        self.initStyleOption(option, index)
        view = self.parent()
        theme = theme_for(view)
        row = QRectF(option.rect)
        enabled = bool(index.flags() & Qt.ItemFlag.ItemIsEnabled)
        active_row = view.hover_row if view.hover_row >= 0 else view.currentRow()
        active = enabled and index.row() == active_row
        ink = theme.on_primary if active else theme.text if enabled else theme.disabled_text
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if active:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(theme.primary))
            painter.drawRoundedRect(row.adjusted(0, 1, 0, -1), 5, 5)
        left, center_y = row.left() + 9, row.center().y()
        if not option.icon.isNull():
            option.icon.paint(painter, int(left), round(center_y - 7), 14, 14)
            left += 22
        painter.setPen(QColor(ink))
        label = QRectF(left, row.top(), max(0, row.right() - left - 28), row.height())
        painter.drawText(label, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         option.fontMetrics.elidedText(option.text, Qt.TextElideMode.ElideRight, int(label.width())))
        if index.row() == view.owner.currentIndex():
            paint_tool_symbol(painter, "dropdown_check", QRectF(row.right() - 22, center_y - 8, 16, 16), ink)
        painter.restore()


class _ChoiceList(QListWidget):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.hover_row = -1
        self.setObjectName("dropdownChoices")
        self.setAccessibleName(owner.accessibleName() or "Options")
        self.setItemDelegate(_ChoiceRow(self))
        self.setMouseTracking(True)
        enable_wheel_scrolling(self)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setUniformItemSizes(True)
        self.itemClicked.connect(self._activate)

    def _activate(self, item):
        if item is not None and item.flags() & Qt.ItemFlag.ItemIsEnabled:
            self.owner.choose(self.row(item))

    def keyPressEvent(self, event):
        self.hover_row = -1
        self.viewport().update()
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._activate(self.currentItem())
        elif key in (Qt.Key.Key_Escape, Qt.Key.Key_Tab, Qt.Key.Key_Backtab):
            anchor = self.window().anchor
            self.owner.hidePopup()
            anchor.setFocus()
            if key != Qt.Key.Key_Escape:
                anchor.focusNextPrevChild(key == Qt.Key.Key_Tab)
        else:
            super().keyPressEvent(event)

    def mouseMoveEvent(self, event):
        self.hover_row = self.indexAt(event.position().toPoint()).row()
        self.viewport().update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        self.hover_row = -1
        self.viewport().update()
        super().leaveEvent(event)


class _ChoicePopup(QWidget):
    def __init__(self, owner, anchor):
        super().__init__(owner, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.anchor = anchor
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.choices = _ChoiceList(owner)
        self.choices.setFont(owner.font())
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.choices)

    def paintEvent(self, event):
        theme = theme_for(self)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QColor(theme.panel))
            painter.setPen(QColor(theme.border))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 8, 8)

    def hideEvent(self, event):
        owner = self.parentWidget()
        if owner is not None and owner._choices_popup is self:
            owner._choices_popup = None
            QComboBox.hidePopup(owner)
        self.deleteLater()
        super().hideEvent(event)


class AnchoredComboBox(QComboBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._choices_popup = None

    def paintEvent(self, event):
        super().paintEvent(event)
        theme = theme_for(self)
        with QPainter(self) as painter:
            ink = theme.icon if self.isEnabled() else theme.disabled_text
            bounds = QRectF(self.width() - 23, self.height() / 2 - 10, 20, 20)
            paint_tool_symbol(painter, "dropdown_chevron", bounds, ink)

    def showPopup(self):
        self.show_below(self)

    def show_below(self, anchor):
        if self._choices_popup is not None or not self.count() or not anchor.isEnabled():
            return
        popup = self._choices_popup = _ChoicePopup(self, anchor)
        choices = popup.choices
        metrics = self.fontMetrics()
        width = max(126, anchor.width())
        for i in range(self.count()):
            icon, text = self.itemIcon(i), self.itemText(i)
            entry = QListWidgetItem(icon, text, choices)
            tooltip = self.itemData(i, Qt.ItemDataRole.ToolTipRole)
            if tooltip:
                entry.setToolTip(tooltip)
            entry.setFlags(self.model().flags(self.model().index(i, self.modelColumn(), self.rootModelIndex())))
            width = max(width, metrics.horizontalAdvance(text) + (72 if not icon.isNull() else 50))
        choices.setCurrentRow(self.currentIndex())
        origin = anchor.mapToGlobal(QPoint(0, anchor.height() + 3))
        screen = anchor.screen().availableGeometry()
        width = min(width, screen.width())
        height = min(choices.sizeHintForRow(0) * self.count() + 12, max(32, screen.bottom() + 1 - origin.y()))
        x = min(max(origin.x(), screen.left()), screen.right() + 1 - width)
        y = min(origin.y(), screen.bottom() + 1 - height)
        popup.setGeometry(x, y, width, height)
        popup.show()
        choices.scrollToItem(choices.currentItem())
        choices.setFocus(Qt.FocusReason.PopupFocusReason)

    def hidePopup(self):
        if self._choices_popup is not None:
            self._choices_popup.close()
        super().hidePopup()

    def choose(self, index):
        if 0 <= index < self.count():
            anchor = self._choices_popup.anchor if self._choices_popup is not None else None
            self.hidePopup()
            if anchor is not None and anchor.isVisible():
                anchor.setFocus()
            self.setCurrentIndex(index)
            self.activated.emit(index)
            self.textActivated.emit(self.itemText(index))
