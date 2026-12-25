"""Shared appearance for the Lightwork workspace."""

from dataclasses import asdict, dataclass
from string import Template

from PySide6.QtCore import QAbstractAnimation, QEasingCurve, QEvent, QPointF, QRect, QRectF, QSize, Qt, QVariantAnimation, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPalette, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QHBoxLayout, QMainWindow, QPushButton, QSizePolicy, QStyle,
    QStyleOptionButton, QWidget,
)

from .motion import reduce_motion_enabled


_CONTROL_STYLE = """
QLabel, QCheckBox, QRadioButton { color: $text; background: transparent; }
QLabel[heading="true"] { font-weight: 600; }
QLabel#muted, QLabel[muted="true"] { color: $text_muted; }
QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled { color: $disabled_text; }

QToolButton, QPushButton, QComboBox {
    color: $text; background: $control; border: 1px solid $border;
    border-radius: 6px; min-height: 16px; padding: 5px 8px;
}
QToolButton:hover, QPushButton:hover, QComboBox:hover { background: $hover; }
QToolButton:pressed, QPushButton:pressed { background: $checked; }
QToolButton:checked, QPushButton:checked { background: $selection; border-color: $focus; }

QComboBox { padding-right: 21px; }
QComboBox::drop-down {
    subcontrol-origin: padding; subcontrol-position: right center;
    width: 18px; height: 18px; margin-right: 1px; border: 0; background: transparent;
}
QComboBox::down-arrow { image: none; width: 0; height: 0; }
QAbstractSpinBox, QLineEdit, QTextEdit, QPlainTextEdit, QTableWidget {
    color: $text; background: $field; border: 1px solid $border;
    border-radius: 6px; padding: 3px 6px;
    selection-background-color: $selection; selection-color: $text;
}
QListWidget#dropdownChoices { background: transparent; border: 0; padding: 0; outline: 0; }
QToolButton:focus, QPushButton:focus, QComboBox:focus, QAbstractSpinBox:focus,
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QTableWidget:focus {
    border-color: $focus;
}
QToolButton:disabled, QPushButton:disabled, QComboBox:disabled,
QAbstractSpinBox:disabled, QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled {
    color: $disabled_text; background: $disabled_fill; border-color: $separator;
}

QToolButton[primary="true"], QPushButton[primary="true"], QPushButton#prefDone {
    background: $primary; color: $on_primary; border: 2px solid $primary;
    font-weight: 600; padding: 4px 7px;
}
QToolButton[primary="true"]:hover, QPushButton[primary="true"]:hover,
QPushButton#prefDone:hover { background: $primary_hover; border-color: $primary_hover; }
QToolButton[primary="true"]:focus, QPushButton[primary="true"]:focus,
QPushButton#prefDone:focus { border-color: $on_primary; }
QToolButton[primary="true"]:disabled, QPushButton[primary="true"]:disabled,
QPushButton#prefDone:disabled { background: $disabled_fill; border-color: $separator; color: $disabled_text; }

QCheckBox { spacing: 6px; }
QCheckBox::indicator {
    width: 13px; height: 13px; border: 1px solid $indicator_border;
    border-radius: 3px; background: $field;
}
QCheckBox::indicator:checked:enabled, QCheckBox::indicator:indeterminate:enabled {
    border-color: $focus; background: $focus;
}
QCheckBox:focus, QRadioButton:focus { color: $focus; }
QCheckBox::indicator:focus { border-color: $focus; }
QCheckBox::indicator:disabled { border-color: $border; background: $disabled_fill; }

QSlider::groove:horizontal { height: 3px; background: $indicator_border; border-radius: 1px; }
QSlider::handle:horizontal {
    width: 10px; margin: -5px 0; border: 1px solid $text;
    border-radius: 6px; background: $text;
}
QSlider::handle:horizontal:focus { border-color: $focus; background: $focus; }
QSlider::handle:horizontal:disabled { border-color: $disabled_text; background: $disabled_text; }

QScrollBar { background: $inset; margin: 0; }
QScrollBar:vertical { width: 9px; }
QScrollBar:horizontal { height: 9px; }
QScrollBar::handle { background: $scroll; border: 1px solid $inset; border-radius: 3px; }
QScrollBar::handle:vertical { min-height: 22px; }
QScrollBar::handle:horizontal { min-width: 22px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QHeaderView::section { background: $control; color: $text_muted; padding: 5px; border: 0; }
QMenu { background: $panel; color: $text; border: 1px solid $border; padding: 4px; }
QMenu::item { padding: 4px 20px 4px 24px; border-radius: 4px; }
QMenu::item:selected { background: $selection; color: $text; }
QMenu::item:disabled { color: $disabled_text; }
QMenu::separator { height: 1px; margin: 4px; background: $separator; }
"""

_SEGMENT_STYLE = """
QWidget#viewSegment { background: $inset; border: 1px solid $separator; border-radius: 7px; }
QWidget#viewSegment QToolButton, QWidget#viewSegment QPushButton {
    background: transparent; border-color: transparent;
}
QWidget#viewSegment QToolButton:hover, QWidget#viewSegment QPushButton:hover { background: $hover; }
QWidget#viewSegment QToolButton:checked, QWidget#viewSegment QPushButton:checked {
    background: $checked; border-color: $separator;
}
QWidget#viewSegment QToolButton:focus, QWidget#viewSegment QPushButton:focus { border-color: $focus; }
QWidget#appearanceSegment QPushButton {
    background: transparent; border-color: transparent; min-width: 75px;
}
QWidget#appearanceSegment QPushButton:checked { font-weight: 600; }
QWidget#appearanceSegment QPushButton:hover { border-color: $separator; }
QWidget#appearanceSegment QPushButton:focus { border-color: $focus; }
"""

_WORKSPACE_STYLE = Template(_CONTROL_STYLE + _SEGMENT_STYLE + """
QMainWindow, QWidget#detail, QStatusBar { background: $window; color: $text; }
QDialog { background: $panel; color: $text; }
QWidget#dialogHeader { border-bottom: 1px solid $separator; }
QWidget#dialogFooter { border-top: 1px solid $separator; }
QWidget#dialogFooter QDialogButtonBox { button-layout: 1; }
QLabel#dialogTitle { font-size: 16px; font-weight: 600; }
QWidget#workspaceHeader { background: $window; border-bottom: 1px solid $separator; }
QWidget#workspaceFooter { background: $window; border-top: 1px solid $separator; }
QLabel#footerText { color: $text_muted; font-size: 12px; }
QWidget#reviewBadge[reviewState="review"] { background: $approval_review; border-radius: 5px; }
QWidget#reviewBadge[reviewState="approved"] { background: $approval_approved; border-radius: 5px; }
QLabel#reviewState { color: $text_muted; font-size: 12px; }
QWidget#reviewBadge[reviewState="review"] QLabel#reviewState { color: $review; font-weight: 600; }
QWidget#reviewBadge[reviewState="approved"] QLabel#reviewState { color: $success; font-weight: 600; }
QListWidget { background: $window; border: 0; padding: 6px; }
QWidget#toolRail { background: $panel; border-right: 1px solid $separator; }
QScrollArea#toolOptions, QWidget#toolOptions {
    background: $panel; border: 0; border-bottom: 1px solid $separator;
}
QWidget#optionContents { background: $panel; }
QWidget#optionContents QLabel, QWidget#optionContents QCheckBox,
QWidget#toolOptions QLabel, QWidget#toolOptions QCheckBox { font-size: 12px; }
QWidget#optionContents QAbstractSpinBox:enabled, QWidget#optionContents QComboBox:enabled,
QWidget#toolOptions QAbstractSpinBox:enabled, QWidget#toolOptions QComboBox:enabled {
    background: $inset; min-height: 17px; padding-top: 3px; padding-bottom: 3px;
}
QWidget#optionContents QLabel[heading="true"], QWidget#toolOptions QLabel[heading="true"],
QLabel#photoName { font-size: 13px; font-weight: 600; }
QFrame#viewDivider { background: $separator; border: 0; }

QToolButton[quiet="true"], QToolButton[contextIcon="true"], QToolButton[workspaceView="true"],
QPushButton[photoControl="true"], QToolButton[photoControl="true"], QWidget#toolRail QToolButton {
    background: transparent; border-color: transparent;
}
QToolButton[quiet="true"]:hover, QToolButton[contextIcon="true"]:hover, QToolButton[workspaceView="true"]:hover,
QPushButton[photoControl="true"]:hover, QToolButton[photoControl="true"]:hover,
QWidget#toolRail QToolButton:hover {
    background: $hover;
}
QToolButton[contextIcon="true"]:checked, QToolButton[workspaceView="true"]:checked,
QPushButton[photoControl="true"]:checked, QToolButton[photoControl="true"]:checked {
    background: $checked; border-color: $separator;
}
QToolButton[quiet="true"]:focus, QToolButton[contextIcon="true"]:focus, QToolButton[workspaceView="true"]:focus,
QPushButton[photoControl="true"]:focus, QToolButton[photoControl="true"]:focus,
QWidget#toolRail QToolButton:focus { border-color: $focus; }
QWidget#toolRail QToolButton, QToolButton[contextIcon="true"] { padding: 0; }
QWidget#toolRail QToolButton:checked { background: $selection; border-color: $focus; }
QFrame#retouchPopup { background: $panel; border: 1px solid $border; border-radius: 8px; }

QStatusBar { border-top: 1px solid $separator; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: $text_muted; font-size: 12px; }
QTabWidget::pane { background: $panel; border: 1px solid $separator; }
QTabWidget#surfaceTabs::pane { border: 0; }
QTabWidget#surfaceTabs::tab-bar { left: 16px; }
QTabBar::tab {
    background: $inset; color: $text; border: 1px solid $separator;
    border-radius: 6px; min-height: 24px; padding: 0 9px; margin-right: 3px;
}
QTabBar::tab:hover { background: $hover; }
QTabBar::tab:selected { background: $checked; border-color: $border; }
QTabBar::tab:selected:focus { border-color: $focus; }
QMenuBar { background: $window; color: $text; }
QMenuBar::item:selected { background: $selection; }
""")

_PREFERENCES_STYLE = Template(_CONTROL_STYLE + _SEGMENT_STYLE + """
QDialog, QWidget#prefMain, QStackedWidget { background: $panel; color: $text; }
QWidget#prefNav { background: $inset; border-right: 1px solid $separator; }
QWidget#prefHeader { background: $panel; border-bottom: 1px solid $separator; }
QWidget#prefFooter { background: $panel; border-top: 1px solid $separator; }
QWidget#prefGroup { background: $panel; }
QLabel[prefNote="true"] { color: $text_muted; font-size: 12px; }
QLabel#shortcutError { color: $error; }
QLabel#prefTitle, QLabel#prefHeaderTitle, QLabel#dialogTitle { font-size: 16px; font-weight: 600; }
QLabel#prefGroupTitle, QLabel#prefDestinationTitle { font-weight: 600; }
QFrame#prefRowRule { background: $separator; border: 0; }
QWidget#prefDestination { border-bottom: 1px solid $separator; }
QKeySequenceEdit QLineEdit { min-height: 20px; }
QPushButton#prefNavButton {
    text-align: left; min-height: 18px; border-color: transparent;
    background: transparent; color: $text;
}
QPushButton#prefNavButton:hover { background: $hover; }
QPushButton#prefNavButton:checked { background: $checked; color: $text; font-weight: 600; }
QPushButton#prefNavButton:focus { border-color: $indicator_border; }
QPushButton#prefNavButton:checked:focus { border-color: transparent; }
QPushButton#prefDone { padding-left: 18px; padding-right: 18px; }
QPushButton#prefClose { width: 28px; height: 28px; padding: 0; border-color: transparent; background: transparent; }
QPushButton#prefClose:hover { background: $hover; }
QPushButton#prefClose:focus { border-color: $focus; }
QLineEdit#prefSearch { background: $inset; min-height: 20px; }
QSpinBox#prefNumber { min-height: 24px; padding-right: 25px; }
QSpinBox#prefNumber::up-button, QSpinBox#prefNumber::down-button {
    subcontrol-origin: padding; width: 23px; margin-right: 2px; border: 0; background: transparent;
}
QSpinBox#prefNumber::up-arrow, QSpinBox#prefNumber::down-arrow { image: none; width: 0; height: 0; }
QTableWidget#prefScratchDisks {
    border-radius: 9px; padding: 6px; outline: 0;
    gridline-color: transparent; selection-background-color: transparent; selection-color: $text;
}
QTableWidget#prefScratchDisks::item { padding: 4px 5px; outline: 0; }
QTableWidget#prefScratchDisks::item:selected { background: transparent; }
QTableWidget#prefScratchDisks QHeaderView { background: $field; }
QTableWidget#prefScratchDisks QHeaderView::section:first { border-top-left-radius: 5px; }
QTableWidget#prefScratchDisks QHeaderView::section:last { border-top-right-radius: 5px; }
QListWidget#prefSearchResults {
    color: $text; background: $field; border: 1px solid $separator; border-radius: 6px;
    selection-background-color: $selection; selection-color: $text;
}
QListWidget#prefSearchResults:focus { border-color: $focus; }
QListWidget#prefSearchResults::item { padding: 6px; }
QDialogButtonBox#prefExportButtons { button-layout: 1; }
QScrollArea { background: transparent; border: 0; }
""")

_CROP_STYLE = Template(_CONTROL_STYLE + """
QDialog, QWidget#cropBar { background: $panel; }
QWidget#cropBar { border-bottom: 1px solid $separator; }
QWidget#cropBar QLabel { font-size: 12px; }
QPushButton, QLineEdit { padding: 0 4px; }
QComboBox { padding: 0 3px 0 6px; }
QPushButton[iconOnly="true"] { background: transparent; border-color: transparent; padding: 0; }
QPushButton[iconOnly="true"]:hover { background: $hover; }
QPushButton[iconOnly="true"]:checked { background: $checked; border-color: $separator; }
QPushButton[iconOnly="true"]:focus { border-color: $focus; }
QPushButton#level:checked { background: $selection; border-color: $focus; }
QPushButton[iconOnly="true"][primary="true"] {
    background: $primary; color: $on_primary; border-color: $primary; padding: 0;
}
QPushButton[iconOnly="true"][primary="true"]:hover { background: $primary_hover; border-color: $primary_hover; }
QPushButton[iconOnly="true"][primary="true"]:focus { border-color: $on_primary; }
QPushButton[iconOnly="true"][primary="true"]:disabled {
    background: $disabled_fill; border-color: $separator; color: $disabled_text;
}
QFrame#divider { background: $separator; }
QLabel#fill { color: $text_muted; padding: 0 5px; }
QLabel#feedback { color: $text; background: $inset; border-radius: 6px; padding: 6px; }
""")


@dataclass(frozen=True)
class Theme:
    window: str
    panel: str
    inset: str
    field: str
    control: str
    hover: str
    checked: str
    border: str
    separator: str
    indicator_border: str
    scroll: str
    card: str
    preview: str
    preview_sample: str
    text: str
    text_muted: str
    disabled_text: str
    disabled_fill: str
    icon: str
    focus: str
    primary: str
    primary_hover: str
    progress_track: str
    progress_fill: str
    switch_on: str
    selection: str
    review: str
    success: str
    error: str
    checkbox_ink: str
    approval_review: str
    approval_approved: str
    approval_approved_hover: str
    on_primary: str = "#ffffff"


DARK = Theme(
    window="#393939", panel="#454545", inset="#353535", field="#353535",
    control="#505050", hover="#595959", checked="#555555", border="#666666",
    separator="#575757", indicator_border="#929292", scroll="#828282",
    card="#454545", preview="#2c2c2c", preview_sample="#595959",
    text="#f5f5f5", text_muted="#cccccc", disabled_text="#999999", disabled_fill="#454545",
    icon="#f5f5f5", focus="#91caff", primary="#0965c5", primary_hover="#0757ad",
    progress_track="#585858", progress_fill="#70b6ff", switch_on="#3991e8",
    selection="#304c65", review="#ebce8c", success="#b8dfac", error="#f69191",
    checkbox_ink="#282828", approval_review="#554a36",
    approval_approved="#3d5140", approval_approved_hover="#455b48",
)
LIGHT = Theme(
    window="#ededed", panel="#fafafa", inset="#e7e7e7", field="#ffffff",
    control="#ffffff", hover="#e4e4e4", checked="#ffffff", border="#b9b9b9",
    separator="#d6d6d6", indicator_border="#767676", scroll="#828282",
    card="#fafafa", preview="#2c2c2c", preview_sample="#bcbcbc",
    text="#232323", text_muted="#555555", disabled_text="#686868", disabled_fill="#e7e7e7",
    icon="#232323", focus="#075faa", primary="#0965c5", primary_hover="#0757ad",
    progress_track="#cecece", progress_fill="#0965c5", switch_on="#0965c5",
    selection="#e4effa", review="#674900", success="#285c32", error="#a22424",
    checkbox_ink="#ffffff", approval_review="#f3ecd9",
    approval_approved="#e6f0e2", approval_approved_hover="#dbead5",
)

_LIGHT_MODE = "studioLightMode"
_DIALOG_STYLE = "studioDialogStyle"
_STYLES = {"workspace": _WORKSPACE_STYLE, "preferences": _PREFERENCES_STYLE, "crop": _CROP_STYLE}


def uses_workspace_theme(widget):
    while widget is not None:
        if widget.property(_LIGHT_MODE) is not None or widget.property(_DIALOG_STYLE) is not None:
            return True
        widget = widget.parentWidget()
    return False


def segmented_control():
    segment = QWidget(objectName="viewSegment")
    layout = QHBoxLayout(segment)
    layout.setContentsMargins(3, 3, 3, 3)
    layout.setSpacing(2)
    return segment, layout


def theme_for(widget):
    """Look up the workspace appearance, even across child window boundaries."""
    while widget is not None:
        light_mode = widget.property(_LIGHT_MODE)
        if light_mode is not None:
            return LIGHT if light_mode else DARK
        widget = widget.parentWidget()
    return DARK


class AppearanceSelector(QWidget):
    """A two-choice control with one moving selection highlight."""

    changed = Signal(bool)

    def __init__(self, light_mode):
        super().__init__(objectName="appearanceSegment")
        self.setAccessibleName("Appearance")
        self.buttons = QPushButton("Dark Mode"), QPushButton("Light Mode")
        self._position = float(light_mode)
        self._motion = QVariantAnimation(self, duration=175, easingCurve=QEasingCurve.Type.OutCubic)
        self._motion.valueChanged.connect(self._move_highlight)
        row = QHBoxLayout(self)
        row.setContentsMargins(3, 3, 3, 3)
        row.setSpacing(0)
        group = QButtonGroup(self)
        for index, button in enumerate(self.buttons):
            button.setCheckable(True)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            group.addButton(button, index)
            row.addWidget(button, 1)
        self.buttons[int(light_mode)].setChecked(True)
        group.idToggled.connect(self._selection_changed)

    def _selection_changed(self, index, checked):
        if not checked:
            return
        self._motion.stop()
        if self.isVisible() and not reduce_motion_enabled():
            self._motion.setStartValue(self._position)
            self._motion.setEndValue(float(index))
            self._motion.start()
        else:
            self._move_highlight(float(index))
        self.changed.emit(bool(index))

    def _move_highlight(self, position):
        self._position = position
        self.update()

    def paintEvent(self, event):
        theme = theme_for(self)
        dark, light = (QRectF(button.geometry()) for button in self.buttons)
        highlight = QRectF(
            dark.x() + (light.x() - dark.x()) * self._position, dark.y(),
            dark.width() + (light.width() - dark.width()) * self._position, dark.height(),
        ).adjusted(.5, .5, -.5, -.5)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QColor(theme.separator))
            painter.setBrush(QColor(theme.inset))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(.5, .5, -.5, -.5), 8, 8)
            painter.setBrush(QColor(theme.checked))
            painter.drawRoundedRect(highlight, 5, 5)


class ThemeCheckBox(QCheckBox):
    """Keep a visible tick when the Qt stylesheet supplies the indicator fill."""

    def paintEvent(self, event):
        from .tool_icons import paint_tool_symbol

        super().paintEvent(event)
        state = self.checkState()
        if state == Qt.CheckState.Unchecked:
            return
        option = QStyleOptionButton()
        self.initStyleOption(option)
        indicator = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxIndicator, option, self)
        theme = theme_for(self)
        ink = theme.checkbox_ink if self.isEnabled() else theme.disabled_text
        symbol = "checkbox_mixed" if state == Qt.CheckState.PartiallyChecked else "checkbox_check"
        # The vector has internal padding. Keep the ink large enough to read at 1×.
        bounds = QRectF(indicator).adjusted(-2.5, -2.5, 2.5, 2.5)
        with QPainter(self) as painter:
            paint_tool_symbol(painter, symbol, bounds, ink)


class ThemeSwitch(QCheckBox):
    """Compact on/off control with Qt's native keyboard and accessibility handling."""

    def __init__(self, title, *, external_label=False):
        super().__init__(title)
        self.setAccessibleName(title)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self._external_label = external_label
        self._keyboard_focus = False
        self._animation = QVariantAnimation(self, duration=150, easingCurve=QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self.update)
        self.toggled.connect(self._animate)

    def sizeHint(self):
        metrics = self.fontMetrics()
        label_width = 0 if self._external_label else 5 + metrics.horizontalAdvance(self.text())
        return QSize(38 + label_width, max(26, metrics.height() + 4))

    def minimumSizeHint(self):
        return self.sizeHint()

    def hitButton(self, position):
        return self.rect().contains(position)

    def _animate(self, checked):
        running = self._animation.state() == QAbstractAnimation.State.Running
        before = self._animation.currentValue() if running else float(not checked)
        self._animation.stop()
        if self.isVisible() and self.isEnabled() and not reduce_motion_enabled():
            self._animation.setStartValue(before)
            self._animation.setEndValue(float(checked))
            self._animation.start()
        self.update()

    def event(self, event):
        if event.type() in (QEvent.Type.HoverEnter, QEvent.Type.HoverLeave):
            self.update()
        return super().event(event)

    def focusInEvent(self, event):
        self._keyboard_focus = event.reason() in (
            Qt.FocusReason.TabFocusReason, Qt.FocusReason.BacktabFocusReason,
            Qt.FocusReason.ShortcutFocusReason,
        )
        super().focusInEvent(event)

    def mousePressEvent(self, event):
        self._keyboard_focus = False
        super().mousePressEvent(event)
        self.update()

    def paintEvent(self, event):
        theme = theme_for(self)
        enabled = self.isEnabled()
        rtl = self.layoutDirection() == Qt.LayoutDirection.RightToLeft
        running = self._animation.state() == QAbstractAnimation.State.Running
        progress = self._animation.currentValue() if running and enabled else float(self.isChecked())
        logical_track = QRect(4, (self.height() - 16) // 2, 30, 16)
        track = QRectF(QStyle.visualRect(self.layoutDirection(), self.rect(), logical_track))
        off = QColor(theme.hover if self.underMouse() else theme.border)
        on = QColor(theme.switch_on)
        fill = QColor.fromRgbF(*(a + (b - a) * progress for a, b in zip(off.getRgbF(), on.getRgbF())))
        ring = QColor(theme.indicator_border if enabled else theme.separator)
        ring.setAlphaF(1.0 - progress if enabled else 1.0)
        thumb = QColor(theme.on_primary if enabled else theme.disabled_text)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(fill if enabled else QColor(theme.disabled_fill))
            painter.setPen(QPen(ring, 1))
            painter.drawRoundedRect(track, 8, 8)
            if self._keyboard_focus and self.hasFocus():
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(theme.text_muted), 1.5))
                painter.drawRoundedRect(track.adjusted(-2, -2, 2, 2), 10, 10)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(thumb.darker(112) if self.isDown() else thumb)
            position = 1.0 - progress if rtl else progress
            center = QPointF(track.left() + 8 + 14 * position, track.center().y())
            painter.drawEllipse(center, 6, 6)
            if not self._external_label:
                label = self.rect().adjusted(41, 0, 0, 0)
                label = QStyle.visualRect(self.layoutDirection(), self.rect(), label)
                painter.setPen(QColor(theme.text if enabled else theme.disabled_text))
                painter.drawText(label, Qt.AlignmentFlag.AlignLeading | Qt.AlignmentFlag.AlignVCenter, self.text())


def _widget_palette(widget, theme):
    # Native widget parts with no explicit stylesheet rule need matching Qt roles.
    palette = QWidget.palette(widget)
    role = QPalette.ColorRole
    group = QPalette.ColorGroup
    for name, value in {
        role.Window: theme.window,
        role.WindowText: theme.text,
        role.Base: theme.field,
        role.AlternateBase: theme.inset,
        role.Text: theme.text,
        role.Button: theme.control,
        role.ButtonText: theme.text,
        role.Highlight: theme.selection,
        role.HighlightedText: theme.text,
        role.ToolTipBase: theme.control,
        role.ToolTipText: theme.text,
        role.PlaceholderText: theme.text_muted,
        role.Link: theme.focus,
        role.Accent: theme.focus,
    }.items():
        palette.setColor(name, QColor(value))
    for name in (role.Text, role.WindowText, role.ButtonText, role.PlaceholderText):
        palette.setColor(group.Disabled, name, QColor(theme.disabled_text))
    widget.setPalette(palette)


def _set_style(widget, theme, style):
    _widget_palette(widget, theme)
    widget.setStyleSheet(_STYLES[style].substitute(asdict(theme)))


def style_dialog(widget, style):
    from .hover import install_hover

    install_hover()
    widget.setProperty(_DIALOG_STYLE, style)
    _set_style(widget, theme_for(widget), style)


def apply_theme(widget, *, light_mode):
    """Update a workspace window, its controls, and any already-open dialogs."""
    from .hover import install_hover
    from .tool_icons import refresh_tool_icons

    install_hover().hide()
    theme = LIGHT if light_mode else DARK
    widget.setProperty(_LIGHT_MODE, light_mode)
    # Cocoa's appearance override is scoped to this application's native windows.
    if isinstance(widget, QMainWindow) and QGuiApplication.platformName() == "cocoa":
        scheme = Qt.ColorScheme.Light if light_mode else Qt.ColorScheme.Dark
        QGuiApplication.styleHints().setColorScheme(scheme)
    _set_style(widget, theme, "workspace")
    for child in widget.findChildren(QWidget):
        style = child.property(_DIALOG_STYLE)
        if style:
            _set_style(child, theme, style)
        elif child.isWindow():
            _widget_palette(child, theme)
    refresh_tool_icons(widget, theme)
