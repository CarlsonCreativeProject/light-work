"""Contextual controls for the shared Retouch toolbar."""

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel,
    QLayout, QSizePolicy, QSpinBox, QStyle, QStyleOptionSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from .dropdowns import AnchoredComboBox
from .numeric import NumericLabel
from .preferences import LASSOS, MAX_BRUSH_SIZE, MAX_SHIFT_SELECTION_FEATHER, TOOLS, WorkspaceSettings
from .theme import ThemeSwitch
from .tool_icons import set_tool_icon

TOOL_MODES = {tool: mode for mode, tools in TOOLS.items() for tool in tools}
TOOL_NAMES = {
    "refine_mask": "Refine Selection Brush",
    "smooth_mask": "Smooth Selection Edge",
    "soften_mask": "Shift Selection Edge",
    "lasso": "Freehand Lasso",
    "polygonal_lasso": "Polygonal Lasso",
    "smooth": "Smooth Background",
    "remove": "Remove Tool",
    "eraser": "Restore Original Pixels",
}
_TOOL_DESCRIPTIONS = {
    "smooth_mask": "Smooth bumps and sharpen fuzzy selection edges",
    "refine_mask": "Repair the subject outline using the photo",
    "soften_mask": "Move the painted subject edge in or out",
    "lasso": "Trace a curved selection by hand",
    "polygonal_lasso": "Draw a straight-sided selection",
    "smooth": "Soften uneven background and shadows",
    "remove": "Rebuild painted areas from nearby detail",
    "eraser": "Paint back the original pixels",
}
SELECTION_OPERATIONS = {
    "replace": "Replace selection", "add": "Add to selection",
    "subtract": "Subtract from selection", "intersect": "Intersect with selection",
}
_OPERATION_HOVERS = {
    "replace": "Use this outline as the entire selection",
    "add": "Include the area inside this outline",
    "subtract": "Remove the outlined area from the selection",
    "intersect": "Keep only the area common to both selections",
}
_NUMERIC_HOVERS = {
    "size": "Brush diameter in pixels",
    "hardness": "Stroke edge falloff",
    "strength": "Contribution of each pass",
    "opacity": "How much original detail a pass restores",
    "flow": "How quickly restoration builds as you paint",
    "feather": "Width of the softened lasso edge",
    "smoothing": "Stabilize the freehand outline",
    "shift_edge": "Positive values move the local edge out. Negative values bring it in.",
}
_TOOL_GAP = 10
_COMPACT_TOOL_GAP = 6
_SELECTION_GAP = 6
_LASSO_GAP = 20
TOOLBAR_HEIGHT = 44


def shortcut_hint(bindings, command, *, separator=", ", words=False, primary=False):
    labels = []
    keys = bindings[command]
    for key in keys[:1] if primary else keys:
        if key in {"Return", "Enter"}:
            label = "Return" if not primary and "Return" in keys else key
        elif words:
            label = QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)
        else:
            label = QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)
        labels.append(label)
    return separator.join(dict.fromkeys(labels))


def shortcut_tooltip(name, key):
    return f"{name} · {key}" if key else name


def action_button(action, parent=None):
    button = QToolButton(parent)
    button.setDefaultAction(action)
    return button


def _divider(width, height):
    divider = QFrame()
    divider.setObjectName("viewDivider")
    divider.setFixedSize(width, height)
    return divider


class _OptionsPopup(QFrame):
    dismissed = Signal()

    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("retouchPopup")
        self.setAttribute(Qt.WidgetAttribute.WA_WindowPropagation)
        self.setLayout(QVBoxLayout())
        self.layout().setContentsMargins(10, 8, 10, 8)
        self.layout().setSpacing(8)

    def open_below(self, button):
        self.adjustSize()
        position = button.mapToGlobal(QPoint(0, button.height() + 3))
        bounds = button.screen().availableGeometry()
        x = max(bounds.left(), min(position.x(), bounds.right() - self.width() + 1))
        y = position.y()
        if y + self.height() > bounds.bottom():
            y = max(bounds.top(), button.mapToGlobal(QPoint()).y() - self.height() - 3)
        self.move(x, y)
        self.show()
        fields = [field for field in self.findChildren(QWidget)
                  if isinstance(field, (QAbstractSpinBox, QCheckBox))]
        if fields:
            fields[0].setFocus(Qt.FocusReason.PopupFocusReason)
        else:
            self.setFocus(Qt.FocusReason.PopupFocusReason)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(event)

    def hideEvent(self, event):
        super().hideEvent(event)
        self.dismissed.emit()


class _ToolbarNumber:
    def event(self, event):
        handled = super().event(event)
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.StyleChange):
            # Qt 6.11 can leave the editor one pixel wide on a styled spin box
            # without buttons. Match the toolbar's border and horizontal padding.
            editor = self.lineEdit()
            if editor.width() <= 1 and self.width() > 14:
                editor.setGeometry(7, editor.y(), self.width() - 14, editor.height())
        return handled


class _ToolbarInteger(_ToolbarNumber, QSpinBox):
    pass


class _ToolbarDecimal(_ToolbarNumber, QDoubleSpinBox):
    pass


class RetouchControls(QWidget):
    tool_leaving = Signal()
    tool_changed = Signal(str, str)
    selection_reactivated = Signal()
    selection_visibility_requested = Signal()
    options_changed = Signal()
    apply_requested = Signal()

    def __init__(self, settings: WorkspaceSettings, *, brush_size_drag=None):
        super().__init__()
        defaults = WorkspaceSettings()
        self.settings = settings
        self._brush_size_drag = brush_size_drag
        self.mode = settings.last_mode if settings.remember_tool else defaults.last_mode
        self._tools = dict(settings.last_tool if settings.remember_tool else defaults.last_tool)
        self._values = settings.tool_options
        self._tool_actions = {}
        self._tool_buttons = {}
        self._options = {}
        self._value_controls = {}
        self._operation_actions = {}
        self._secondary_fields = {}
        self._overflow = ()

        self.rail = QWidget()
        self.rail.setObjectName("toolRail")
        self.rail.setAccessibleName("Retouch tools")
        self.rail.setFixedWidth(46)
        rail = QVBoxLayout(self.rail)
        rail.setContentsMargins(7, 10, 7, 4)
        rail.setSpacing(4)
        group = QActionGroup(self.rail)
        for tool, label in TOOL_NAMES.items():
            if tool == "smooth":
                rail.addWidget(_divider(23, 1), alignment=Qt.AlignmentFlag.AlignHCenter)
            action = QAction(label, group, checkable=True)
            set_tool_icon(self, action, tool)
            action.triggered.connect(lambda checked, key=tool: self.set_tool(key))
            self._tool_buttons[tool] = self.add_rail_action(action)
            self._tool_actions[tool] = action
        rail.addWidget(_divider(23, 1), alignment=Qt.AlignmentFlag.AlignHCenter)
        rail.setAlignment(Qt.AlignmentFlag.AlignTop)

        self.strip = self
        self.setObjectName("toolOptions")
        self.setAccessibleName("Retouch tool options")
        stack = QVBoxLayout(self)
        stack.setContentsMargins(12, 6, 12, 6)
        stack.setSpacing(4)
        stack.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self._row = row = QHBoxLayout()
        row.setSpacing(_TOOL_GAP)
        stack.addLayout(row)

        self._title = QWidget()
        self._title.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        title = QHBoxLayout(self._title)
        title.setContentsMargins(0, 0, 0, 0)
        title.setSpacing(7)
        self._tool_icon = QLabel()
        self._tool_icon.setFixedSize(18, 18)
        title.addWidget(self._tool_icon)
        self._name = QLabel()
        self._name.setProperty("heading", True)
        title.addWidget(self._name)
        self._title_divider = _divider(1, 17)

        self._display_group = QWidget()
        self._display_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        display = QHBoxLayout(self._display_group)
        display.setContentsMargins(0, 0, 0, 0)
        display.setSpacing(_SELECTION_GAP)
        self.selection_display = AnchoredComboBox()
        self.selection_display.setAccessibleName("Selection display")
        self.selection_display.addItems(["Marching Ants", "Red Alpha Mask"])
        self.selection_display.setCurrentIndex(int(settings.red_alpha_mask))
        display.addWidget(self.selection_display)
        self.display_button = self._context_icon("Selection display", "outline")
        self.display_button.clicked.connect(
            lambda: self.selection_display.show_below(self.display_button)
        )
        display.addWidget(self.display_button)
        self.selection_visibility = self._context_icon("Show selection", "eye")
        self.selection_visibility.setCheckable(True)
        self.selection_visibility.clicked.connect(self.selection_visibility_requested)
        display.addWidget(self.selection_visibility)
        self._overlay_key = ""
        self.set_selection_visible(self.mode == "refine")
        self._display_divider = _divider(1, 17)
        self._option_group = QWidget()
        self._option_group.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        options_row = QHBoxLayout(self._option_group)
        options_row.setContentsMargins(0, 0, 0, 0)
        options_row.setSpacing(0)
        for tool in TOOL_NAMES:
            page = self._make_options(tool, defaults.tool_options[tool])
            options_row.addWidget(page)
            self._options[tool] = page

        self.more = self._context_icon("More options", "more")
        self.more.setObjectName("retouchMore")
        self.more.setToolTip("More options")
        self.more.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._more_popup = _OptionsPopup(self)
        self.more.clicked.connect(lambda: self._more_popup.open_below(self.more))
        self._more_popup.dismissed.connect(lambda: self._restore_popup_focus(self.more))

        self.apply_button = QToolButton()
        self.apply_button.setObjectName("retouchApply")
        self.apply_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.apply_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.apply_button.clicked.connect(self.apply_requested)

        self.setFixedHeight(TOOLBAR_HEIGHT)
        for widget in (self._title, self._title_divider, self._display_group,
                       self._display_divider, self._option_group, self.more):
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(self.apply_button)
        self._gesture_enabled = False
        self._draft_pending = False
        self._polygon_pending = False
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.set_shortcut_hints(settings.shortcuts)
        self._sync()

    def _context_icon(self, name, icon):
        button = QToolButton(self)
        button.setProperty("contextIcon", True)
        button.setAccessibleName(name)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setFixedSize(28, 28)
        button.setIconSize(QSize(21, 21))
        set_tool_icon(self, button, icon)
        return button

    def set_history_actions(self, undo, redo):
        previous = None
        for index, (key, action) in enumerate((("undo", undo), ("redo", redo))):
            set_tool_icon(self, action, key)
            button = self.add_rail_action(action, index=index)
            button.setAccessibleDescription(f"{action.text()} a change on this photo")
            if previous is not None:
                QWidget.setTabOrder(previous, button)
            previous = button
        for button in self._tool_buttons.values():
            QWidget.setTabOrder(previous, button)
            previous = button
        self.rail.layout().insertWidget(2, _divider(23, 1), alignment=Qt.AlignmentFlag.AlignHCenter)

    def add_rail_action(self, action, *, index=-1):
        button = action_button(action, self.rail)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setAccessibleName(action.text())
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.setIconSize(QSize(18, 18))
        button.setFixedSize(30, 30)
        self.rail.layout().insertWidget(index, button, alignment=Qt.AlignmentFlag.AlignHCenter)
        return button

    @property
    def tool(self):
        return self._tools[self.mode]

    def tool_values(self):
        values = self._values[self.tool]
        if self.tool == "eraser":
            return dict(size=values["size"], softness=100 - values["hardness"],
                        strength=values["opacity"], flow=values["flow"])
        return dict(values)

    def set_shortcut_hints(self, bindings):
        self._primary_apply_key = shortcut_hint(bindings, "apply_strokes", primary=True)
        self._overlay_key = shortcut_hint(bindings, "overlay", primary=True)
        display_tip = shortcut_tooltip(
            "Selection Display", shortcut_hint(bindings, "selection_display", primary=True)
        )
        for control, description in (
            (self.selection_display, "Show the outline or inspect fractional coverage"),
            (self.display_button, "Choose an outline or red coverage overlay"),
        ):
            control.setToolTip(display_tip)
            control.setAccessibleDescription(description)
        self.set_selection_visible(self.selection_visibility.isChecked())
        for tool, action in self._tool_actions.items():
            if tool in TOOLS["clean"]:
                command = tool + "_brush"
                key_words = shortcut_hint(bindings, command, separator=" or ", words=True)
                help_text = f"{key_words} opens {TOOL_NAMES[tool]}."
            else:
                command, cycle_action, singular, plural = (
                    ("last_lasso", "cycle_lassos", "lasso", "lassos") if tool in LASSOS
                    else ("last_brush", "cycle_brushes", "selection brush", "selection brushes")
                )
                recall_words = shortcut_hint(bindings, command, separator=" or ", words=True)
                cycle_words = shortcut_hint(bindings, cycle_action, separator=" or ", words=True)
                help_text = f"{recall_words} recalls the last {singular}. {cycle_words} cycles {plural}."
            tip = shortcut_tooltip(TOOL_NAMES[tool], shortcut_hint(bindings, command, primary=True))
            action.setToolTip(tip)
            self._tool_buttons[tool].setAccessibleDescription(f"{_TOOL_DESCRIPTIONS[tool]}. {help_text}")
        self.update_gesture_hint(enabled=self._gesture_enabled, pending=self._draft_pending,
                                 polygon_pending=self._polygon_pending)

    def set_selection_visible(self, visible):
        self.selection_visibility.setChecked(visible)
        icon = "eye" if visible else "eye_off"
        if self.selection_visibility.property("studioToolIcon") != icon:
            set_tool_icon(self, self.selection_visibility, icon)
        self.selection_visibility.setAccessibleName("Selection visible" if visible else "Selection hidden")
        tip = shortcut_tooltip("Hide Selection" if visible else "Show Selection", self._overlay_key)
        self.selection_visibility.setToolTip(tip)
        self.selection_visibility.setAccessibleDescription("Toggle the selection overlay")

    def update_gesture_hint(self, *, enabled, pending, polygon_pending=False):
        self._gesture_enabled = enabled
        self._draft_pending = pending
        self._polygon_pending = polygon_pending
        description = ("Finish the outline and apply the selection" if self.tool == "polygonal_lasso"
                       else "Commit the pending brush strokes")
        self.apply_button.setToolTip(shortcut_tooltip(self.apply_button.text(), self._primary_apply_key))
        self.apply_button.setAccessibleDescription(description)
        apply_visible = enabled and (polygon_pending if self.tool in LASSOS else pending)
        self.apply_button.setVisible(apply_visible)

    def set_option(self, name, value):
        """Set an option through its widget so clamping and signals still apply."""
        if name == "operation" and self.tool in LASSOS:
            action = self._operation_actions[self.tool].get(value)
            if action is not None and not action.isChecked():
                action.trigger()
            return
        if name == "softness" and self.tool in {"eraser", "smooth"}:
            name, value = "hardness", 100 - value
        control = self._value_controls[self.tool].get(name)
        if isinstance(control, QCheckBox):
            control.setChecked(value)
        elif isinstance(control, (QSpinBox, QDoubleSpinBox)):
            control.setValue(value)

    def set_mode(self, mode):
        if mode in self._tools:
            self.set_tool(self._tools[mode])

    def set_tool(self, tool):
        if tool == self.tool and self.mode == "refine":
            self.selection_reactivated.emit()
        elif tool in TOOL_MODES and tool != self.tool:
            self.tool_leaving.emit()
            self.mode = TOOL_MODES[tool]
            self.settings.last_mode = self.mode
            self._tools[self.mode] = tool
            self.settings.last_tool[self.mode] = tool
            if tool in LASSOS:
                self.settings.last_lasso = tool
            else:
                self.settings.last_brush[self.mode] = tool
            self._tool_switched()

    def _tool_switched(self):
        self._sync()
        self.tool_changed.emit(self.mode, self.tool)

    def _sync(self):
        self._name.setText(TOOL_NAMES[self.tool])
        self._tool_icon.setAccessibleName(TOOL_NAMES[self.tool])
        self.apply_button.setText("Close Selection" if self.tool == "polygonal_lasso" else "Apply")
        apply_policy = self.apply_button.sizePolicy()
        apply_policy.setRetainSizeWhenHidden(self.tool != "lasso")
        self.apply_button.setSizePolicy(apply_policy)
        self.update_gesture_hint(enabled=self._gesture_enabled, pending=self._draft_pending,
                                 polygon_pending=self._polygon_pending)
        set_tool_icon(self, self._tool_icon, self.tool, label_size=18)
        self._tool_actions[self.tool].setChecked(True)
        for tool, page in self._options.items():
            page.setVisible(tool == self.tool)
        self._arrange_strip(force=True)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange_strip(force=True)

    def eventFilter(self, watched, event):
        if event.type() in {QEvent.Type.FocusIn, QEvent.Type.FocusOut}:
            self._row.invalidate()
        return super().eventFilter(watched, event)

    def minimumSizeHint(self):
        return QSize(0, self.minimumHeight())

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest and hasattr(self, "_option_group"):
            self._arrange_strip()
        return result

    def changeEvent(self, event):
        super().changeEvent(event)
        if hasattr(self, "_option_group") and event.type() in {QEvent.Type.FontChange, QEvent.Type.StyleChange}:
            self._arrange_strip()

    @staticmethod
    def _restore_popup_focus(button):
        if button.isVisible():
            button.setFocus(Qt.FocusReason.PopupFocusReason)

    def _arrange_strip(self, *, force=False):
        margins = self.layout().contentsMargins()
        width = self.width() - margins.left() - margins.right()
        page = self._options[self.tool]
        selection_tool = self.mode == "refine"
        controls = self._value_controls[self.tool].values()
        numbers = {field: self._number_widths(field) for field in controls
                   if isinstance(field, QAbstractSpinBox)}

        # Measure all options even when some are currently in the popup.
        # Layout hints alone would depend on the previous compression state.
        options = {}
        for field in controls:
            if field in numbers:
                group = field.parentWidget()
                layout = group.layout()
                caption = layout.itemAt(0).widget()
                options[group] = caption.sizeHint().width() + layout.spacing() + numbers[field][0]
            else:
                options[field] = field.sizeHint().width()
        if self.tool in LASSOS:
            operations = page.layout().itemAt(0).layout()
            options[operations] = operations.sizeHint().width()

        gap = _TOOL_GAP
        title_width = self._name.sizeHint().width() + self._title.layout().spacing()
        required = self._tool_icon.width() + title_width + self._title_divider.width() + 2 * gap
        required += sum(options.values()) + (len(options) - 1) * gap
        if self.tool != "lasso":
            required += self.apply_button.sizeHint().width() + gap
        combo = self.selection_display.sizeHint().width()
        if selection_tool:
            required += combo + _SELECTION_GAP + self.selection_visibility.width()
            required += self._display_divider.width() + 2 * gap
        show_combo = selection_tool and required <= width
        if selection_tool and not show_combo:
            required -= combo - self.display_button.width()

        # Keep the displayed value and unit visible, reserving the entire
        # editable range while the field has focus.
        sizes = {field: preferred for field, (preferred, _) in numbers.items()}
        for field, (_, minimum) in numbers.items():
            reduction = min(sizes[field] - minimum, max(0, required - width))
            sizes[field] -= reduction
            required -= reduction
        show_name = required <= width
        if not show_name:
            required -= title_width + self._title_divider.width() + gap
            gaps = len(options) + int(self.tool != "lasso") + 2 * int(selection_tool)
            if required > width:
                gap = _COMPACT_TOOL_GAP
                required -= gaps * (_TOOL_GAP - gap)

        target = tuple(self._secondary_fields[self.tool]) if required > width else ()
        if self._more_popup.isVisible():
            target = self._overflow
        elif target and any(field.hasFocus() and page.isAncestorOf(field) for field in numbers):
            # Keep an active editor in place when its full typing width
            # would otherwise push it into the popup.
            target = tuple(item for item in target if not any(
                field.hasFocus() and item[2].isAncestorOf(field) for field in numbers))
            if not target:
                target = tuple((self.tool, index, field.parentWidget())
                               for index, field in enumerate(controls)
                               if field in numbers and not field.hasFocus())[-1:]
        changed = (force or target != self._overflow or self._name.isHidden() == show_name
                   or self.selection_display.isHidden() == show_combo or gap != self._row.spacing()
                   or any(field.minimumWidth() != size for field, size in sizes.items()))
        if not changed:
            return
        for field, size in sizes.items():
            field.setFixedWidth(size)
        self._name.setVisible(show_name)
        self._title_divider.setVisible(show_name)
        self._display_group.setVisible(selection_tool)
        self.selection_display.setVisible(show_combo)
        self.display_button.setVisible(selection_tool and not show_combo)
        self._display_divider.setVisible(selection_tool)
        self._row.setSpacing(gap)
        page.layout().setSpacing(gap)
        if target != self._overflow:
            self._more_popup.hide()
            self._more_popup.layout().setSpacing(_LASSO_GAP if self.tool in LASSOS else 8)
            for tool, index, field in self._overflow:
                self._options[tool].layout().insertWidget(index, field)
                field.show()
            for tool, index, field in target:
                self._more_popup.layout().addWidget(field)
                field.show()
            self._overflow = target
            page.layout().activate()
            self._option_group.layout().invalidate()
        self.more.setVisible(bool(target))
        # Propagate nested size hints before the first paint on a resize,
        # tool switch or change in the width of a displayed value.
        for field in page.findChildren(QAbstractSpinBox):
            field.parentWidget().layout().activate()
            field.parentWidget().updateGeometry()
        for group in (page, self._title, self._display_group, self._option_group):
            group.layout().invalidate()
            group.updateGeometry()
        self.layout().activate()

    @staticmethod
    def _number_widths(field):
        # Qt's spin box hint can omit space for the sign or unit suffix.
        option = QStyleOptionSpinBox()
        field.initStyleOption(option)
        editor = field.style().subControlRect(
            QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxEditField, field
        )
        metrics = field.lineEdit().fontMetrics()
        padding = 4 + (field.width() - editor.width() if editor.width() > 1 else 14)
        full = max(metrics.horizontalAdvance(field.textFromValue(value) + field.suffix())
                   for value in (field.minimum(), field.maximum())) + padding
        minimum = full if field.hasFocus() else metrics.horizontalAdvance(field.text()) + padding
        return max(full, field.sizeHint().width()), minimum

    def _make_options(self, tool, defaults):
        page = QWidget()
        row = QHBoxLayout(page)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(_TOOL_GAP)
        values = self._values[tool]
        controls = self._value_controls[tool] = {}
        self._secondary_fields[tool] = []

        def add_field(widget, *, secondary=False):
            if secondary:
                self._secondary_fields[tool].append((tool, row.count(), widget))
            row.addWidget(widget)

        def change(key, value):
            values[key] = value
            self.options_changed.emit()

        def number(label, key, low, high, suffix, *, decimal=False, secondary=False, complement=None):
            control = _ToolbarDecimal() if decimal else _ToolbarInteger()
            if decimal:
                control.setDecimals(2)
            arrow_step = 0.5 if decimal else 10 if key == "size" else 1
            control.setSingleStep(arrow_step)
            control.setObjectName(key)
            controls[key] = control
            control.setAccessibleName(label)
            control.setRange(low, high)
            control.setValue(values[key] if complement is None else high - values[complement])
            control.setSuffix(suffix)
            control.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            control.setAlignment(Qt.AlignmentFlag.AlignRight)
            control.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            control.setKeyboardTracking(False)
            control.installEventFilter(self)
            control.valueChanged.connect(self._row.invalidate)
            control.valueChanged.connect(
                lambda value: change(key, value) if complement is None else change(complement, high - value))
            field = QWidget()
            field.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            contents = QHBoxLayout(field)
            contents.setContentsMargins(0, 0, 0, 0)
            contents.setSpacing(6)
            default = defaults[key] if complement is None else high - defaults[complement]
            caption = NumericLabel(label, control, step=lambda: 0.5 if decimal else 1,
                                   reset=lambda: control.setValue(default), click_away=True,
                                   drag_value=self._brush_size_drag if key == "size" else None)
            tip = _NUMERIC_HOVERS[key]
            if tool == "soften_mask" and key == "feather":
                tip = "Edge feather in source pixels"
            caption.setToolTip(tip)
            control.setToolTip(tip)
            contents.addWidget(caption)
            contents.addWidget(control)
            add_field(field, secondary=secondary)

        if tool in LASSOS:
            buttons = QHBoxLayout()
            buttons.setSpacing(3)
            group = QActionGroup(page)
            actions = {}
            for operation, label in SELECTION_OPERATIONS.items():
                action = QAction(label, group, checkable=True)
                set_tool_icon(self, action, "selection_" + operation)
                if tool == "polygonal_lasso" and operation == "replace":
                    action.setToolTip("Fill this outline while preserving existing selection coverage")
                else:
                    action.setToolTip(_OPERATION_HOVERS[operation])
                action.setChecked(values["operation"] == operation)
                action.toggled.connect(lambda checked, key=operation: checked and change("operation", key))
                button = action_button(action, page)
                button.setAccessibleName(label)
                button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                button.setIconSize(QSize(17, 17))
                button.setFixedSize(27, 26)
                button.setStyleSheet("padding: 1px;")
                buttons.addWidget(button)
                actions[operation] = action
            self._operation_actions[tool] = actions
            row.addLayout(buttons)
            if tool == "lasso":
                number("Smoothing", "smoothing", 0, 100, "%")
            number("Feather", "feather", 0, 2000, " px", decimal=True, secondary=True)
            antialias = ThemeSwitch("Anti-alias Edge")
            antialias.setToolTip("Reduce stair-steps at the lasso edge")
            antialias.setObjectName("antialias")
            controls["antialias"] = antialias
            antialias.setChecked(values["antialias"])
            antialias.toggled.connect(lambda checked: change("antialias", checked))
            add_field(antialias, secondary=True)
        else:
            number("Size", "size", 1, MAX_BRUSH_SIZE, " px")
            if tool == "remove":
                self.protect_remove = ThemeSwitch("Protect Subject")
                self.protect_remove.setObjectName("protect_subject")
                controls["protect_subject"] = self.protect_remove
                self.protect_remove.setToolTip(
                    "Keep detected subject pixels unchanged for these strokes"
                )
                self.protect_remove.toggled.connect(lambda _: self.options_changed.emit())
                row.addWidget(self.protect_remove)
            elif tool == "eraser":
                number("Hardness", "hardness", 0, 100, "%", secondary=True)
                number("Opacity", "opacity", 0, 100, "%")
                number("Flow", "flow", 1, 100, "%", secondary=True)
            elif tool in ("smooth", "smooth_mask"):
                if tool == "smooth":
                    number("Hardness", "hardness", 0, 100, "%", secondary=True, complement="softness")
                number("Strength", "strength", 0, 100, "%")
        if tool == "soften_mask":
            number("Shift Edge", "shift_edge", -2000, 2000, " px", decimal=True)
            number("Feather", "feather", 0, MAX_SHIFT_SELECTION_FEATHER, " px", decimal=True, secondary=True)
        return page
