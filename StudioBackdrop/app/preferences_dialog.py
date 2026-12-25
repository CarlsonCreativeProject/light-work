"""Preferences and shared Lightroom export format controls."""

from functools import partial
from pathlib import Path
from shutil import disk_usage
from tempfile import gettempdir
from typing import NamedTuple

import psutil
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, QSignalBlocker, QStorageInfo, QTimer, Qt, Signal
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QFrame,
    QHBoxLayout, QHeaderView, QKeySequenceEdit, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QScrollArea, QSlider, QSpinBox, QStackedWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
    QStyle, QStyledItemDelegate, QStyleOptionSpinBox, QStyleOptionViewItem,
)

from . import formats
from .actions import rebind
from .dropdowns import AnchoredComboBox
from .scrolling import enable_wheel_scrolling
from .numeric import NumericLabel
from .preferences import MAX_MANUAL_UNDO_STEPS, SESSION_DISK, ScratchVolume, WorkspaceSettings
from .scratch import preview_cache_cap
from .size_preview import SizePreview
from .theme import AppearanceSelector, ThemeSwitch, style_dialog, theme_for
from .tool_icons import paint_tool_symbol, set_tool_icon
from .workspace import TOOL_NAMES

PANELS = ("General", "Performance", "Scratch Disks", "Brushes", "Keyboard Shortcuts", "Export")
COLORS = {
    "#ffe772": "Light yellow", "#ffbc86": "Peach", "#ff9eb0": "Rose", "#ceadff": "Lilac",
    "#91d7ff": "Sky", "#92f3cb": "Mint", "#ffdd00": "Yellow", "#ff851b": "Orange",
    "#ff4141": "Red", "#ff3abe": "Magenta", "#00ebff": "Cyan", "#4aee67": "Green",
    "#ffffff": "White", "#bfc2ce": "Silver", "#27282e": "Charcoal", "#8855f6": "Violet",
    "#237bff": "Blue", "#00b199": "Teal",
}


def _combo(choices, value):
    control = AnchoredComboBox()
    for key, label in choices:
        control.addItem(label, key)
    control.setCurrentIndex(control.findData(value))
    return control


def _note(text):
    label = QLabel(text)
    label.setProperty("prefNote", True)
    label.setWordWrap(True)
    return label


def _field_label(name, control, numeric=None, *, default=None, tooltip=None):
    if isinstance(control, QSpinBox):
        numeric = control
    if numeric is None:
        label = QLabel(name)
    else:
        reset = None if default is None else lambda: numeric.setValue(default)
        label = NumericLabel(name, numeric, reset=reset)
    if numeric is None:
        label.setBuddy(control)
    if tooltip:
        label.setToolTip(tooltip)
        control.setToolTip(tooltip)
    control.setAccessibleName(name)
    if isinstance(control, QComboBox):
        control.setMinimumWidth(152)
        control.setMaximumWidth(205)
    elif isinstance(control, QSpinBox):
        control.setFixedWidth(72)
    return label


def _row(form, name, control, *, numeric=None, default=None, tooltip=None):
    form.addRow(_field_label(name, control, numeric, default=default, tooltip=tooltip), control)
    form.setAlignment(control, Qt.AlignmentFlag.AlignRight)


def _slider(form, name, low, high, value, *, default, tooltip=None,
            format_value=lambda number: f"{number}%", value_width=37):
    widget = QWidget()
    widget.setFixedWidth(175 + value_width)
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(low, high)
    slider.setValue(value)
    slider.setMinimumWidth(142)
    value_label = _note("")
    value_label.setWordWrap(False)
    value_label.setMinimumWidth(value_width)
    value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    slider.setAccessibleName(name)
    def show_value(number):
        text = format_value(number)
        value_label.setText(text)
        slider.setAccessibleDescription(text)

    show_value(value)
    slider.valueChanged.connect(show_value)
    row.addWidget(slider)
    row.addWidget(value_label)
    _row(form, name, widget, numeric=slider, default=default, tooltip=tooltip)
    if tooltip:
        slider.setToolTip(tooltip)
    return slider


class FormatControls(QWidget):
    changed = Signal()
    validity = Signal(bool)

    def __init__(self, settings, *, photos=None, scratch=None, approved=False, parent=None):
        super().__init__(parent)
        self._photos = photos or tuple
        self._size_preview = SizePreview(scratch or Path(gettempdir()), self)
        self._size_preview.ready.connect(self._size_ready)
        self._generation = None
        self._last_photos = ()
        self._last_settings = None
        self._approved = approved
        value = settings or {}
        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        inputs = QWidget()
        layout.addRow(inputs)
        self.form = QFormLayout(inputs)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.codec = _combo(((key, label) for key, (label, _) in formats.CODECS.items()), value.get("codec"))
        self.codec.setPlaceholderText("Choose an export format")
        self.bits = _combo(((16, "16-bit"), (8, "8-bit")), value.get("bits", 16))
        self.compression = _combo((("none", "Uncompressed"), ("zip", "ZIP"), ("lzw", "LZW")),
                                  value.get("compression", "none"))
        color_space = value.get("color_space", "source" if self.codec.currentData() == "tiff" and
                                self.bits.currentData() == 16 else "srgb")
        self._explicit_profile = "color_space" in value
        self.color_space = _combo((("source", "Preserve source profile"), ("adobe_rgb", "Adobe RGB"),
                                   ("srgb", "sRGB")), color_space)
        for label, field in (("File format", self.codec), ("Bit depth", self.bits),
                             ("TIFF compression", self.compression)):
            _row(self.form, label, field)
            field.setFixedWidth(200)
        self.jpeg = QWidget()
        jpeg_form = QFormLayout(self.jpeg)
        jpeg_form.setContentsMargins(0, 0, 0, 0)
        quality = value.get("quality", formats.DEFAULT_JPEG_QUALITY)
        self.quality = _slider(jpeg_form, "Quality", 1, 100, quality, default=formats.DEFAULT_JPEG_QUALITY)
        self.quality.parentWidget().setFixedWidth(200)
        self.form.addRow(self.jpeg)
        _row(self.form, "Color space", self.color_space)
        self.color_space.setFixedWidth(200)
        self.form.setRowVisible(self.jpeg, False)
        inputs.setMinimumHeight(inputs.sizeHint().height())
        rule = QFrame(objectName="prefRowRule")
        rule.setFixedHeight(1)
        layout.addRow(rule)
        self.size_label = QLabel("Estimated size")
        self.size = QLabel("—", objectName="prefGroupTitle")
        self.size.setTextFormat(Qt.TextFormat.PlainText)
        layout.addRow(self.size_label, self.size)
        layout.setAlignment(self.size, Qt.AlignmentFlag.AlignRight)
        self.photo_name = _note("")
        self.photo_name.setMinimumHeight(self.photo_name.fontMetrics().height())
        self.photo_name.setTextFormat(Qt.TextFormat.PlainText)
        self.photo_name.setAlignment(Qt.AlignmentFlag.AlignRight)
        layout.addRow(self.photo_name)
        self.message = _note("")
        layout.addRow(self.message)
        for control in (self.codec, self.bits, self.compression, self.color_space):
            control.currentIndexChanged.connect(self._update)
        self.color_space.activated.connect(self._set_explicit_profile)
        self.quality.valueChanged.connect(self._update)
        self.quality.sliderPressed.connect(self.refresh_size)
        self.quality.sliderReleased.connect(self.refresh_size)
        self._update()

    def settings(self):
        codec = self.codec.currentData()
        normalized = formats.normalize(dict(
            codec=codec, bits=self.bits.currentData() if codec in ("tiff", "png") else 8,
            compression=self.compression.currentData(), quality=self.quality.value(),
            color_space=self.color_space.currentData(),
        ))
        return {**normalized, "quality": self.quality.value()}

    def restore(self, settings):
        self._explicit_profile = True
        for control, key in ((self.codec, "codec"), (self.bits, "bits"),
                             (self.compression, "compression"), (self.color_space, "color_space")):
            with QSignalBlocker(control):
                control.setCurrentIndex(control.findData(settings[key]))
        self.quality.setValue(settings["quality"])
        self._update()

    def _set_explicit_profile(self):
        self._explicit_profile = True

    def _update(self):
        codec = self.codec.currentData()
        if not self._explicit_profile and self.sender() in (self.codec, self.bits):
            default_space = "source" if codec == "tiff" and self.bits.currentData() == 16 else "srgb"
            with QSignalBlocker(self.color_space):
                self.color_space.setCurrentIndex(self.color_space.findData(default_space))
        self.form.setRowVisible(self.bits, codec in ("tiff", "png"))
        self.form.setRowVisible(self.compression, codec == "tiff")
        self.form.setRowVisible(self.jpeg, codec == "jpeg")
        reason = "Choose an available export format."
        if codec:
            settings = self.settings()
            reason = (formats.unavailable_reason(codec, compression=settings["compression"])
                      or formats.profile_reason(settings))
        self._invalid = bool(reason)
        reason = reason or formats.host_reason(codec)
        self.message.setText(reason or formats.profile_label(settings))
        self.message.setVisible(bool(reason))
        self.validity.emit(reason is None)
        self.refresh_size()
        if reason is None:
            self.changed.emit()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_size()

    def hideEvent(self, event):
        self._cancel_size()
        super().hideEvent(event)

    def _cancel_size(self):
        self._size_preview.cancel()
        self._generation = None
        self._last_settings = None

    def refresh_source(self):
        if self.isVisible() and self._photos() != self._last_photos:
            self.refresh_size()

    def refresh_size(self):
        if not self.isVisible():
            return
        photos = self._photos()
        count = len(photos)
        self.size_label.setText("Average per photo" if count > 1 else "Estimated size")
        name = photos[0][2] if count == 1 else ""
        self.photo_name.setToolTip(name)
        self.photo_name.setAccessibleName(name)
        if count == 1:
            detail = self.photo_name.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 300)
        else:
            detail = f"{count} photos" if count > 1 and not self._approved else ""
        if self._invalid or not photos or any(photo[0] is None for photo in photos):
            self._cancel_size()
            self.photo_name.setText(detail)
            self._last_photos = photos
            if self._invalid:
                self._show_size("—")
            elif not photos:
                self._show_size("Select a photo")
            else:
                self._show_size("Unavailable", "Full-resolution image unavailable.")
            return
        settings = self.settings()
        dragging = self.quality.isSliderDown()
        same_batch = photos == self._last_photos and self._last_settings is not None
        quality_only = same_batch and settings == {**self._last_settings, "quality": settings["quality"]}
        if not same_batch or (settings != self._last_settings and not (dragging and quality_only)):
            if count > 1:
                detail = f"{detail} · Updating total…" if detail else "Updating total…"
            self.photo_name.setText(detail)
            self._show_size("Estimating…")
        self._last_photos = photos
        self._last_settings = settings
        self._generation = self._size_preview.request_batch(photos, settings, dragging=dragging)

    def _show_size(self, value, reason=""):
        self.size.setText(value)
        self.size.setToolTip(reason)
        self.size.setAccessibleName(f"{self.size_label.text()} {value}")
        self.size.setAccessibleDescription(reason)

    def _size_ready(self, result):
        if result.generation != self._generation:
            return
        count = len(self._last_photos)
        if result.bytes is None:
            self._show_size("Unavailable", result.reason or "Size unavailable")
            if count > 1:
                self.photo_name.setText("" if self._approved else f"{count} photos")
            return
        self._show_size(_file_size(result.bytes))
        if count > 1:
            prefix = "" if self._approved else f"{count} photos · "
            self.photo_name.setText(f"{prefix}{_file_size(result.bytes * count)} total")


def _file_size(size):
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return f"≈ {size:.0f} bytes" if unit == "bytes" else f"≈ {size:.1f} {unit}"
        size /= 1000


class ExportOptions(QDialog):
    def __init__(self, parent, settings, *, photos=None, scratch=None, save_count=None,
                 previous_exports=None):
        super().__init__(parent)
        self.setWindowTitle("Export Settings")
        style_dialog(self, "preferences")
        self.resize(442, 388)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        header = QWidget(objectName="prefHeader")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(16, 12, 16, 12)
        header_layout.setSpacing(4)
        header_layout.addWidget(QLabel("Export Settings", objectName="prefHeaderTitle"))
        if save_count is not None:
            unit = "photo" if save_count == 1 else "photos"
            header_layout.addWidget(_note(f"{save_count} approved {unit}"))
        layout.addWidget(header)

        body = QVBoxLayout()
        body.setContentsMargins(16, 12, 16, 12)
        body.setSpacing(10)
        destination = QWidget(objectName="prefDestination")
        destination.setToolTip("Rendered files are added alongside their source photos in Lightroom Classic")
        destination_row = QHBoxLayout(destination)
        destination_row.setContentsMargins(0, 0, 0, 10)
        destination_row.setSpacing(9)
        destination_icon = _IconLabel()
        set_tool_icon(self, destination_icon, "export")
        destination_row.addWidget(destination_icon)
        destination_text = QVBoxLayout()
        destination_text.setSpacing(4)
        destination_text.addWidget(QLabel("Lightroom Classic", objectName="prefDestinationTitle"))
        destination_text.addWidget(_note("Add the rendered file alongside the source photo."))
        destination_row.addLayout(destination_text, 1)
        body.addWidget(destination)
        self._previous_exports = previous_exports or {}
        if self._previous_exports:
            self.version = _combo(
                (("new", "Save Another Version"), ("overwrite", "Overwrite Previous")), "new",
            )
            self.version.setAccessibleName("Previous export")
            body.addWidget(self.version)
            self.version_hint = _note("")
            body.addWidget(self.version_hint)
            self.resize(442, 530)
        body.addWidget(QLabel("File settings", objectName="prefGroupTitle"))
        if settings is None:
            body.addWidget(_note("The saved export settings are invalid."))
        self.fields = FormatControls(settings, photos=photos, scratch=scratch,
                                     approved=save_count is not None, parent=self)
        body.addWidget(self.fields)
        body.addWidget(_note("Set defaults in Settings → Export."))
        body.addStretch()
        layout.addLayout(body, 1)

        footer = QWidget(objectName="prefFooter")
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(16, 10, 16, 10)
        self.buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.buttons.setObjectName("prefExportButtons")
        accept = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        accept.setObjectName("prefDone")
        if save_count is not None:
            accept.setText("Save to Lightroom")
            accept.setToolTip("Write rendered files and add them to Lightroom Classic")
            accept.setProperty("primary", True)
            set_tool_icon(self, accept, "export")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        self.fields.validity.connect(accept.setEnabled)
        self.fields._update()
        footer_layout.addWidget(self.buttons)
        layout.addWidget(footer)
        self.codec = self.fields.codec
        if self._previous_exports:
            self.codec.currentIndexChanged.connect(self._update_version)
            self.version.currentIndexChanged.connect(self._update_version)
            self._update_version()
        self.bits = self.fields.bits
        self.compression = self.fields.compression
        self.quality = self.fields.quality
        self.message = self.fields.message

    def _update_version(self):
        suffix = formats.CODECS.get(self.codec.currentData(), (None, None))[1]
        extensions = {Path(receipt["final_path"]).suffix for receipt in self._previous_exports.values()}
        allowed = extensions == {suffix}
        if not allowed:
            self.version.setCurrentIndex(0)
        self.version.model().item(1).setEnabled(allowed)
        count = len(self._previous_exports)
        replacing = allowed and self.version.currentData() == "overwrite"
        if replacing and count == 1:
            name = Path(next(iter(self._previous_exports.values()))["final_path"]).name
            hint = f"Overwrite replaces the most recent confirmed version, {name}."
        elif replacing:
            hint = f"Overwrite replaces the most recent confirmed version of {count} photos."
        elif count == 1:
            hint = "Save a separate file and keep the previous version."
        else:
            hint = f"Save separate files and keep the previous versions of {count} photos."
        if not allowed:
            hint = "Overwrite requires the same file type as every previous export in this batch."
        accept = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        accept.setText("Overwrite Previous" if replacing else "Save to Lightroom")
        accept.setToolTip(hint)
        self.version_hint.setText(hint)
        self.version.setAccessibleDescription(hint)

    def overwrite_receipts(self):
        if (self._previous_exports and self.version.currentData() == "overwrite"
                and self.version.model().item(1).isEnabled()):
            return self._previous_exports.copy()
        return {}

    def settings(self):
        return self.fields.settings()


class _IconLabel(QLabel):
    def setIcon(self, icon):
        self.setPixmap(icon.pixmap(QSize(20, 20)))


class _PreferenceSearch(QLineEdit):
    def __init__(self):
        super().__init__(objectName="prefSearch")
        self.setTextMargins(19, 0, 0, 0)
        self.icon = _IconLabel(self)
        self.icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.icon.setFixedSize(16, 16)
        self.icon.setScaledContents(True)
        self.clear_search = QAction("Clear Search", self)
        self.clear_search.setToolTip("Clear the search text")
        self.addAction(self.clear_search, QLineEdit.ActionPosition.TrailingPosition)
        self.clear_search.setVisible(False)
        self.clear_search.triggered.connect(self.clear)
        self.textChanged.connect(lambda text: self.clear_search.setVisible(bool(text)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.icon.move(7, (self.height() - self.icon.height()) // 2)


class _PreferenceNumber(QSpinBox):
    _STEPPERS = (
        (QStyle.SubControl.SC_SpinBoxUp, -1, "stepper_up"),
        (QStyle.SubControl.SC_SpinBoxDown, 1, "stepper_down"),
    )

    def __init__(self):
        super().__init__(objectName="prefNumber")

    def paintEvent(self, event):
        super().paintEvent(event)
        opt = QStyleOptionSpinBox()
        self.initStyleOption(opt)
        theme = theme_for(self)
        with QPainter(self) as painter:
            for sub, direction, symbol in self._STEPPERS:
                enabled = self.minimum() <= self.value() - direction <= self.maximum()
                area = self.style().subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, sub, self)
                x = QRectF(area).center().x()
                # Center a compact pair visually while keeping the native hit areas.
                y = self.height() / 2 + direction * 5
                ink = theme.icon if enabled and self.isEnabled() else theme.disabled_text
                paint_tool_symbol(painter, symbol, QRectF(x - 8, y - 8, 16, 16), ink)


class _ScratchVolumeRow(QStyledItemDelegate):
    def paint(self, painter, option, index):
        table = self.parent()
        theme = theme_for(table)
        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        style = table.style()
        indicator = QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        checked = opt.checkState == Qt.CheckState.Checked
        has_check = bool(opt.features & indicator)
        painter.save()
        if opt.state & QStyle.StateFlag.State_Selected:
            row = QRectF(0, opt.rect.y() + 1, table.viewport().width(), opt.rect.height() - 2)
            outline = QPainterPath()
            outline.addRoundedRect(row, 5, 5)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setClipPath(outline, Qt.ClipOperation.IntersectClip)
            painter.fillRect(opt.rect, QColor(theme.selection))
        if has_check:
            checkbox = style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, opt, table)
            opt.features &= ~indicator
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, table)
        if has_check:
            center = QPointF(checkbox.center())
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setBrush(QColor(theme.primary if checked else theme.field))
            painter.setPen(QColor(theme.primary if checked else theme.indicator_border))
            painter.drawRoundedRect(QRectF(center.x() - 6.5, center.y() - 6.5, 13, 13), 3, 3)
            if checked:
                bounds = QRectF(center.x() - 9, center.y() - 9, 18, 18)
                paint_tool_symbol(painter, "scratch_checkbox_check", bounds, theme.on_primary)
        painter.restore()


class PreferenceSwitch(ThemeSwitch):
    def __init__(self, title, tooltip=None):
        super().__init__(title, external_label=True)
        self._tooltip = tooltip
        self.toggled.connect(self._describe_state)
        self._describe_state(self.isChecked())

    def _describe_state(self, checked):
        state = "This preference is enabled" if checked else "This preference is disabled"
        self.setAccessibleDescription(state)
        self.setToolTip(self._tooltip or state)

class _SearchResult(NamedTuple):
    panel: str
    label: str
    target: QWidget | None
    fallback: QWidget | None
    keywords: str


class _BrushSample(QWidget):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setFixedSize(212, 38)
        self.setAccessibleName("Preview brush overlay")

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        theme = theme_for(self)
        p.setBrush(QColor(theme.preview_sample))
        p.drawRoundedRect(self.rect(), 5, 5)
        color = QColor(self.settings.overlay_color)
        color.setAlphaF(self.settings.overlay_opacity / 100)
        p.setPen(QPen(color, 14, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        x, y = self.width() // 2, self.height() // 2
        p.drawLine(x - 30, y + 4, x + 18, y - 4)
        p.setPen(QPen(QColor(theme.text), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(x + 9, y - 13, 18, 18)
        if self.settings.show_center_mark:
            p.drawLine(x + 14, y - 4, x + 22, y - 4)
            p.drawLine(x + 18, y - 8, x + 18, y)


class PreferencesDialog(QDialog):
    def __init__(self, settings, save, *, root=None, photos=None, set_shortcut=None, reset=None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._save = save
        self._reset = reset or save
        self._refreshing = False
        self._assign_shortcut = set_shortcut
        self._search_index = []
        self.setWindowTitle("Settings")
        style_dialog(self, "preferences")
        self.setModal(True)
        self.resize(700, 500)
        self.setMinimumSize(590, 438)

        shell = QVBoxLayout(self)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        header = QWidget(objectName="prefHeader")
        title = QHBoxLayout(header)
        title.setContentsMargins(16, 8, 16, 8)
        title.addWidget(QLabel("Settings", objectName="prefHeaderTitle"))
        title.addStretch()
        self.reset_button = QPushButton("Reset to Default Settings")
        self.reset_button.clicked.connect(self._confirm_reset)
        title.addWidget(self.reset_button)
        close = QPushButton(objectName="prefClose")
        set_tool_icon(self, close, "close")
        close.setIconSize(QSize(20, 20))
        close.setAccessibleName("Close Settings")
        close.setToolTip("Close Settings")
        close.clicked.connect(self.accept)
        title.addWidget(close)
        shell.addWidget(header)
        middle = QHBoxLayout()
        middle.setSpacing(0)
        shell.addLayout(middle, 1)
        nav = QWidget(objectName="prefNav")
        nav.setFixedWidth(188)
        navigation = QVBoxLayout(nav)
        navigation.setContentsMargins(8, 10, 8, 10)
        navigation.setSpacing(3)
        self.search = _PreferenceSearch()
        self.search.setAccessibleName("Search Settings")
        self.search.setPlaceholderText("Search Settings")
        self.search.setToolTip("Find a setting or keyboard shortcut")
        set_tool_icon(self, self.search.icon, "search", label_size=16)
        set_tool_icon(self, self.search.clear_search, "native_search_clear")
        navigation.addWidget(self.search)
        navigation.addSpacing(5)
        middle.addWidget(nav)
        self.stack = QStackedWidget()
        middle.addWidget(self.stack, 1)
        self._nav = QButtonGroup(self)
        self._nav_buttons = {}
        builders = (self._general, self._performance, partial(self._scratch, root),
                    self._brushes, self._shortcuts, partial(self._export, photos, root))
        icons = ("preferences", "performance", "scratch", "Brush", "keyboard", "export")
        for name, builder, icon in zip(PANELS, builders, icons):
            tab = QPushButton(name, objectName="prefNavButton")
            set_tool_icon(self, tab, icon)
            tab.setToolTip(f"Open {name} settings")
            tab.setIconSize(QSize(16, 16))
            tab.setCheckable(True)
            tab.setAutoDefault(False)
            tab.clicked.connect(partial(self.show_panel, name))
            navigation.addWidget(tab)
            self._nav.addButton(tab)
            self._nav_buttons[name] = tab
            scroll = QScrollArea()
            enable_wheel_scrolling(scroll)
            scroll.setWidgetResizable(True)
            panel = QWidget(objectName="prefMain")
            panel_layout = QVBoxLayout(panel)
            panel_layout.setContentsMargins(22, 16, 22, 16)
            panel_layout.setSpacing(13)
            panel_layout.addWidget(QLabel(name, objectName="prefTitle"))
            self._building_panel = name
            self._index(name, None)
            builder(panel_layout)
            panel_layout.addStretch()
            scroll.setWidget(panel)
            self.stack.addWidget(scroll)
        navigation.addStretch()
        results = QWidget(objectName="prefMain")
        results_layout = QVBoxLayout(results)
        results_layout.setContentsMargins(22, 16, 22, 16)
        results_layout.addWidget(QLabel("Search results", objectName="prefTitle"))
        self.search_results = QListWidget(objectName="prefSearchResults")
        enable_wheel_scrolling(self.search_results)
        self.search_results.setAccessibleName("Matching settings")
        self.search_results.itemClicked.connect(self._open_result)
        self.search_results.installEventFilter(self)
        results_layout.addWidget(self.search_results, 1)
        self.no_matches = _note("No settings match your search.")
        results_layout.addWidget(self.no_matches)
        results_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.stack.addWidget(results)
        QWidget.setTabOrder(self.search, self.search_results)
        self.search.installEventFilter(self)
        self.search.textChanged.connect(self._update_search)
        self.search.returnPressed.connect(self._open_current_result)
        find = QShortcut(QKeySequence.StandardKey.Find, self)
        find.activated.connect(self._focus_search)

        footer = QWidget(objectName="prefFooter")
        buttons = QHBoxLayout(footer)
        buttons.setContentsMargins(16, 12, 16, 12)
        buttons.addStretch()
        done = QPushButton("Done", objectName="prefDone")
        done.clicked.connect(self.accept)
        buttons.addWidget(done)
        shell.addWidget(footer)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self.show_panel("General")

    def show_panel(self, name, *, focus=True):
        self._current_panel = PANELS.index(name)
        self.search.clear()
        self.stack.setCurrentIndex(self._current_panel)
        self._nav_buttons[name].setChecked(True)
        if focus:
            self._nav_buttons[name].setFocus()

    def _index(self, label, target, fallback=None, *, keywords=""):
        self._search_index.append(_SearchResult(self._building_panel, label, target, fallback, keywords))

    def _update_search(self, query):
        words = query.casefold().split()
        if not words:
            self.stack.setCurrentIndex(self._current_panel)
            return
        self.search_results.clear()
        for index, result in enumerate(self._search_index):
            searchable = f"{result.label} {result.keywords}".casefold()
            if all(word in searchable for word in words):
                text = f"{result.label}  ·  {result.panel}" if result.target is not None else result.panel
                item = QListWidgetItem(text, self.search_results)
                item.setData(Qt.ItemDataRole.UserRole, index)
        has_matches = self.search_results.count() > 0
        self.search_results.setVisible(has_matches)
        self.no_matches.setVisible(not has_matches)
        if has_matches:
            self.search_results.setCurrentRow(0)
        self.stack.setCurrentIndex(len(PANELS))

    def _focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def _open_current_result(self):
        item = self.search_results.currentItem()
        if item is not None and self.stack.currentIndex() == len(PANELS):
            self._open_result(item, keyboard=True)

    def _open_result(self, item, *, keyboard=False):
        result = self._search_index[item.data(Qt.ItemDataRole.UserRole)]
        self.show_panel(result.panel)
        if result.target is not None:
            scroll = self.stack.currentWidget()
            target = result.target
            if not (target.isEnabled() and target.isVisibleTo(scroll)):
                target = result.fallback
            if target is not None:
                scroll.ensureWidgetVisible(target, 0, 12)
                if isinstance(target, ThemeSwitch):
                    reason = Qt.FocusReason.ShortcutFocusReason if keyboard else Qt.FocusReason.MouseFocusReason
                    target.setFocus(reason)
                else:
                    target.setFocus()

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.KeyPress:
            key = event.key()
            if key == Qt.Key.Key_Escape and self.search.text():
                self.search.clear()
                self.search.setFocus()
                return True
            if watched is self.search and key == Qt.Key.Key_Down and self.search_results.isVisible():
                self.search_results.setFocus()
                return True
            if watched is self.search_results and key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self._open_current_result()
                return True
        return super().eventFilter(watched, event)

    def _confirm_reset(self):
        prompt = QMessageBox(self)
        prompt.setWindowTitle("Reset Settings")
        prompt.setText("Reset all settings to their defaults?")
        prompt.setInformativeText("This includes keyboard shortcuts and export defaults for new sessions.")
        cancel = prompt.addButton(QMessageBox.StandardButton.Cancel)
        reset = prompt.addButton("Reset Settings", QMessageBox.ButtonRole.DestructiveRole)
        prompt.setDefaultButton(cancel)
        prompt.setEscapeButton(cancel)
        prompt.exec()
        if prompt.clickedButton() is not reset:
            return

        defaults = WorkspaceSettings()
        for name in (
            "light_mode", "remember_tool", "manual_undo_limit", "analysis_checkpoints", "auto_advance",
            "cache_budget_percent", "scratch_volumes", "show_center_mark", "overlay_color",
            "overlay_opacity", "shortcuts", "cleanup_after_import", "export_defaults",
        ):
            setattr(self.settings, name, getattr(defaults, name))
        self._reset(self.settings)
        self._refreshing = True
        try:
            self.dark_mode.setChecked(not defaults.light_mode)
            self.remember_tool.setChecked(defaults.remember_tool)
            self.undo_steps.setValue(defaults.manual_undo_limit)
            self.checkpoints.setValue(defaults.analysis_checkpoints)
            self.advance.setChecked(defaults.auto_advance)
            self.cache_budget.setValue(defaults.cache_budget_percent)
            self._load_volumes()
            self._display_volumes(0)
            self.center_mark.setChecked(defaults.show_center_mark)
            self.color.setCurrentIndex(self.color.findData(defaults.overlay_color))
            self.opacity.setCurrentIndex(self.opacity.findData(defaults.overlay_opacity))
            self.sample.update()
            self.shortcut.clear()
            self._show_binding()
            self.cleanup.setChecked(defaults.cleanup_after_import)
            self.export.restore(defaults.export_defaults)
        finally:
            self._refreshing = False

    def _set(self, name, value):
        if self._refreshing:
            return
        setattr(self.settings, name, value)
        self._save(self.settings)

    def _group(self, panel, title):
        frame = QWidget(objectName="prefGroup")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(QLabel(title, objectName="prefGroupTitle"))
        fields = QFormLayout()
        fields.setContentsMargins(0, 5, 0, 0)
        fields.setHorizontalSpacing(10)
        fields.setVerticalSpacing(4)
        fields.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        fields.setLabelAlignment(Qt.AlignmentFlag.AlignVCenter)
        fields.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        layout.addLayout(fields)
        panel.addWidget(frame)
        return fields

    def _field(self, fields, title, control, *, fallback=None, keywords="", default=None, tooltip=None):
        label = _field_label(title, control, default=default, tooltip=tooltip)
        label.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        row = QHBoxLayout()
        row.setSpacing(10)
        row.addWidget(label)
        row.addStretch()
        row.addWidget(control)
        fields.addRow(row)
        if control.focusPolicy() == Qt.FocusPolicy.NoFocus:
            control = label
        self._index(title, control, fallback or label, keywords=keywords)
        self._rule(fields)

    def _rule(self, fields):
        rule = QFrame(objectName="prefRowRule")
        rule.setFixedHeight(1)
        fields.addRow(rule)

    def _check(self, fields, title, key, *, tooltip=None):
        field = PreferenceSwitch(title, tooltip)
        field.setChecked(getattr(self.settings, key))
        field.toggled.connect(partial(self._set, key))
        self._field(fields, title, field, tooltip=tooltip)
        return field

    def _choice(self, fields, title, key, choices):
        control = _combo(choices, getattr(self.settings, key))
        control.currentIndexChanged.connect(lambda: self._set(key, control.currentData()))
        self._field(fields, title, control)
        return control

    def _general(self, panel):
        appearance = self._group(panel, "Appearance")
        self.appearance = AppearanceSelector(self.settings.light_mode)
        self.dark_mode, self.light_mode = self.appearance.buttons
        for button in self.appearance.buttons:
            self._index(button.text(), button, keywords="appearance theme")
        self.appearance.changed.connect(partial(self._set, "light_mode"))
        appearance.addRow(self.appearance)
        appearance.setAlignment(self.appearance, Qt.AlignmentFlag.AlignLeft)
        startup = self._group(panel, "Startup")
        self.remember_tool = self._check(startup, "Remember last-used tool", "remember_tool")
        history = self._group(panel, "History")
        self.undo_steps = _PreferenceNumber()
        self.undo_steps.setRange(1, MAX_MANUAL_UNDO_STEPS)
        self.undo_steps.setValue(self.settings.manual_undo_limit)
        self.undo_steps.setKeyboardTracking(False)
        self.undo_steps.valueChanged.connect(partial(self._set, "manual_undo_limit"))
        self._field(
            history, "Undo steps per photo", self.undo_steps, default=WorkspaceSettings.manual_undo_limit,
            tooltip="How many manual undo steps each photo retains",
        )
        self.checkpoints = _PreferenceNumber()
        self.checkpoints.setRange(1, 10)
        self.checkpoints.setValue(self.settings.analysis_checkpoints)
        self.checkpoints.setKeyboardTracking(False)
        self.checkpoints.valueChanged.connect(partial(self._set, "analysis_checkpoints"))
        self._field(
            history, "Analysis checkpoints", self.checkpoints, default=WorkspaceSettings.analysis_checkpoints,
            tooltip="How many earlier analysis results you can return to",
        )
        history.addRow(_note("Checkpoints let you return to earlier analysis results."))
        review = self._group(panel, "Review")
        self.advance = self._check(review, "Advance on approval", "auto_advance")

    def _performance(self, panel):
        memory = self._group(panel, "Memory")
        total_bytes = psutil.virtual_memory().total

        def format_budget(percent):
            cap = preview_cache_cap(total_bytes, percent) / 1024**3
            return f"{percent}% · {cap:.1f} GB"

        self.cache_budget = _slider(memory, "Preview cache limit", 15, 90, self.settings.cache_budget_percent,
                                    default=WorkspaceSettings.cache_budget_percent,
                                    format_value=format_budget, value_width=116)
        self.cache_budget.valueChanged.connect(partial(self._set, "cache_budget_percent"))
        self._index("Preview cache limit", self.cache_budget, keywords="memory use budget")
        self._rule(memory)
        memory.addRow(_note("Available memory can lower the limit. A larger cache can speed up revisiting photos. "
                            "A smaller cache leaves more memory for Lightroom Classic. "
                            "This setting doesn’t speed up rendering or export."))

    def _scratch(self, root, panel):
        root = Path(root or gettempdir()).resolve()
        volume = QStorageInfo(str(root))
        self._session_root = root
        paths = {SESSION_DISK: volume.displayName() or "Session disk"}
        for mounted in QStorageInfo.mountedVolumes():
            path = Path(mounted.rootPath())
            if (mounted.isReady() and not mounted.isReadOnly() and mounted.device() != volume.device()
                    and (path.parent == Path("/Volumes") or path.drive)):
                paths[str(path.resolve())] = mounted.displayName() or path.name
        self._disk_labels = paths
        self._load_volumes()
        panel.addWidget(_note("Enable scratch disks and set their priority. New artifacts use the first enabled disk with room."))
        self.disks = QTableWidget(0, 3)
        enable_wheel_scrolling(self.disks)
        self.disks.setObjectName("prefScratchDisks")
        self.disks.setItemDelegate(_ScratchVolumeRow(self.disks))
        self.disks.setShowGrid(False)
        self.disks.horizontalHeader().setHighlightSections(False)
        self.disks.verticalHeader().setDefaultSectionSize(29)
        self.disks.setAccessibleName("Scratch volumes")
        self.disks.setHorizontalHeaderLabels(["Use", "Volume", "Free"])
        self.disks.horizontalHeaderItem(0).setData(Qt.ItemDataRole.AccessibleTextRole, "Use Scratch Disk")
        self.disks.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.disks.setColumnWidth(0, 45)
        self.disks.setColumnWidth(2, 95)
        self.disks.verticalHeader().hide()
        self.disks.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.disks.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.disks.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.disks.setMinimumHeight(125)
        panel.addWidget(self.disks, 1)
        self._index("Scratch volumes", self.disks, keywords="enable scratch disks use volume free")

        order = QHBoxLayout()
        order.addStretch()
        order.addWidget(_note("Move selected disk"))
        self.disk_up = QPushButton()
        self.disk_down = QPushButton()
        for button, label, symbol, tooltip, offset in (
            (self.disk_up, "Move Disk Up", "scratch_move_up", "Raise the selected disk’s priority", -1),
            (self.disk_down, "Move Disk Down", "scratch_move_down", "Lower the selected disk’s priority", 1),
        ):
            button.setAccessibleName(label)
            button.setToolTip(tooltip)
            set_tool_icon(self, button, symbol)
            button.setIconSize(QSize(16, 16))
            button.clicked.connect(partial(self._move_volume, offset))
            order.addWidget(button)
            self._index(label, button, self.disks, keywords="priority order")
        panel.addLayout(order)
        panel.addWidget(_note("Changes apply to the next scratch reservation. Existing files stay on their original disk."))
        self.disks.itemChanged.connect(self._toggle_volume)
        self.disks.itemSelectionChanged.connect(self._sync_disk_buttons)
        self._display_volumes(0)

    def _load_volumes(self):
        self._volumes = list(self.settings.scratch_volumes or (ScratchVolume(SESSION_DISK),))
        existing = {volume.identity for volume in self._volumes}
        self._volumes.extend(ScratchVolume(path, False) for path in self._disk_labels if path not in existing)

    def _display_volumes(self, selection):
        self.disks.blockSignals(True)
        self.disks.setRowCount(len(self._volumes))
        for row, volume in enumerate(self._volumes):
            enabled = QTableWidgetItem()
            enabled.setFlags(enabled.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            enabled.setCheckState(Qt.CheckState.Checked if volume.enabled else Qt.CheckState.Unchecked)
            enabled.setData(Qt.ItemDataRole.AccessibleTextRole, "Use Scratch Disk")
            enabled.setToolTip("Allow this volume to accept new scratch files")
            identity = volume.identity
            label = QTableWidgetItem(self._disk_labels.get(identity, Path(identity).name or identity))
            path = self._session_root if identity == SESSION_DISK else Path(identity)
            label.setData(Qt.ItemDataRole.AccessibleDescriptionRole, f"Scratch volume path: {path}")
            label.setToolTip(str(path))
            free = "Offline"
            if identity in self._disk_labels:
                try:
                    free = f"{disk_usage(path).free / 1_000_000_000:.1f} GB"
                except OSError:
                    pass
            self.disks.setItem(row, 0, enabled)
            self.disks.setItem(row, 1, label)
            self.disks.setItem(row, 2, QTableWidgetItem(free))
        self.disks.selectRow(selection)
        self.disks.blockSignals(False)
        self._sync_disk_buttons()

    def _sync_disk_buttons(self):
        row = self.disks.currentRow()
        self.disk_up.setEnabled(row > 0)
        self.disk_down.setEnabled(0 <= row < len(self._volumes) - 1)

    def _move_volume(self, offset):
        row = self.disks.currentRow()
        target = row + offset
        if row >= 0 and 0 <= target < len(self._volumes):
            self._volumes.insert(target, self._volumes.pop(row))
            self._display_volumes(target)
            self._set("scratch_volumes", tuple(self._volumes))

    def _toggle_volume(self, item):
        if item.column() == 0:
            row = item.row()
            self._volumes[row] = ScratchVolume(self._volumes[row].identity, item.checkState() == Qt.CheckState.Checked)
            self._set("scratch_volumes", tuple(self._volumes))

    def _brushes(self, panel):
        fields = self._group(panel, "Brush defaults")
        self.center_mark = self._check(fields, "Show center mark", "show_center_mark")
        self.color = AnchoredComboBox()
        palette = dict(COLORS)
        if self.settings.overlay_color not in palette:
            palette[self.settings.overlay_color] = self.settings.overlay_color
        for color, name in palette.items():
            swatch = QPixmap(40, 40)
            swatch.setDevicePixelRatio(2)
            swatch.fill(Qt.GlobalColor.transparent)
            with QPainter(swatch) as painter:
                bounds = QRectF(0, 0, 20, 20)
                if color in COLORS:
                    paint_tool_symbol(painter, f"overlay_{color[1:]}", bounds, color)
                else:
                    painter.fillRect(bounds.adjusted(3, 3, -3, -3), QColor(color))
            self.color.addItem(QIcon(swatch), name, color)
            self.color.setItemData(self.color.count() - 1, f"Use {name.lower()} for brush paint previews",
                                   Qt.ItemDataRole.ToolTipRole)
        self.color.setCurrentIndex(self.color.findData(self.settings.overlay_color))
        self.color.currentIndexChanged.connect(lambda: self._choose_color(self.color.currentData()))
        self._field(fields, "Overlay color", self.color)
        self.opacity = self._choice(fields, "Overlay opacity", "overlay_opacity",
                                    [(value, f"{value}%") for value in (25, 50, 75, 100)])
        self.sample = _BrushSample(self.settings)
        self._field(fields, "Preview", self.sample, keywords="brush overlay")
        self.opacity.currentIndexChanged.connect(self.sample.update)
        self.center_mark.toggled.connect(self.sample.update)

    def _choose_color(self, color):
        self._set("overlay_color", color)
        self.sample.update()

    def _shortcuts(self, panel):
        primary = {
            "crop": "Crop and Expand",
            "last_brush": "Last selection brush", "cycle_brushes": "Cycle selection brushes",
            "smooth_brush": TOOL_NAMES["smooth"], "remove_brush": TOOL_NAMES["remove"],
            "eraser_brush": TOOL_NAMES["eraser"], "overlay": "Show/hide selection",
            "selection_display": "Switch selection display",
            "last_lasso": "Lasso", "cycle_lassos": "Cycle lassos",
            "apply_strokes": "Apply strokes", "undo": "Undo", "redo": "Redo",
            "toggle_approval": "Toggle approval",
            "save_approved": "Save Approved to Lightroom",
        }
        self._key_buttons = {}
        editing = ("undo", "redo", "toggle_approval", "save_approved")
        for name, commands in (("Tools", tuple(command for command in primary if command not in editing)),
                               ("Editing", tuple(command for command in editing if command in self.settings.shortcuts))):
            group = self._group(panel, name)
            for action in commands:
                button = QPushButton()
                button.setToolTip(f"Change the shortcut for {primary[action].lower()}")
                button.clicked.connect(partial(self._edit_binding, action))
                self._key_buttons[action] = button
                self._field(group, primary[action], button, keywords="shortcut")
                button.setAccessibleName(f"{primary[action]} Shortcut")
        fields = self._group(panel, "Assign shortcut")
        actions = dict.fromkeys(action for action in (*primary, *self.settings.shortcuts)
                                if action in self.settings.shortcuts)
        labels = {**primary, "preferences": "Open Settings", "fullscreen": "Toggle Full Screen"}
        self.command = _combo(((action, labels.get(action, action.replace("_", " ").capitalize()))
                               for action in actions), "last_brush")
        self.shortcut = QKeySequenceEdit()
        self.shortcut.setMaximumSequenceLength(1)
        self._field(fields, "Command", self.command, keywords="assign shortcut")
        self.current_keys = AnchoredComboBox()
        self.current_keys.setAccessibleName("Assigned shortcuts")
        self.current_keys.currentIndexChanged.connect(self._select_key)
        self.remove_key = QPushButton("Remove")
        self.remove_key.clicked.connect(self._remove_binding)
        current = QHBoxLayout()
        current.setSpacing(6)
        current.addWidget(self.current_keys, 1)
        current.addWidget(self.remove_key)
        fields.addRow("Assigned", current)
        self._index("Assigned shortcuts", self.current_keys)
        self._index("Remove shortcut", self.remove_key, self.current_keys)
        self._rule(fields)
        self._field(fields, "New shortcut", self.shortcut)
        self.shortcut_help = _note("")
        fields.addRow(self.shortcut_help)
        self.shortcut_error = _note("")
        self.shortcut_error.setObjectName("shortcutError")
        fields.addRow(self.shortcut_error)
        assign = QPushButton("Replace Selected")
        assign.clicked.connect(self._rebind)
        self.add_key = QPushButton("Add Shortcut")
        self.add_key.clicked.connect(lambda: self._rebind(add=True))
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        buttons.addWidget(self.add_key)
        buttons.addWidget(assign)
        fields.addRow(buttons)
        self._index("Add Shortcut", self.add_key)
        self._index("Replace Selected", assign, keywords="shortcut")
        self.command.currentIndexChanged.connect(self._show_binding)
        self._show_binding()

    def _edit_binding(self, action):
        self.command.setCurrentIndex(self.command.findData(action))
        self.shortcut.setFocus()
        scroll = self.stack.currentWidget()
        # The command change can reflow its help text and resize the scroll area.
        QTimer.singleShot(0, self, partial(scroll.ensureWidgetVisible, self.add_key, 0, 28))

    def _select_key(self, index):
        if index >= 0:
            self.shortcut.setKeySequence(QKeySequence(self.current_keys.itemData(index)))
            self.shortcut_error.clear()

    def _show_binding(self):
        def label(key):
            return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)
        for action, button in self._key_buttons.items():
            button.setText(", ".join(map(label, self.settings.shortcuts[action])))
        keys = self.settings.shortcuts[self.command.currentData()]
        self.current_keys.clear()
        for key in keys:
            self.current_keys.addItem(label(key), key)
        self.remove_key.setEnabled(len(keys) > 1)
        self.shortcut_help.setText("Current keys · " + ", ".join(map(label, keys)))
        self.shortcut_error.clear()

    def _remove_binding(self):
        keys = list(self.settings.shortcuts[self.command.currentData()])
        if len(keys) > 1:
            keys.pop(self.current_keys.currentIndex())
            self._save_binding(keys)

    def _rebind(self, checked=False, *, add=False):
        keys = list(self.settings.shortcuts[self.command.currentData()])
        key = self.shortcut.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
        if add or not keys:
            keys.append(key)
        else:
            keys[self.current_keys.currentIndex()] = key
        self._save_binding(keys)

    def _save_binding(self, keys):
        action = self.command.currentData()
        try:
            bindings = rebind(self.settings.shortcuts, action, keys)
        except ValueError as error:
            self.shortcut_error.setText(str(error))
            return
        if self._assign_shortcut is None:
            self._set("shortcuts", bindings)
        else:
            self._assign_shortcut(action, tuple(keys))
        self._show_binding()

    def _export(self, photos, root, panel):
        lightroom = self._group(panel, "Lightroom Classic")
        self.cleanup = self._check(lightroom, "Clean up after Lightroom import", "cleanup_after_import")
        lightroom.addRow(_note("Remove temporary transfers for confirmed imports when the session ends. Keep for Later preserves working files."))
        fields = self._group(panel, "File defaults")
        self.export = FormatControls(self.settings.export_defaults, photos=photos, scratch=root, parent=self)
        self.export.changed.connect(lambda: self._set("export_defaults", self.export.settings()))
        fields.addRow(self.export)
        for control in (self.export.codec, self.export.bits, self.export.compression, self.export.color_space):
            self._index(control.accessibleName(), control, self.export.codec)
        self._index("JPEG quality", self.export.quality, self.export.codec)
        self.export.size.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._index("File size", self.export.size, keywords="JPEG estimated average")
