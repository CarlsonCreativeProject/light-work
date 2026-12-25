"""Connect the Light Work review workspace to a Lightroom session."""

import json
import shutil
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
from PySide6.QtCore import QEvent, QItemSelectionModel, QRectF, QSize, QSignalBlocker, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QFontMetrics, QImage, QKeySequence, QPainter, QTransform
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QLineEdit,
    QPlainTextEdit,
    QScrollArea,
    QTextEdit,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QGridLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .dropdowns import AnchoredComboBox
from . import delivery, presets, recovery, worker
from .actions import RETOUCH_ENTRY_ACTIONS, event_key, rebind, route
from .analysis import DEFAULT_QUALITY
from .crop import CropEditor
from .display import preview_in_transfer_folder, to_display
from .composition import Frame, SETTING_GROUPS, replay, transferable
from .history import edits_for
from .lasso_preview import prepare_lasso
from .numeric import NumericLabel
from .preferences import BRUSHES, LASSOS, Preferences
from .preferences_dialog import ExportOptions as _ExportOptions, PreferencesDialog
from .progress import ExportProgress, IntakeEstimate, ProcessingProgress, STEPS
from .progress_ui import ProcessingBar
from .refine import POLYGON_REPLACE_VERSION
from .review import (
    approval_keys, can_perform_import_processing, can_revert_original, can_stop_initial,
    displayed_result, is_plain_original, save_snapshot,
)
from .scheduler import SessionQueue, load_manifest
from .scrolling import enable_wheel_scrolling
from .strokes import DraftKey, EDIT_KINDS, PendingStrokes
from .smooth_preview import SmoothPreview
from .theme import DARK, ThemeCheckBox, apply_theme, segmented_control, theme_for
from .tool_icons import set_tool_icon
from .updates import Updates
from .version import BUILD, VERSION
from .views import (
    CARD, PHOTO_ID, THUMBNAIL_DEFAULT_COLUMNS, THUMBNAIL_MAX_COLUMNS, THUMBNAIL_PREVIEW_EDGES,
    ApprovalButton, BackgroundDialog, CardDelegate, ElidedLabel, FrameDialog,
    LassoFeedback, PhotoGrid, PreviewCache, RefinementTicket, RetouchCanvas, SurfaceDialog,
)

from .workspace import TOOL_NAMES, RetouchControls, action_button, shortcut_hint, shortcut_tooltip

FILTERS = (
    "All photos", "Pending", "Needs Review", "Approved", "Edited", "Failed",
    "Exported", "Exporting", "Failed Delivery",
)
_SAVE_APPROVED = "Save Approved to Lightroom"
_GRID_HISTORY_COMMANDS = {
    "revert_original": "Revert to Original",
    "perform_import_processing": "Perform Import Processing",
}
_SHORTCUT_DESCRIPTIONS = {
    "grid": "Browse the session’s photo thumbnails",
    "retouch": "Open the active photo for editing",
    "crop": "Reframe or extend the backdrop",
    "previous": "Go to the previous photo",
    "next": "Go to the next photo",
    "fit": "Fit the whole photo in the window",
    "actual_pixels": "View at 100%",
    "before_after": "Compare with the starting rendition",
}


@dataclass
class _StrokeSubmission:
    key: DraftKey
    strokes: tuple
    master: str
    following: deque = field(default_factory=deque)
    undo_after: int = 0
    open_crop: bool = False
    rolling_back: bool = False
    error: str | None = None


@dataclass
class _GridHistoryGroup:
    command: str
    checkpoints: dict[str, tuple[int, int]]


@dataclass
class _GridHistoryRequest:
    group: _GridHistoryGroup
    revisions: dict[str, int]
    redo: bool | None = None
    reverse_when_ready: bool = False


@dataclass
class _Delivery:
    job: dict
    attempt_id: str
    future: Future | None = None
    final: Path | None = None
    request: dict | None = None
    wait_until: float = 0.0
    error: str | None = None
    finished: bool = False


class _WindowHeader(QWidget):
    """Let the system move the window when a press reaches the empty header."""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.window().windowHandle().startSystemMove():
            event.accept()
            return
        super().mousePressEvent(event)


class _Wordmark(QLabel):
    """Center the mark and lettering together, including during theme switches."""

    def __init__(self):
        super().__init__("Light Work")
        self.setAccessibleName(self.text())
        self.setFont(self._lettering())
        self._scaled_mark = None
        self._marks = {
            dark: QImage(str(Path(__file__).with_name(f"lightwork-{color}.png")))
            for dark, color in ((True, "white"), (False, "black"))
        }

    def _lettering(self):
        font = self.font()
        font.setPixelSize(19)
        font.setWeight(QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.26)
        font.setWordSpacing(0.86)
        return font

    def lockup_width(self):
        return QFontMetrics(self._lettering()).horizontalAdvance(self.text()) + 25

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setFont(self._lettering())
        dark = theme_for(self) is DARK
        mark = self._marks[dark]
        inset = 23 if not mark.isNull() else 0
        left = (self.width() - painter.fontMetrics().horizontalAdvance(self.text()) - inset) / 2
        if inset:
            ratio = painter.device().devicePixelRatioF()
            pixels = round(18 * ratio)
            key = (dark, ratio)
            if self._scaled_mark is None or self._scaled_mark[0] != key:
                scaled = mark.scaled(pixels, pixels, Qt.AspectRatioMode.IgnoreAspectRatio,
                                     Qt.TransformationMode.SmoothTransformation)
                scaled.setDevicePixelRatio(ratio)
                self._scaled_mark = key, scaled
            x = round(left * ratio) / ratio
            y = round((self.height() * ratio - pixels) / 2) / ratio
            painter.drawImage(QRectF(x, y, pixels / ratio, pixels / ratio), self._scaled_mark[1])
        painter.setPen(QColor("#ffffff" if dark else "#232325"))
        painter.drawText(QRectF(left + inset, 0, self.width(), self.height()),
                         Qt.AlignmentFlag.AlignVCenter, self.text())
        painter.end()


class ReviewWindow(QMainWindow):
    _refinement_ready = Signal(object)

    def __init__(self, root: Path, *, recovered=None, token=None):
        super().__init__()
        self.setWindowTitle("Light Work")
        self._unified_header = (QApplication.platformName() == "cocoa"
                                and hasattr(Qt.WindowType, "ExpandedClientAreaHint")
                                and hasattr(Qt.WindowType, "NoTitleBarBackgroundHint"))
        if self._unified_header:
            self.setWindowFlags(self.windowFlags() | Qt.WindowType.ExpandedClientAreaHint
                                | Qt.WindowType.NoTitleBarBackgroundHint)
            self.setAttribute(Qt.WidgetAttribute.WA_ContentsMarginsRespectsSafeArea, False)
        # Match the original macOS Retouch minimum in both views.
        self.setMinimumWidth(581)
        self.resize(1120, 740)
        self.preferences = Preferences()
        self.workspace_settings = self.preferences.load()
        self.bindings = self.workspace_settings.shortcuts
        self._was_maximized = False
        self._auto_advance = self.workspace_settings.auto_advance
        self._export_settings = self.preferences.session_export_defaults(self.workspace_settings)
        self._has_session_export_override = False
        self._export_options_dialog = None
        self.shortcut_dialog = None
        self.state = {}
        self.active_id = None
        self.review_subset = []
        self.current_view = "Grid"
        self._navigating_retouch = False
        self._retouch_preview_failed = False
        self._subject_priority = None
        self._items = {}
        self._deferred_grid_activity = set()
        self._processing = ProcessingProgress()
        self._processing_queue_generation = 0
        self._processing_queue_members = {}
        self._revision_requests = {}
        self._grid_undo = []
        self._grid_redo = []
        self._grid_history_request = None
        self._crop_request = None
        self._crop_wait = None
        self._crop_cards = {}
        self.pending_strokes = PendingStrokes()
        self._submitted_strokes = {}
        self._brush_display_revision = None
        self._restored_stroke_errors = {}
        self._local_previews = {}
        self._selection_previews = {}
        self._loading_cards = {}
        self._outline_displayed_path = None
        self._last_painted_master = None
        self._approval_feedback = None
        self._paused = False
        self._storage_wait = None
        self._host_error = None
        self._deliveries = {}
        self._latest_receipts = {}
        self._export_progress = None
        self._root = Path(root).resolve()
        self._managed = (self._root / "host-session").is_file()
        self._token = token
        self._close_dialog = None
        self._discard_confirmed = False
        self._keep_for_later = False
        self._recovered_finals = {
            (row["job"]["session_id"], row["job"]["photo_id"], row["job"]["revision"]): row["final"]
            for row in recovered or () if row["status"] == "pending_import"
        }
        self._refine_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-refine")
        self._remove_check_started = False
        self._refine_futures = {}
        self._refinement_ready.connect(self._poll_refinement, Qt.ConnectionType.QueuedConnection)
        self._delivery_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-delivery")
        self._delivery_timer = QTimer(self, interval=200)
        self._delivery_timer.timeout.connect(self._poll_delivery)
        self._delivery_timer.start()

        self._catalog_name = None
        self._initial_unsaved_count = None
        self._intake_eta = IntakeEstimate()
        try:
            manifest = load_manifest(root)
            self._cleanup_session = manifest.get("background_default") == "cleanup"
            self._initial_id = manifest["selection"][manifest["active_index"]]["photo_id"]
            self._catalog_name = Path(manifest["catalog_id"]).name
            self._initial_unsaved_count = (
                len(manifest["selection"]) if recovered is None else
                sum(row["status"] != "saved" for row in recovered)
            )
            if recovered is None:
                self._intake_eta = IntakeEstimate(photo["photo_id"] for photo in manifest["selection"])
        except (OSError, TypeError, ValueError):
            self._cleanup_session = False
            self._initial_id = None

        self.cache = PreviewCache(self, budget_percent=self.workspace_settings.cache_budget_percent)
        self.cache.updated.connect(self._preview_ready)
        self._build_workspace()
        self._build_actions()
        self.processing_bar = ProcessingBar()
        self.processing_bar.completion_dismissed.connect(self._summary)
        self.processing_bar.setFixedSize(200, 5)
        self.intake_eta = QLabel(objectName="footerText")
        self.intake_eta.setMinimumWidth(104)
        self.intake_eta.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.intake_eta.hide()
        self._intake_timer = QTimer(self, interval=1000)
        self._intake_timer.timeout.connect(self._update_intake_eta)
        self._footer_trailing.insertWidget(0, self.queue_controls)
        self._footer_trailing.insertWidget(1, self.processing_bar)
        self._footer_trailing.insertWidget(2, self.intake_eta)
        # Keep QStatusBar's timed-message API and present its messages in the footer.
        self.statusBar().hide()
        apply_theme(self, light_mode=self.workspace_settings.light_mode)
        self._sync_actions()
        geometry = self.preferences.settings.value("workspace/geometry")
        if geometry:
            self.restoreGeometry(geometry)
        self._restore_thumbnail_columns()
        QApplication.instance().installEventFilter(self)
        QApplication.instance().focusChanged.connect(self._numeric_focus_changed)
        self.queue_controls.hide()
        self.processing_bar.show_progress(("opening",), None, 1, "Opening Lightroom session")

        queue_options = {} if recovered is None else {"recovered": recovered}
        self.controller = SessionQueue(root, self, **queue_options)
        self.controller.state_changed.connect(self._update_state)
        self.controller.activity.connect(self._update_activity)
        self.controller.revision_acknowledged.connect(self._revision_acknowledged)
        self.controller.session_error.connect(self._show_error)
        self.controller.start()

    def _build_workspace(self):
        shell = QWidget()
        shell_layout = QVBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        self.setCentralWidget(shell)

        top = _WindowHeader() if self._unified_header else QWidget()
        top.setObjectName("workspaceHeader")
        top.setMinimumHeight(52 if self._unified_header else 49)
        shell_layout.addWidget(top)
        self.header = self._centered_row(top, (10, 6, 10, 6))
        self.header.setColumnStretch(0, 0)
        self.header.setColumnStretch(1, 1)
        self.header.setColumnStretch(2, 0)
        self.grid_title = _Wordmark()
        self.header.addWidget(self.grid_title, 0, 1)
        self.detail_title = QWidget()
        title = QHBoxLayout(self.detail_title)
        title.setContentsMargins(0, 0, 0, 0)
        self.photo_name = ElidedLabel()
        self.photo_name.setObjectName("photoName")
        self.photo_name.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.addWidget(self.photo_name, 1)
        self.header.addWidget(self.detail_title, 0, 1)
        self.detail_title.hide()
        self.stack = QStackedWidget()
        shell_layout.addWidget(self.stack, 1)

        self.grid_page = QWidget()
        layout = QVBoxLayout(self.grid_page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        grid_strip = QWidget()
        grid_strip.setObjectName("optionContents")
        self.grid_controls = QHBoxLayout(grid_strip)
        self.grid_controls.setContentsMargins(12, 5, 12, 5)
        self.grid_controls.addWidget(QLabel("Filter Photos"))
        self.filter = AnchoredComboBox()
        self.filter.setAccessibleName("Filter Photos")
        self.filter.setToolTip("Filter Photos")
        self.filter.addItems(FILTERS)
        for index in range(1, self.filter.count()):
            self.filter.model().item(index).setEnabled(False)
        self.filter.currentTextChanged.connect(self._apply_filter)
        self.grid_controls.addWidget(self.filter)
        self.grid_controls.addStretch()
        self.thumb_size = QSlider(Qt.Orientation.Horizontal)
        self.thumb_size.setAccessibleName("Thumbnail Size")
        self.thumb_size.setRange(0, THUMBNAIL_MAX_COLUMNS - 1)
        self.thumb_size.setPageStep(1)
        self.thumb_size.setValue(THUMBNAIL_MAX_COLUMNS - THUMBNAIL_DEFAULT_COLUMNS)
        self.thumb_size.setFixedWidth(168)
        self.thumb_size.valueChanged.connect(self._resize_cards)
        thumbnail_label = NumericLabel("Thumbnail Size", self.thumb_size,
                                       reset=lambda: self.thumb_size.setValue(
                                           THUMBNAIL_MAX_COLUMNS - THUMBNAIL_DEFAULT_COLUMNS))
        self.grid_controls.addWidget(thumbnail_label)
        self.grid_controls.addWidget(self._thumbnail_size_icon(12))
        self.grid_controls.addWidget(self.thumb_size)
        self.grid_controls.addWidget(self._thumbnail_size_icon(16))
        grid_options = QScrollArea()
        enable_wheel_scrolling(grid_options, horizontal_wheel=True)
        grid_options.setObjectName("toolOptions")
        grid_options.setWidgetResizable(True)
        grid_options.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        grid_options.setWidget(grid_strip)
        grid_options.setFixedHeight(39)
        scrollbar = grid_options.horizontalScrollBar()
        scrollbar.rangeChanged.connect(lambda low, high: grid_options.setFixedHeight(
            39 + (scrollbar.sizeHint().height() if high > low else 0)
        ))
        layout.addWidget(grid_options)

        self.grid = PhotoGrid()
        self.thumb_size.sliderPressed.connect(self.grid.begin_card_resize)
        self.thumb_size.sliderReleased.connect(self.grid.end_card_resize)
        self.grid.setAccessibleName("Photo grid")
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setUniformItemSizes(True)
        self.grid.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid.setItemDelegate(CardDelegate(self.cache, self.grid))
        self.grid.currentItemChanged.connect(self._grid_current)
        self.grid.itemSelectionChanged.connect(self._sync_actions)
        self.grid.itemDoubleClicked.connect(self._inspect_card)
        self.grid.approval_clicked.connect(self._toggle_grid_approval)
        self._resize_cards(self.thumb_size.value())
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.grid, 1)
        self.stack.addWidget(self.grid_page)

        self.detail = QWidget()
        self.detail.setObjectName("detail")
        layout = QVBoxLayout(self.detail)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = RetouchCanvas()
        self.retouch = RetouchControls(self.workspace_settings, brush_size_drag=self.canvas.brush_size_for_drag)
        layout.addWidget(self.retouch.strip)

        stage = QHBoxLayout()
        stage.setSpacing(0)
        stage.addWidget(self.retouch.rail)
        self.canvas.outline_prepared.connect(self._refresh_detail)
        self.canvas.set_surround_color(self.workspace_settings.retouch_surround)
        self.canvas.surround_color_changed.connect(self._set_retouch_surround)
        self._set_brush_appearance()
        self._selection_visible = self.retouch.mode == "refine"
        self.canvas.setAccessibleName("Photo preview")
        self.smooth_preview = SmoothPreview(self.canvas)
        self.canvas.brush_finished.connect(self._record_stroke)
        self.canvas.brush_preview_changed.connect(self._sync_gestures)
        self.canvas.selection_ready.connect(self._sync_draft_controls)
        self.canvas.selection_finished.connect(self._record_lasso)
        self.canvas.brush_adjusted.connect(self._adjust_brush)
        self.retouch.tool_leaving.connect(self._leave_retouch_tool)
        self.retouch.tool_changed.connect(self._gesture_tool_changed)
        self.retouch.selection_reactivated.connect(self._show_selection)
        self.retouch.selection_visibility_requested.connect(self._toggle_selection)
        self.retouch.apply_requested.connect(self._apply_gesture)
        self.retouch.selection_display.currentIndexChanged.connect(self._selection_display_changed)
        self.retouch.options_changed.connect(self._sync_gestures)
        stage.addWidget(self.canvas, 1)
        layout.addLayout(stage, 1)
        self.stack.addWidget(self.detail)
        self._build_footer(shell_layout)

    def _build_footer(self, shell_layout):
        footer = QWidget(objectName="workspaceFooter")
        footer.setMinimumHeight(38)
        self._footer = self._centered_row(footer, (12, 4, 12, 4))
        self._footer.setColumnStretch(1, 2)
        self.grid_counts = ElidedLabel(show_tooltip=False)
        self.grid_counts.setObjectName("footerText")
        self._footer.addWidget(self.grid_counts, 0, 0, Qt.AlignmentFlag.AlignLeft)
        self.zoom_group = QWidget()
        zoom_controls = QHBoxLayout(self.zoom_group)
        zoom_controls.setContentsMargins(0, 0, 0, 0)
        zoom_controls.setSpacing(8)
        segment, segments = segmented_control()
        zoom_controls.addWidget(segment)
        self.fit = QPushButton("Fit", checkable=True)
        set_tool_icon(self, self.fit, "fit")
        self.fit.setIconSize(QSize(14, 14))
        self.fit.clicked.connect(lambda: self.canvas.fit(animate=True))
        segments.addWidget(self.fit)
        self.zoom = QPushButton("—", checkable=True)
        self.zoom.setAccessibleName("Actual Pixels (100%)")
        self.zoom.clicked.connect(lambda: self.canvas.actual_pixels(animate=True))
        segments.addWidget(self.zoom)
        zoom_controls.addWidget(self._divider())
        self.before = QPushButton("Before", checkable=True)
        set_tool_icon(self, self.before, "compare")
        self.before.setIconSize(QSize(15, 15))
        self.before.toggled.connect(self._refresh_detail)
        zoom_controls.addWidget(self.before)
        self.canvas.zoom_changed.connect(self._show_zoom_state)
        self.canvas.displayed_path_changed.connect(self._sync_inspection_actions)
        self.canvas.zoom_changed.connect(self._sync_inspection_actions)
        self._show_zoom_state(True)
        for button in (self.before, self.fit, self.zoom):
            button.setProperty("photoControl", True)
        self._footer.addWidget(self.zoom_group, 0, 0, Qt.AlignmentFlag.AlignLeft)

        self.nav_group = QWidget()
        nav = QHBoxLayout(self.nav_group)
        nav.setContentsMargins(0, 0, 0, 0)
        nav.setSpacing(4)
        self.prev = self._navigation_button("previous", "Previous photo")
        self.prev.clicked.connect(lambda: self._step(-1))
        nav.addWidget(self.prev)
        self.position = QLabel(objectName="footerText")
        self.position.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav.addWidget(self.position)
        self.next = self._navigation_button("next", "Next photo")
        self.next.clicked.connect(lambda: self._step(1))
        nav.addWidget(self.next)
        trailing = QWidget()
        self._footer_trailing = QHBoxLayout(trailing)
        self._footer_trailing.setContentsMargins(0, 0, 0, 0)
        self._footer_trailing.setSpacing(8)
        self._footer_trailing.addWidget(self.nav_group)
        self._footer.addWidget(trailing, 0, 2, Qt.AlignmentFlag.AlignRight)

        self.photo_metadata = QWidget()
        metadata = QHBoxLayout(self.photo_metadata)
        metadata.setContentsMargins(0, 0, 0, 0)
        self.photo_status = QLabel(objectName="reviewState")
        self.photo_status.setTextFormat(Qt.TextFormat.PlainText)
        metadata.addWidget(self.photo_status)
        self._footer.addWidget(self.photo_metadata, 0, 1, Qt.AlignmentFlag.AlignCenter)
        self._footer_status = ElidedLabel()
        self._footer_status.setObjectName("footerText")
        self._footer_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._footer_status.hide()
        self._footer.addWidget(self._footer_status, 0, 1)
        self._update_notice = ""
        self._update_notice_timer = QTimer(self, singleShot=True)
        self._update_notice_timer.timeout.connect(self._clear_update_notice)
        self.statusBar().messageChanged.connect(self._status_message_changed)
        shell_layout.addWidget(footer)

    def _announce_update(self, version):
        self._update_notice = version
        self._status_message_changed(self.statusBar().currentMessage())

    def _clear_update_notice(self):
        self._update_notice = ""
        self._status_message_changed(self.statusBar().currentMessage())

    def _status_message_changed(self, message):
        # Keep the notice separate from Lightroom's transient status messages.
        if not message and self._update_notice:
            message = f"Light Work {self._update_notice} available · Help → Check for Updates"
            if not self._update_notice_timer.isActive():
                self._update_notice_timer.start(15000)
                self.updates.mark_notified(self._update_notice)
        status = self.statusBar()
        status.setToolTip(message)
        status.setAccessibleDescription(message)
        display = message
        if self._export_progress and self.current_view == "Grid" and not self._storage_wait:
            batch = self._export_progress
            display = f"Exporting · {len(batch.confirmed)} of {batch.total}"
            if self.retry_delivery.isEnabled():
                display += " · Retry Delivery"
            elif batch.failed:
                display += " · Save failed"
            if self.width() < 900:
                display = "Retry Delivery" if self.retry_delivery.isEnabled() else "Exporting"
        self._footer_status.setText(display)
        self._footer_status.setToolTip(message)
        self._footer_status.setAccessibleDescription(message)
        self._footer_status.setVisible(bool(message))
        self._update_photo_metadata_visibility()

    def _update_photo_metadata_visibility(self):
        self.photo_metadata.setVisible(
            self.current_view != "Grid" and self._footer_status.isHidden()
        )

    def _navigation_button(self, icon, description):
        button = QToolButton(accessibleName=description)
        button.setToolTip(description)
        set_tool_icon(self, button, icon)
        button.setIconSize(QSize(15, 15))
        button.setProperty("photoControl", True)
        return button

    def _thumbnail_size_icon(self, size):
        label = QLabel()
        label.setFixedSize(size, size)
        set_tool_icon(self, label, "photo", label_size=size)
        return label

    def _balance_detail_controls(self):
        side_width = (max(self.zoom_group.sizeHint().width(), self.nav_group.sizeHint().width())
                      if self.current_view == "Retouch" else 0)
        for index in (0, 2):
            self._footer.setColumnMinimumWidth(index, side_width)

    @staticmethod
    def _divider():
        divider = QFrame(objectName="viewDivider")
        divider.setFixedSize(1, 17)
        return divider

    @staticmethod
    def _centered_row(widget, margins):
        layout = QGridLayout(widget)
        layout.setContentsMargins(*margins)
        layout.setHorizontalSpacing(10)
        layout.setColumnStretch(0, 1)
        layout.setColumnStretch(2, 1)
        return layout

    def _show_zoom_state(self, fit):
        percent = self.canvas.zoom_percent
        self.fit.setChecked(fit)
        self.zoom.setChecked(not fit)
        text = "—" if percent is None else f"{percent:.0f}%"
        if text != self.zoom.text():
            self.zoom.setText(text)
            description = _SHORTCUT_DESCRIPTIONS["actual_pixels"]
            if percent is not None:
                description = f"{description}. Current zoom {text}"
            self.zoom.setAccessibleDescription(description)
            if hasattr(self, "_footer_trailing"):
                self._balance_detail_controls()

    def _action(self, text, slot, menu=None, checkable=False):
        action = QAction(text, self, checkable=checkable)
        action.triggered.connect(slot)
        if menu is not None:
            menu.addAction(action)
        return action

    def _build_actions(self):
        native_mac = QApplication.platformName() == "cocoa"
        if native_mac:
            from .mac_menu import label_settings_menu, trim_native_menus

            label_settings_menu()
        self.menuBar().setNativeMenuBar(True)
        file, edit, view, help_menu = (
            self.menuBar().addMenu(name) for name in ("File", "Edit", "View", "Help")
        )
        self.save_reviewed = self._action(_SAVE_APPROVED, self._open_save_settings, file)
        self.save_reviewed.setAutoRepeat(False)
        self.export_options = self._action("Export Settings…", self._show_export_settings, file)
        self.retry_delivery = self._action("Retry Delivery", self._retry_deliveries, file)
        self.pause_action = self._action("Pause Queue", self._toggle_pause)
        self.retry = self._action("Retry Photo", lambda: self._submit_active("retry"))
        self.cancel = self._action("Stop Processing", self._stop_processing)
        self.pause_action.setToolTip("Pause the processing queue")
        self.retry.setToolTip("Try processing the active photo again")
        self.cancel.setToolTip("Cancel processing for the active photo")

        if not native_mac:
            file.addSeparator()
        self.shortcut_help = self._action("Settings…", self._show_preferences)
        self.shortcut_help.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.shortcut_help.setShortcuts([QKeySequence(key) for key in self.bindings["preferences"]])
        file.addAction(self.shortcut_help)
        self.undo_action = self._action("Undo", lambda: self._undo_mask_or_workspace(False), edit)
        self.redo_action = self._action("Redo", lambda: self._undo_mask_or_workspace(True), edit)
        self.retouch.set_history_actions(self.undo_action, self.redo_action)
        self.reset_action = self._action("Reset Photo", self._reset_active_photo, edit)
        self.reset_action.setToolTip(self.reset_action.text())
        self.revert_original = self._action("Revert to Original", self._revert_original, edit)
        self.revert_original.setToolTip("Start again from the Lightroom rendition without automatic cleanup")
        self.perform_import_processing = self._action(
            "Perform Import Processing", self._perform_import_processing, edit,
        )
        self.perform_import_processing.setToolTip("Run automatic processing again from the Lightroom rendition")
        edit.addSeparator()
        self.select_all = self._action("Select All", self._select_all, edit)
        self.deselect_all = self._action("Deselect All", self._clear_selection, edit)
        self._action("Clear Selection", self._cancel_gesture, edit)

        self.review_selected = self._action(
            "Review Selected", lambda: self._show_view("Retouch", restart=True),
        )
        self.approve_selected = self._action(
            "Approve Selected", lambda: self._prepare_approval(self._action_ids()),
        )
        self.approve_all = self._action("Approve All", lambda: self._prepare_approval())
        self.detail_approve_action = self._action(
            "Approve", self._toggle_approval, checkable=True,
        )
        self.approve_and_advance = self._action("Approve and Advance", lambda: self._approve_active(True))
        self.mark_review = self._action("Mark as Needs Review", self._mark_review)

        # Old sessions can still edit their frozen reference or replacement.
        self.background_action = None
        if not self._cleanup_session:
            self.background_action = self._action("Background Treatment…", self._open_background_dialog)
        label = "Background Cleanup…" if self._cleanup_session else "Surfaces…"
        self.surface_action = self._action(label, self._open_surface_dialog)
        self.crop_action = self._action("Crop and Expand", self._open_crop)
        self.frame_action = self._action("Frame Photo…", self._open_frame_dialog)
        self.sync_settings = self._action("Synchronize Selected…", self._open_synchronize)
        self.save_preset = self._action("Save Settings Preset…", self._save_preset)
        self.load_preset = self._action("Apply Settings Preset…", self._load_preset)

        group = QActionGroup(self)
        self._header_tabs, tabs = segmented_control()
        self.views = {}
        self._view_tabs = {}
        for name in ("Grid", "Retouch"):
            action = self._action(name, lambda checked, key=name: self._show_view(key), view, checkable=True)
            set_tool_icon(self, action, name.lower())
            group.addAction(action)
            self.views[name] = action
            tab = action_button(action)
            tab.setProperty("workspaceView", True)
            tab.setAccessibleName(name)
            tab.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            tab.setIconSize(QSize(16, 16))
            tabs.addWidget(tab)
            self._view_tabs[name] = tab
        self._header_leading = QWidget()
        leading = QHBoxLayout(self._header_leading)
        leading.setContentsMargins(76 if self._unified_header else 0, 0, 0, 0)
        leading.addWidget(self._header_tabs)
        self.header.addWidget(self._header_leading, 0, 0, Qt.AlignmentFlag.AlignLeft)
        self.views["Grid"].setChecked(True)
        self.previous_photo_action = self._action("Previous Photo", lambda: self._step(-1))
        self.next_photo_action = self._action("Next Photo", lambda: self._step(1))
        view.addSeparator()
        self.before_action = self._action("Before", self.before.toggle, view)
        self.fit_action = self._action("Fit", self.canvas.fit, view)
        self.actual_pixels_action = self._action("Actual Pixels (100%)", self.canvas.actual_pixels, view)
        view.addSeparator()
        self.canvas.populate_surround_menu(view.addMenu("Viewing Background"))
        set_tool_icon(self, self.crop_action, "crop")
        self.crop_button = self.retouch.add_rail_action(self.crop_action)
        self._retouch_shortcut_actions = {
            "crop": (self.crop_action, self.crop_button),
            "previous": (self.previous_photo_action, self.prev),
            "next": (self.next_photo_action, self.next),
            "fit": (self.fit_action, self.fit),
            "actual_pixels": (self.actual_pixels_action, self.zoom),
        }
        view.addSeparator()
        self.fullscreen_action = self._action("Toggle Full Screen", self._toggle_fullscreen, view)
        self.fullscreen_action.setAutoRepeat(False)
        if native_mac:
            for menu in (file, edit, view, help_menu):
                menu.aboutToShow.connect(trim_native_menus)
            QTimer.singleShot(0, self, trim_native_menus)
        self._action("Keyboard Shortcuts…", self._show_shortcuts, help_menu)
        self.updates = Updates(self, help_menu, self.preferences.settings)
        self.updates.available.connect(self._announce_update)
        about = self._action("About Light Work", self._show_about, help_menu)
        about.setMenuRole(QAction.MenuRole.AboutRole)
        self._menu_shortcut_actions = {
            "grid": self.views["Grid"], "retouch": self.views["Retouch"], "before_after": self.before_action,
            "undo": self.undo_action, "redo": self.redo_action, "select_all": self.select_all,
            "clear_selection": self.deselect_all, "fullscreen": self.fullscreen_action,
            "save_approved": self.save_reviewed,
        }
        self._update_view_shortcuts()

        self.grid_header_actions = QWidget()
        actions = QHBoxLayout(self.grid_header_actions)
        actions.setContentsMargins(0, 0, 0, 0)
        self.save_button = action_button(self.save_reviewed)
        self.save_button.setProperty("primary", True)
        self.save_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.save_button.setIconSize(QSize(16, 16))
        self.save_reviewed.setProperty("primary", True)
        set_tool_icon(self, self.save_reviewed, "export")
        actions.addWidget(self.save_button)
        self._header_actions = QWidget()
        trailing = QHBoxLayout(self._header_actions)
        trailing.setContentsMargins(0, 0, 0, 0)
        trailing.setSpacing(6)
        trailing.addWidget(self.grid_header_actions)
        self.detail_reset = action_button(self.reset_action)
        self.detail_reset.setAccessibleName("Reset Photo")
        self.detail_reset.setAccessibleDescription(
            "Restore the result saved after import processing. Undo can recover your edits."
        )
        self.detail_reset.setProperty("quiet", True)
        self.detail_reset.setIconSize(QSize(15, 15))
        self.detail_reset.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        set_tool_icon(self, self.reset_action, "reset_crop")
        trailing.addWidget(self.detail_reset)
        self.detail_approve = ApprovalButton(action=self.detail_approve_action)
        trailing.addWidget(self.detail_approve)
        trailing.addWidget(self._divider())
        gear = action_button(self.shortcut_help)
        set_tool_icon(self, gear, "preferences")
        gear.setIconSize(QSize(17, 17))
        gear.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        gear.setAccessibleName("Settings")
        gear.setProperty("quiet", True)
        trailing.addWidget(gear)
        self.header.addWidget(self._header_actions, 0, 2, Qt.AlignmentFlag.AlignRight)
        self.queue_controls = QWidget()
        controls = QHBoxLayout(self.queue_controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(3)
        for action, icon in ((self.pause_action, "pause"), (self.retry, "retry"), (self.cancel, "stop")):
            set_tool_icon(self, action, icon)
            button = action_button(action)
            button.setAccessibleName(action.text())
            action.changed.connect(lambda a=action, b=button: b.setAccessibleName(a.text()))
            button.setProperty("quiet", True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setIconSize(QSize(16, 16))
            controls.addWidget(button)

        self._commands = {
            **{name.lower(): action.trigger for name, action in self.views.items()},
            **{name: action.trigger for name, (action, _) in self._retouch_shortcut_actions.items()},
            "before_after": lambda: self.before.isEnabled() and self.before.toggle(),
            "fullscreen": self._toggle_fullscreen,
            "save_approved": self.save_reviewed.trigger,
            "zoom": self.canvas.toggle_zoom,
            "select_all": self._select_all,
            "undo": lambda: self._undo_mask_or_workspace(False),
            "redo": lambda: self._undo_mask_or_workspace(True),
            "help": self.shortcut_help.trigger,
            "smooth_brush": lambda: self.retouch.set_tool("smooth"),
            "remove_brush": lambda: self.retouch.set_tool("remove"),
            "eraser_brush": lambda: self.retouch.set_tool("eraser"),
            "last_brush": lambda: self._select_tool(brush=True, cycle=False),
            "cycle_brushes": lambda: self._select_tool(brush=True, cycle=True),
            "last_lasso": lambda: self._select_tool(brush=False, cycle=False),
            "cycle_lassos": lambda: self._select_tool(brush=False, cycle=True),
            "apply_strokes": self._apply_gesture,
            "toggle_approval": self._toggle_active_review,
            "cancel_strokes": self._cancel_gesture,
            "clear_selection": self._clear_selection,
            "overlay": self._toggle_selection,
            "selection_display": self._toggle_selection_display,
            "smaller_brush": lambda: self._step_brush(size=-1),
            "larger_brush": lambda: self._step_brush(size=1),
            "softer_brush": lambda: self._step_brush(softness=5),
            "harder_brush": lambda: self._step_brush(softness=-5),
        }

    def showEvent(self, event):
        super().showEvent(event)
        self.updates.check_on_open()
        if QApplication.platformName() == "cocoa":
            from .mac_menu import configure_window_header

            configure_window_header(self, unified=self._unified_header)

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched is self and kind == QEvent.Type.WindowDeactivate:
            self.canvas.abort_brush()
        if kind not in {QEvent.Type.KeyPress, QEvent.Type.KeyRelease, QEvent.Type.ShortcutOverride}:
            return super().eventFilter(watched, event)
        if not isinstance(watched, QWidget) or watched.window() is not self:
            return super().eventFilter(watched, event)
        if QApplication.activeModalWidget() or QApplication.activePopupWidget():
            return False
        if (self.current_view == "Retouch"
                and event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right)
                and not event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier):
            # Reserve plain arrows for the review sequence, even in a toolbar editor.
            event.accept()
            if kind == QEvent.Type.KeyPress:
                self._step(-1 if event.key() == Qt.Key.Key_Left else 1)
            return True
        self.canvas.update_lasso_modifiers(event)
        if self.canvas.update_brush_modifiers(event):
            # A bare Option key over the brush should not move focus to the menu bar.
            event.accept()
            return True
        focus = QApplication.focusWidget()
        key = event_key(event)
        if (self.current_view == "Retouch" and watched is not self.canvas
                and event.key() == Qt.Key.Key_Space
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
                and (focus is None or focus is self.canvas or focus.focusPolicy() == Qt.FocusPolicy.NoFocus)
                and not route(key, self.current_view, self.bindings)):
            if kind == QEvent.Type.KeyPress:
                if not event.isAutoRepeat():
                    self.canvas.setFocus()
                self.canvas.keyPressEvent(event)
            elif kind == QEvent.Type.KeyRelease:
                self.canvas.keyReleaseEvent(event)
            else:
                event.accept()
            return True
        if kind == QEvent.Type.KeyRelease:
            return False
        action = route(key, self.current_view, self.bindings)
        widget = focus if focus and focus.window() is self and watched.isAncestorOf(focus) else watched
        focused = widget
        while widget is not None and widget is not self:
            if isinstance(widget, (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit)):
                if kind == QEvent.Type.ShortcutOverride and (
                    action in self._retouch_shortcut_actions or action in self._menu_shortcut_actions
                ):
                    event.accept()
                    return True
                return False
            widget = widget.parentWidget()
        command = self._commands.get(action)
        local_return = action == "apply_strokes" and key in {"Return", "Enter", "Num+Enter"}
        if local_return and isinstance(focused, QComboBox):
            return False
        if (self.current_view == "Retouch" and self.canvas.point_tool_active
                and event.key() in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            command = self.canvas.remove_last_vertex
        if command is None:
            return False
        event.accept()
        if event.type() == QEvent.Type.KeyPress:
            if action in {
                "crop", "overlay", "selection_display", "toggle_approval", "fullscreen", "save_approved",
            } and event.isAutoRepeat():
                return True
            if local_return:
                if not event.isAutoRepeat():
                    if focused is self.detail_approve:
                        self._apply_gesture()
                    elif isinstance(focused, QToolButton) and focused.menu() is not None:
                        focused.showMenu()
                    elif (self.retouch.tool == "remove" and self.canvas.input_enabled
                          and self.pending_strokes.get(self._draft_key())):
                        self._apply_gesture()
                    elif isinstance(focused, (QToolButton, QPushButton)):
                        focused.click()
                    else:
                        self._apply_gesture()
            else:
                if self.current_view == "Grid" and action in RETOUCH_ENTRY_ACTIONS:
                    item = self.grid.currentItem()
                    start_id = (item.data(PHOTO_ID) if item is not None and not item.isHidden()
                                and (item.isSelected() or not self.selected_ids()) else None)
                    self._show_view("Retouch", start_id=start_id)
                    if self.current_view != "Retouch":
                        return True
                command()
        return True

    def _show_about(self):
        QMessageBox.about(
            self, "About Light Work",
            f"Light Work {VERSION} (build {BUILD})\n\n"
            "Licensed under the GNU Affero General Public License, version 3 only.\n"
            "You may redistribute Light Work under the terms of that license.\n"
            "Light Work comes with no warranty.\n\n"
            "Source code and license\n"
            "https://github.com/CarlsonCreativeProject/light-work",
        )

    def _show_shortcuts(self):
        self._show_preferences(panel="Keyboard Shortcuts")

    def _show_preferences(self, checked=False, *, panel="General", parent=None):
        if self.shortcut_dialog is not None:
            self.shortcut_dialog.show_panel(panel)
            self.shortcut_dialog.raise_()
            return
        dialog = PreferencesDialog(
            self.workspace_settings, self._apply_preferences, root=self._root,
            photos=self._export_preview_photos, set_shortcut=self.set_shortcut,
            reset=self._reset_preferences,
            parent=parent or self,
        )
        self.shortcut_dialog = dialog
        dialog.finished.connect(lambda: setattr(self, "shortcut_dialog", None))
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()
        dialog.show_panel(panel)

    def _reset_preferences(self, settings):
        self._apply_preferences(settings, reset=True)
        self.bindings = settings.shortcuts
        self._refresh_shortcuts()

    def _apply_preferences(self, settings, *, reset=False):
        previous = self.preferences.load()
        if reset:
            self.preferences.reset()
        self.preferences.save(settings)
        if settings.light_mode != previous.light_mode:
            apply_theme(self, light_mode=settings.light_mode)
            self._balance_header()
        self._auto_advance = settings.auto_advance
        self.cache.set_budget(settings.cache_budget_percent)
        if not reset and not self._has_session_export_override and settings.export_defaults != previous.export_defaults:
            self._export_settings = settings.export_defaults.copy()
        if (settings.scratch_volumes != previous.scratch_volumes
                or settings.analysis_checkpoints != previous.analysis_checkpoints
                or settings.manual_undo_limit != previous.manual_undo_limit):
            self.controller.submit({
                "type": "workspace_storage", "scratch_volumes": settings.scratch_volumes,
                "analysis_checkpoints": settings.analysis_checkpoints,
                "manual_undo_limit": settings.manual_undo_limit,
            })
        self._set_brush_appearance()
        self._sync_gestures()

    def _set_retouch_surround(self, level):
        self.workspace_settings.retouch_surround = level
        self.preferences.save(self.workspace_settings)

    def set_shortcut(self, action, key):
        try:
            self.bindings = rebind(self.bindings, action, key)
        except ValueError as exc:
            self._shortcut_error = str(exc)
            return False
        self.workspace_settings.shortcuts = self.bindings
        self.preferences.save(self.workspace_settings)
        self._refresh_shortcuts()
        return True

    def _refresh_shortcuts(self):
        self._update_view_shortcuts()
        for editor in self.findChildren(CropEditor):
            editor.set_shortcut_hints()
        self._sync_actions()

    def _update_view_shortcuts(self):
        def tip(name, command):
            return shortcut_tooltip(name, shortcut_hint(self.bindings, command, primary=True))

        for command, action in {**self._menu_shortcut_actions, "preferences": self.shortcut_help}.items():
            action.setShortcuts([QKeySequence.fromString(key, QKeySequence.SequenceFormat.PortableText)
                                 for key in self.bindings[command]])

        for name, action in self.views.items():
            command = name.lower()
            action.setToolTip(tip(name, command))
            self._view_tabs[name].setAccessibleDescription(_SHORTCUT_DESCRIPTIONS[command])
        for name, (action, button) in self._retouch_shortcut_actions.items():
            keys = [QKeySequence.fromString(key, QKeySequence.SequenceFormat.PortableText)
                    for key in self.bindings[name]]
            action.setShortcuts(keys)
            hover = tip(action.text(), name)
            action.setToolTip(hover)
            button.setToolTip(hover)
            if button is not self.zoom:
                button.setAccessibleDescription(_SHORTCUT_DESCRIPTIONS[name])
        for name, control in (("undo", self.undo_action), ("redo", self.redo_action),
                              ("before_after", self.before), ("before_after", self.before_action)):
            control.setToolTip(tip(control.text(), name))
        self.before.setAccessibleDescription(_SHORTCUT_DESCRIPTIONS["before_after"])
        self.shortcut_help.setToolTip(tip("Settings…", "preferences"))
        self.retouch.set_shortcut_hints(self.bindings)
        if hasattr(self, "_header_actions"):
            self._balance_header()

    def _balance_header(self):
        if not hasattr(self, "_save_count"):
            return
        left = self._header_leading.sizeHint().width()
        margins = self.header.contentsMargins()
        available = self.width() - margins.left() - margins.right() - 2 * self.header.horizontalSpacing()
        if self.current_view == "Grid":
            title_width = self.grid_title.lockup_width()
            self.grid_title.setMinimumWidth(title_width)
            button = self.save_button
            count = self._save_count
            labels = (f"{_SAVE_APPROVED} ({count})", f"Save Approved ({count})", f"Save ({count})", f"({count})")
            fixed = self._header_actions.sizeHint().width() - button.sizeHint().width()
            metrics = button.fontMetrics()
            padding = button.sizeHint().width() - metrics.horizontalAdvance(button.text())
            for label in labels:
                if fixed + padding + metrics.horizontalAdvance(label) <= available - left - title_width:
                    break
            if button.text() != label:
                button.setText(label)
        else:
            button = self.detail_reset
            full = Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            # Remember the labeled width before switching to the icon. The
            # icon-only size hint no longer includes the text or its spacing.
            if button.toolButtonStyle() == full:
                self._reset_width = button.sizeHint().width()
            fixed = self._header_actions.sizeHint().width() - button.sizeHint().width()
            room = available - left - fixed - self._reset_width
            button.setToolButtonStyle(full if room >= 150 else Qt.ToolButtonStyle.ToolButtonIconOnly)
            title_width = self.detail_title.maximumWidth()

        right = self._header_actions.sizeHint().width()
        # Equal columns center the title on the window. When that would
        # overlap a control, let the center column fill the actual gap.
        side = max(left, right)
        if 2 * side + title_width > available:
            side = 0
        for index in (0, 2):
            self.header.setColumnMinimumWidth(index, side)
        self.header.activate()

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            if self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        else:
            self._was_maximized = self.isMaximized()
            self.showFullScreen()

    def _update_panels(self):
        grid = self.current_view == "Grid"
        # Let the old controls yield their reserved space before the incoming
        # view is measured. A stale Retouch width can otherwise grow Grid.
        for index in (0, 2):
            self.header.setColumnMinimumWidth(index, 0)
        if grid:
            self.detail_reset.hide()
            self.detail_approve.hide()
        else:
            self.grid_header_actions.hide()
        self.grid_title.setVisible(grid)
        self.detail_title.setVisible(not grid)
        self.grid_header_actions.setVisible(grid)
        self.grid_counts.setVisible(grid)
        self.zoom_group.setVisible(not grid)
        self.nav_group.setVisible(not grid)
        self.reset_action.setVisible(not grid)
        self.detail_reset.setVisible(not grid)
        self.detail_approve.setVisible(not grid)
        self._update_photo_metadata_visibility()
        self._balance_header()
        self._balance_detail_controls()

    def _editable_mask_row(self):
        if self.current_view == "Retouch" and self.canvas.holding_navigation:
            return None
        row = self.state.get("photos", {}).get(self._active_action_id())
        if self._can_edit_settings(row) and row["job"].get("sha256"):
            return row
        return None

    def _open_background_dialog(self):
        row = self._editable_mask_row()
        if row is None:
            return
        job = row["job"]
        initial = job.get("background_settings", {})
        finished = [
            (f"{self._name(other)} · Revision {other['job']['revision']}", appearance)
            for other in self.state["photos"].values()
            if other is not row and other["result"]
            and (appearance := other["result"].get("appearance"))
        ]
        dialog = self.background_dialog = BackgroundDialog(job, finished, self.cache, self)

        def apply():
            current = self._editable_mask_row()
            values = dialog.values
            if current is None or current["job"] != job or values == initial:
                return
            if values.get("kind") == "image" and values["image"] != initial.get("image"):
                picked = Path(values["image"])
                attempts = self._root / "attempts"
                directory = attempts / str(uuid4())
                try:
                    if attempts.is_symlink():
                        raise ValueError("Expected a private session directory")
                    directory.mkdir(mode=0o700, parents=True)
                    asset = directory / picked.name
                    shutil.copyfile(picked, asset)
                except (OSError, ValueError) as exc:
                    shutil.rmtree(directory, ignore_errors=True)
                    QMessageBox.warning(self, "Background", f"Could not import the image. {exc}")
                    return
                values = {**values, "image": str(asset)}
            self._submit("edit", job["photo_id"], background_settings=values)

        dialog.accepted.connect(apply)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _open_surface_dialog(self):
        row = self._editable_mask_row()
        if row is None:
            return
        job = row["job"]
        initial = job.get("surface_settings", {})
        dialog = self.surface_dialog = SurfaceDialog(
            initial, self, photo_name=self._name(row),
            title="Background Cleanup" if self._cleanup_session else "Backdrop and Floor",
        )

        def apply():
            current = self._editable_mask_row()
            if current is not None and current["job"] == job:
                values = dialog.settings()
                if values != initial:
                    self._submit("edit", job["photo_id"], surface_settings=values)

        dialog.accepted.connect(apply)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _can_change_revision(self, row):
        if not row or self._host_error is not None or row.get("recovery_blocked"):
            return False
        job = row["job"]
        key = (job["session_id"], job["photo_id"], job["revision"])
        return (not row.get("rendition_failed") and key not in self.state["saving"]
                and (key not in self.state["receipts"] or bool(row["result"])))

    def _can_edit_settings(self, row):
        return self._can_change_revision(row) and row["error"] is None

    def _can_undo(self, row):
        if self.canvas.holding_navigation:
            return False
        if not self._can_change_revision(row) or not row["job"].get("sha256"):
            return False
        checkpoint = row.get("last_valid_result")
        if row["error"]:
            # A failed revert or import rerun can be undone to its prior result.
            return bool((checkpoint and checkpoint.get("exportable", True))
                        or ((is_plain_original(row["job"]) or row.get("import_processing"))
                            and row.get("revision_history", {}).get("past")))
        history = row.get("revision_history", row.get("mask_history", {}))
        return bool(history.get("past") or self.pending_strokes.can_undo(self._draft_key())
                    or self.active_id in self._revision_requests
                    or checkpoint and not row["result"])

    def _can_redo(self, row):
        if self.canvas.holding_navigation:
            return False
        if not self._can_edit_settings(row):
            return False
        key = self._draft_key()
        if key is None:
            return False
        if self.pending_strokes.can_redo(key):
            return True
        history = row.get("revision_history", row.get("mask_history", {}))
        return bool(history.get("future") and not self.pending_strokes.has_photo(key.photo, key.revision))

    def _can_reset(self, row):
        if (self.current_view != "Retouch" or not self._can_change_revision(row)
                or self.active_id in self._revision_requests or self.canvas.holding_navigation):
            return False
        key = self._draft_key()
        return bool(row.get("can_reset") or self.pending_strokes.has_photo(key.photo, key.revision))

    def _revision_targets(self, eligible, **options):
        if self._host_error or self._approval_feedback is not None:
            return {}
        return {
            photo: self.state["photos"][photo]["job"]["revision"]
            for photo in self._action_ids()
            if photo not in self._revision_requests and photo not in self._submitted_strokes
            and eligible(self.state, photo, **options)
        }

    def _stop_import_targets(self):
        if not self._revision_targets(can_stop_initial):
            return {}
        # A highlighted photo can finish while another is still processing.
        return self._revision_targets(can_stop_initial, include_finished=True)

    def _stop_processing(self):
        targets = self._stop_import_targets()
        if targets:
            self._request_revisions("stop_initial", targets)
        elif self._can_cancel_edit():
            self._submit_active("cancel")

    def _can_cancel_edit(self):
        photo = self._active_action_id()
        row = self.state.get("photos", {}).get(photo)
        return bool(row and row["status"] == "Pending" and not row["error"]
                    and not is_plain_original(row["job"])
                    and not can_stop_initial(self.state, photo))

    def _revert_original(self):
        if self.current_view == "Grid" and self._grid_history_request:
            return
        targets = self._revision_targets(can_revert_original)
        if targets:
            self._request_revisions("revert_original", targets)

    def _perform_import_processing(self):
        if self.current_view == "Grid" and self._grid_history_request:
            return
        targets = self._revision_targets(can_perform_import_processing)
        if targets:
            self._request_revisions("perform_import_processing", targets)

    def _request_revisions(self, kind, targets):
        if self.current_view == "Grid" and kind in _GRID_HISTORY_COMMANDS:
            photos = self.state["photos"]
            checkpoints = {
                photo: (self._history_checkpoints(photos[photo]).get("current", revision), revision + 1)
                for photo, revision in targets.items()
            }
            group = _GridHistoryGroup(kind, checkpoints)
            self._grid_history_request = _GridHistoryRequest(group, targets)
        # Lock the exact revisions until the queue has accepted or rejected them.
        for photo in targets:
            self._revision_requests[photo] = deque([(kind, {})])
        if self.active_id in targets:
            self._crop_request = None
            self.canvas.clear_selection()
            self.canvas.abort_brush()
            self.canvas.lasso_preview = None
            self.smooth_preview.clear()
            self.before.setChecked(False)
            self._sync_gestures()
        self._sync_actions()
        self.controller.submit({"type": kind, "targets": targets, "acknowledge_revision": True})

    @staticmethod
    def _history_checkpoints(row):
        return row.get("revision_history", {}).get("checkpoints", {})

    def _grid_history_group(self, redo):
        stack = self._grid_redo if redo else self._grid_undo
        photos = self.state.get("photos", {})
        while stack:
            group = stack[-1]
            for photo, (before, after) in group.checkpoints.items():
                row = photos.get(photo, {})
                if photo in self._revision_requests or photo in self._submitted_strokes:
                    return None
                checkpoints = self._history_checkpoints(row)
                if redo:
                    matches = checkpoints.get("current") == before and checkpoints.get("future") == after
                else:
                    matches = checkpoints.get("current") == after and checkpoints.get("past") == before
                if not matches or not row.get("result") or row["error"]:
                    break
            else:
                return group if all(self._can_change_revision(photos[p]) for p in group.checkpoints) else None
            # A photo edited separately can no longer be moved with this group.
            stack.pop()
        return None

    def _move_grid_history(self, redo):
        if self._host_error:
            return
        if request := self._grid_history_request:
            # An import command is already moving to its "after" checkpoint.
            # Pressing the opposite key queues the inverse when it settles.
            request.reverse_when_ready = redo != (request.redo is not False)
            self._sync_actions()
            return
        group = self._grid_history_group(redo)
        if group is None:
            return
        revisions = {photo: self.state["photos"][photo]["job"]["revision"]
                     for photo in group.checkpoints}
        self._grid_history_request = _GridHistoryRequest(group, revisions, redo)
        for photo in revisions:
            self._revision_requests[photo] = deque([("grid_history", {})])
        self._sync_actions()
        self.controller.submit({"type": "grid_history", "targets": revisions, "redo": redo})

    def _finish_grid_history(self):
        request = self._grid_history_request
        if request is None or request.revisions.keys() & self._revision_requests.keys():
            return
        photos = self.state["photos"]
        committed = {}
        for photo, revision in request.revisions.items():
            row = photos[photo]
            if row["job"]["revision"] != revision + 1:
                continue
            if row["status"] == "Pending" and not row["error"]:
                return
            before, after = request.group.checkpoints[photo]
            checkpoints = self._history_checkpoints(row)
            if (row["result"] and not row["error"]
                    and checkpoints.get("current") == (before if request.redo is False else after)):
                committed[photo] = (before, after)
        self._grid_history_request = None
        if request.redo is not None:
            stack = self._grid_redo if request.redo else self._grid_undo
            stack.pop()
        if not committed:
            return
        if request.redo is None:
            self._grid_redo.clear()
        destination = self._grid_redo if request.redo is False else self._grid_undo
        destination.append(_GridHistoryGroup(request.group.command, committed))
        if request.reverse_when_ready:
            self._move_grid_history(request.redo is False)

    def _grid_history_actions(self, redo):
        request = self._grid_history_request
        if request is None:
            group = self._grid_history_group(redo)
            return group, group is not None
        reverse = redo != (request.redo is not False)
        if reverse != request.reverse_when_ready and self._host_error is None:
            return request.group, True
        return None, False

    def _reset_active_photo(self):
        row = self.state["photos"].get(self.active_id)
        if not self._can_reset(row):
            return
        key = self._draft_key()
        if row.get("can_reset"):
            self.pending_strokes.clear_photo(key.photo)
        else:
            self.pending_strokes.reset_photo(key)
        self.canvas.clear_selection()
        self.canvas.abort_brush()
        self._selection_visible = self.retouch.mode == "refine"
        self._local_previews.pop(self.active_id, None)
        self._restored_stroke_errors.pop(self.active_id, None)
        for preview_key in tuple(self._selection_previews):
            if preview_key[0] == self.active_id:
                del self._selection_previews[preview_key]
        if self.smooth_preview.token and self.smooth_preview.token[0].photo == key.photo:
            self.smooth_preview.clear()
        if row.get("can_reset"):
            self._submitted_strokes.pop(self.active_id, None)
            self._submit("reset", self.active_id)
        if self.before.isChecked():
            self.before.setChecked(False)
        else:
            self._refresh_detail()
        self._sync_actions()

    def _open_crop(self):
        self._leave_retouch_tool()
        run = self._brush_in_flight()
        if run:
            run.open_crop = not run.open_crop
            self._sync_gestures()
            return
        if self._crop_request:
            self._crop_request = None
            return
        row = self._editable_mask_row()
        if not row or not row["result"] or self.current_view != "Retouch":
            return
        job = row["job"]
        key = self._draft_key()
        if self.active_id in self._revision_requests:
            self.statusBar().showMessage("Wait for the current edit to finish before cropping.", 4000)
            return
        result = displayed_result(row)
        path = result.get("source_master", result["master"])
        image = self.cache.get(path, detail=True)
        if image is None:
            self._crop_request = (path, key)
            return
        try:
            if image.isNull():
                raise ValueError("Unable to load the full photo for cropping.")
            shape, *_ = worker._tiff_format(Path(path))
            frame = Frame.from_settings(job.get("frame_settings", {}), shape)
        except (ValueError, OSError) as error:
            QMessageBox.warning(self, "Crop and Expand", str(error))
            return
        editor = CropEditor(to_display(image, self.canvas._display), frame, self)
        editor.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)

        editor.shortcut_bindings = lambda: self.bindings
        editor.preferences_requested.connect(lambda: self._show_preferences(parent=editor))
        editor.undo_requested.connect(lambda: self._undo_mask_or_workspace(False))

        def apply():
            current = self._editable_mask_row()
            if (not current or current["job"] != editor.job
                    or job["photo_id"] in self._revision_requests):
                editor.exit_action = None
                editor.message("Photo changed. Close Crop and reopen the photo.")
                return
            if self._paused or self._storage_wait:
                editor.exit_action = None
                editor.message(self._storage_wait or "Resume the queue before applying a crop.")
                return
            self.before.setChecked(False)
            frame = editor.canvas.frame
            fields = {"frame_settings": editor.settings()}
            if editor.close_after_apply and not frame.identity:
                live = current["job"].get("frame_settings", {})
                commit = {"settings": fields["frame_settings"], "edit_count": len(edits_for(current["job"]))}
                if live:
                    if frame == editor.initial:
                        commit.update(settings=live, use_rendered_frame=True)
                    else:
                        commit["source_settings"] = live
                fields = {
                    "frame_settings": {},
                    "committed_frames": [*current["job"].get("committed_frames", ()), commit],
                }
            inside = not frame.extends_source
            if inside:
                # The editor already holds a display-colour proxy of the entire scene.
                # Keep it out of the export and approval paths.
                self.canvas.crop_preview = (
                    job["photo_id"], current["job"]["revision"], frame, editor.canvas.image,
                )
                self._crop_cards[job["photo_id"]] = (
                    current["job"]["revision"], self._crop_thumbnail(frame, editor.canvas.image),
                )
                self.canvas.fit()
            if editor.close_after_apply and inside:
                self._submit("edit", job["photo_id"], **fields)
                self._refresh_card(job["photo_id"], current)
                self._sync_gestures()
                editor.done(QDialog.DialogCode.Accepted)
                return
            editor.working(True, preview=inside)
            self._crop_wait = editor
            self._submit("edit", job["photo_id"], **fields)
            if inside:
                self._refresh_card(job["photo_id"], current)
                self._sync_gestures()

        def closed(result):
            if self._crop_wait is editor:
                self._crop_wait = None
            editor.commit = None
            self.canvas.setFocus()
            if result == QDialog.DialogCode.Accepted and editor.exit_action:
                self._commands[editor.exit_action]()

        editor.job = job
        editor.commit = apply
        editor.finished.connect(closed)
        editor.show_over(self)

    @staticmethod
    def _crop_thumbnail(frame, source):
        scale = min(1, THUMBNAIL_PREVIEW_EDGES[-1] / max(frame.width, frame.height))
        width, height = max(1, round(frame.width * scale)), max(1, round(frame.height * scale))
        image = QImage(width, height, QImage.Format.Format_RGBX64)
        image.setColorSpace(source.colorSpace())
        image.fill(Qt.GlobalColor.black)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.scale(width / frame.width, height / frame.height)
        a, b = frame.matrix()
        painter.setWorldTransform(QTransform(a[0], b[0], a[1], b[1], a[2], b[2]), True)
        painter.drawImage(QRectF(0, 0, frame.source_width, frame.source_height), source)
        painter.end()
        return image

    def _pending_inward_crop(self, photo_id, row):
        pending = self._crop_cards.get(photo_id)
        if pending is None or row["error"]:
            return False
        revision = row["job"]["revision"]
        return ((revision == pending[0] and photo_id in self._revision_requests)
                or (revision == pending[0] + 1 and row["status"] == "Pending"))

    def _finish_crop(self):
        preview = self.canvas.crop_preview
        if preview is not None:
            photo, old, _, _ = preview
            row = self.state["photos"].get(photo)
            pending = (row and self.active_id == photo and self.current_view == "Retouch"
                       and not self._host_error and not row["error"])
            if pending:
                revision = row["job"]["revision"]
                result = row["result"]
                pending = ((revision == old and photo in self._revision_requests)
                           or (revision == old + 1 and (not result or (
                               result.get("exportable", True)
                               and self.cache.get(result["master"], detail=True) is None))))
            if not pending:
                self.canvas.crop_preview = None
                self.canvas._redraw()
        editor = self._crop_wait
        if editor is None:
            return
        photo = editor.job["photo_id"]
        row = self.state["photos"].get(photo)
        if not row or self.active_id != photo or self.current_view != "Retouch":
            editor.reject()
            return
        revision = row["job"]["revision"]
        result = row["result"]
        error = self._host_error or row["error"]
        if (not error and photo in self._revision_requests
                and (revision == editor.job["revision"] or editor.exit_action)):
            return
        if not error and revision != editor.job["revision"]+1:
            error = "Crop was not applied. Close Crop and reopen the photo."
        if not error and not result:
            return
        if not error and not result.get("exportable", True):
            error = " ".join(result.get("warnings", [])) or "Review this crop before exporting."
        if not error:
            image = self.cache.get(result["master"], detail=True)
            if image is None:
                return
            if image.isNull():
                error = "Could not load the rendered crop."
        self._crop_wait = None
        editor.job = row["job"]
        if error:
            editor.working(False)
            editor.exit_action = None
            editor.message(str(error))
        elif editor.close_after_apply:
            editor.working(False)
            editor.done(QDialog.DialogCode.Accepted)
        else:
            editor.reveal(to_display(image, self.canvas._display))
            if editor.exit_action:
                editor.finish_edit(editor.exit_action)

    def _open_frame_dialog(self):
        row = self.state["photos"].get(self._active_action_id())
        if not self._can_edit_settings(row) or not row["result"]:
            return
        job = row["job"]
        result = displayed_result(row)
        if not result.get("alpha"):
            return
        try:
            source_shape, *_ = worker._tiff_format(Path(result.get("source_master", result["master"])))
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, "Frame Photo", str(error))
            return
        if job.get("frame_settings", {}).get("angle"):
            if self.current_view != "Retouch":
                self._show_view("Retouch")
            if self.active_id == job["photo_id"]:
                self._open_crop()
            return
        dialog = FrameDialog(job, result, source_shape, self.cache, self)

        def apply():
            current = self.state["photos"][job["photo_id"]]
            if self._can_edit_settings(current) and current["job"] == job:
                self._submit("edit", job["photo_id"], frame_settings=dialog.settings())

        dialog.accepted.connect(apply)
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.open()

    def _preset_source(self):
        row = self.state["photos"].get(self._active_action_id(), {})
        job = row.get("job", {})
        return transferable({
            key: job.get(key, {}) for key in SETTING_GROUPS
        })

    def _choose_setting_groups(self, title, settings):
        if not settings:
            return {}
        dialog = QDialog(self)
        dialog.setWindowTitle(title)
        layout = QVBoxLayout(dialog)
        checks = {}
        for key, value in settings.items():
            label = SETTING_GROUPS[key]
            if not value:
                label += " (default)"
            elif key == "frame_settings" and value.get("units") == "%":
                label += " (relative scale)"
            checks[key] = ThemeCheckBox(label)
            checks[key].setChecked(bool(value) and key != "frame_settings")
            layout.addWidget(checks[key])
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return {}
        return {key: settings[key] for key, check in checks.items() if check.isChecked()}

    def _apply_settings(self, photo_ids, settings):
        for photo_id in photo_ids:
            row = self.state["photos"].get(photo_id)
            if self._can_edit_settings(row):
                updated = replay(row["job"], settings)
                self._submit("edit", photo_id, **{key: updated[key] for key in settings})

    def _open_synchronize(self):
        ids = [photo_id for photo_id in self.selected_ids() if photo_id != self.active_id]
        settings = self._choose_setting_groups("Synchronize Selected", self._preset_source())
        if settings:
            self._apply_settings(ids, settings)

    def _save_preset(self):
        settings = self._choose_setting_groups("Save Settings Preset", self._preset_source())
        if not settings:
            return
        dialog = QFileDialog(self, "Save Settings Preset", "", "JSON (*.json)")
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix("json")
        if dialog.exec() == QDialog.DialogCode.Accepted:
            try:
                presets.save(dialog.selectedFiles()[0], settings)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Save Settings Preset", str(error))

    def _load_preset(self):
        ids = self._action_ids()
        filename, _ = QFileDialog.getOpenFileName(self, "Apply Settings Preset", "", "JSON (*.json)")
        if filename:
            try:
                values = presets.load(filename)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Apply Settings Preset", str(error))
                return
            settings = self._choose_setting_groups("Apply Settings Preset", values)
            if settings:
                self._apply_settings(ids, settings)

    def _mask_change(self, request):
        if self._editable_mask_row():
            self._submit("edit", self.active_id, mask_change=request)

    def _undo_mask_or_workspace(self, redo):
        if self.current_view == "Grid":
            self._move_grid_history(redo)
            return
        row = self.state["photos"].get(self.active_id)
        allowed = self._can_redo if redo else self._can_undo
        if not allowed(row):
            return
        pending = self.pending_strokes.redo if redo else self.pending_strokes.undo
        if pending(self._draft_key()):
            self._sync_gestures()
            self._sync_actions()
            return
        submission = self._submitted_strokes.get(self.active_id)
        if not redo and submission and not submission.rolling_back:
            # A queue acknowledgement precedes the actual snapshot. Let the
            # stroke finish so an immediate Undo still leaves a Redo target.
            submission.undo_after += 1
            self._sync_gestures()
            return
        if not redo:
            self._submit("undo", self.active_id, mask_history=True)
        else:
            self._mask_change({"action": "redo"})

    def _draft_key(self):
        row = self.state.get("photos", {}).get(self.active_id)
        if row is None:
            return None
        job = row["job"]
        return DraftKey((job["session_id"], self.active_id), job["revision"],
                        self.retouch.mode, self.retouch.tool)

    def _select_tool(self, *, brush, cycle):
        if self.current_view != "Retouch":
            return
        settings = self.workspace_settings
        tools = BRUSHES["refine"] if brush else LASSOS
        last = settings.last_brush["refine"] if brush else settings.last_lasso
        current = self.retouch.tool
        tool = tools[(tools.index(current) + 1) % len(tools)] if cycle and current in tools else last
        self.retouch.set_tool(tool)
        self.canvas.setFocus()

    def _selection_display_changed(self, index):
        self.workspace_settings.red_alpha_mask = index == 1
        self.preferences.save(self.workspace_settings)
        self._show_selection()

    def _toggle_selection_display(self):
        control = self.retouch.selection_display
        control.setCurrentIndex(1 - control.currentIndex())

    def _show_selection(self):
        self._selection_visible = True
        self._refresh_detail()

    def _toggle_selection(self):
        self._selection_visible = not self._selection_visible
        self._refresh_detail()

    def _gesture_tool_changed(self, mode, tool):
        self._selection_visible = mode == "refine"
        self.canvas.clear_selection()
        self.canvas.setFocus()
        self._refresh_detail()
        self._sync_actions()

    def _set_brush_appearance(self):
        self.canvas.paint_color = QColor(self.workspace_settings.overlay_color)
        self.canvas.paint_opacity = self.workspace_settings.overlay_opacity / 100
        self.canvas.show_center_mark = self.workspace_settings.show_center_mark

    def _sync_gestures(self):
        key = self._draft_key()
        values = self.retouch.tool_values()
        tool = self.retouch.tool
        row = self._editable_mask_row()
        visible = (self.current_view == "Retouch" and not self.before.isChecked()
                   and not self.canvas._comparison and not self.canvas.holding_navigation)
        was_enabled = self.canvas.input_enabled
        run = self._brush_in_flight()
        result = (row["result"] or row.get("last_valid_result")) if row else None
        ready = (row and row["result"] and self.active_id not in self._revision_requests
                 and self.canvas.crop_preview is None)
        continuing = (key is not None and tool in EDIT_KINDS and self.canvas._photo_key == key.photo
                      and self.canvas.crop_preview is None
                      and (not run.open_crop if run else ready and self._brush_display_revision == (
                          key.photo, key.revision)))
        self.canvas.input_enabled = bool(
            visible and result and ((ready and self._inspection_ready(row)) or continuing)
        )
        if was_enabled and not self.canvas.input_enabled:
            self.canvas.abort_brush(keep_pointer=True)
        if tool == "remove" and self.canvas.input_enabled and not self._remove_check_started:
            # Warm the fingerprint cache while the user paints. Commit still
            # verifies the current file identity and records the chosen engine.
            from .general_remove import engine

            self._remove_check_started = True
            self._refine_worker.submit(engine)
        self.canvas.brush_enabled = tool in EDIT_KINDS
        self.canvas.lasso_enabled = tool in LASSOS
        self.canvas.freehand = tool == "lasso"
        self.canvas.lasso_operation = values.get("operation", "subtract")
        self.canvas.lasso_smoothing = values.get("smoothing", 0)
        self._sync_subject_outline()
        self.canvas.set_brush_options(
            values, tool=tool, protect_subject=tool == "remove" and self.retouch.protect_remove.isChecked(),
        )
        strokes = self.pending_strokes.get(key) if visible else ()
        self.retouch.update_gesture_hint(
            enabled=self.canvas.input_enabled, pending=bool(strokes),
            polygon_pending=self._polygon_pending(),
        )
        eraser_run = run if run and run.key.tool == "eraser" else None
        eraser_preview = eraser_run and all(key.tool == "eraser" for key, _, _ in eraser_run.following)
        in_flight = self._painting_strokes(eraser_run) if eraser_preview and tool == "eraser" else ()
        self.canvas.show_eraser_draft = bool(run and not eraser_preview)
        self.canvas.set_pending_brush(strokes)
        active = self.canvas.active_eraser_stroke()
        preview_strokes = in_flight + strokes + ((active,) if active else ())
        if eraser_run and visible and result:
            paint = (preview_strokes if eraser_preview and tool == "eraser"
                     else self._painting_strokes(eraser_run) if eraser_preview else eraser_run.strokes)
            self.smooth_preview.submit(eraser_run.key, paint, result)
        elif (not run and preview_strokes and key.tool in {"smooth", "refine_mask", "eraser"}
              and self.canvas.input_enabled):
            self.smooth_preview.stage(key, preview_strokes, result)
        elif not self.smooth_preview.submitted and self.smooth_preview.token:
            self.smooth_preview.clear()

    def _sync_inspection_actions(self, *_):
        row = self.state.get("photos", {}).get(self.active_id)
        result = row and row["result"]
        if result and self.canvas.displayed_path == result["master"]:
            self._last_painted_master = self.active_id, result["master"]
            self._brush_display_revision = None
        self._sync_gestures()
        self._sync_actions()

    def _inspection_ready(self, row, *, allow_before=False):
        if self.canvas.holding_navigation or self._retouch_preview_failed:
            return False
        if not self.canvas.is_inspecting:
            return True
        result = row and row["result"]
        if not result:
            return False
        if self.before.isChecked():
            return allow_before and self._last_painted_master == (self.active_id, result["master"])
        if self.canvas.displayed_path is not None:
            return self.canvas.displayed_path == result["master"]
        return self.canvas.can_use_inspection_proxy

    def _sync_subject_outline(self):
        row = self.state.get("photos", {}).get(self.active_id)
        visible = (self.current_view == "Retouch" and not self.canvas._comparison
                   and not self.canvas.holding_navigation)
        if (self.workspace_settings.red_alpha_mask or not self._selection_visible or not visible
                or not row):
            self.canvas.hide_subject_outline()
            self._outline_displayed_path = None
            return
        result = displayed_result(row) or row.get("last_valid_result")
        displayed_path = self.canvas.displayed_path
        if (displayed_path is None and self.canvas._photo_key == (row["job"]["session_id"], self.active_id)
                and not self.canvas.image.isNull()):
            displayed_path = self.canvas._identity[2]
        if result and result["master"] == displayed_path:
            path = result.get("source_alpha") or result.get("alpha")
            masks = result.get("source_native_masks" if result.get("frame") else "native_masks", {})
            self.canvas.set_subject_outline(masks.get("subject"), path)
            self._outline_displayed_path = displayed_path
        elif self._outline_displayed_path != displayed_path:
            self.canvas.hide_subject_outline()
            self._outline_displayed_path = None

    def _adjust_brush(self, size, softness):
        self.retouch.set_option("size", size)
        self.retouch.set_option("softness", softness)

    def _step_brush(self, *, size=0, softness=0):
        if self.retouch.tool in EDIT_KINDS:
            values = self.retouch.tool_values()
            if size:
                amount = max(1, round(values["size"] / 10))
                self.retouch.set_option("size", values["size"] + amount * size)
            if softness and "softness" in values:
                self.retouch.set_option("softness", values["softness"] + softness)

    def _brush_in_flight(self):
        submission = self._submitted_strokes.get(self.active_id)
        if submission and not submission.rolling_back and not submission.undo_after:
            return submission
        return None

    @staticmethod
    def _painting_strokes(run):
        if not run:
            return ()
        return run.strokes + tuple(s for _, group, _ in run.following for s in group)

    def _record_stroke(self, stroke):
        key = self._draft_key()
        if (key is not None and self.canvas.input_enabled
                and self.pending_strokes.add(key, stroke, clip=self.canvas.brush_bounds)):
            self._sync_gestures()
            self._sync_actions()

    def _record_lasso(self, points):
        tool = self.retouch.tool
        if not self.canvas.input_enabled or tool not in LASSOS:
            return
        values = self.retouch.tool_values()
        operation = self.canvas.selection_operation
        version = POLYGON_REPLACE_VERSION if tool == "polygonal_lasso" and operation == "replace" else 2
        # The canvas maps pixel edges. Stored mask coordinates are pixel centers.
        edit = {
            "kind": tool, "points": [[round(point.x() - .5, 9), round(point.y() - .5, 9)]
                                     for point in points],
            "combine": operation, "lasso_version": version,
            "antialias": values["antialias"], "feather": values["feather"],
        }
        row = self._editable_mask_row()
        if row is None:
            return
        result = row["result"]
        source = self.canvas._source
        patch = None
        if (result and source and self.canvas.is_inspecting
                and self.canvas.displayed_path == result["master"]):
            try:
                patch = prepare_lasso(result, edit, source.profile, self.canvas._display)
            except (OSError, KeyError, ValueError, RuntimeError, MemoryError, cv2.error):
                # The canonical worker still owns retries and error reporting.
                pass
        self._submit("edit", self.active_id, mask_change={"action": "add", "edit": edit})
        if patch:
            job = row["job"]
            self.canvas.lasso_preview = LassoFeedback(
                (job["session_id"], self.active_id), job["revision"], result["master"],
                self.canvas._display, self.canvas._requested_outline, patch,
            )
            self.canvas.clear_selection()
        self._sync_gestures()
        self._sync_actions()

    def _clear_selection(self):
        if self.current_view == "Grid":
            self.grid.deselect_photos()
            return
        self._deselect_subject()

    def _deselect_subject(self):
        self._selection_visible = False
        self.canvas.clear_selection()
        self._refresh_detail()

    def _cancel_gesture(self):
        if self.canvas.holding_navigation:
            return
        self.pending_strokes.clear(self._draft_key())
        self.canvas.clear_selection()
        self._sync_gestures()
        self._sync_actions()

    def _discard_tool_drafts(self):
        self.pending_strokes.clear_tool(self.retouch.tool)
        self.canvas.clear_selection()
        self._sync_gestures()
        self._sync_actions()

    def _leave_retouch_tool(self):
        if self.retouch.tool == "eraser":
            self._finish_eraser()
        else:
            self._discard_tool_drafts()

    def _finish_eraser(self):
        # Run while the outgoing tool and photo still own the draft.
        if self.current_view != "Retouch" or self.retouch.tool != "eraser":
            return
        key = self._draft_key()
        if key and self.pending_strokes.get(key) and self._editable_mask_row():
            if self.state["photos"][self.active_id]["result"] or self._brush_in_flight():
                self._submit_draft(key)

    def _apply_gesture(self):
        if self.retouch.tool in LASSOS:
            self.canvas.finish_selection()
            return
        if not self.canvas.input_enabled:
            return
        self._submit_draft(self._draft_key())

    def _polygon_pending(self):
        return self.retouch.tool == "polygonal_lasso" and self.canvas.selection_active

    def _sync_draft_controls(self, *_):
        if (hasattr(self, "_commands") and self.current_view == "Retouch"
                and self.retouch.tool == "polygonal_lasso"):
            self._sync_gestures()
            self._sync_actions()

    def _numeric_focus_changed(self, previous, current):
        for widget in (previous, current):
            if widget is not None and widget.window() is self:
                if self._numeric_editor(widget):
                    self._sync_review_badge(self.state.get("photos", {}).get(self.active_id))
                    break

    @staticmethod
    def _numeric_editor(widget):
        while widget is not None:
            if isinstance(widget, QAbstractSpinBox):
                return True
            widget = widget.parentWidget()
        return False

    def _submit_draft(self, key):
        run = self._brush_in_flight()
        if key.photo[1] in self._submitted_strokes and run is None:
            return
        strokes = self.pending_strokes.get(key)
        edit = self.pending_strokes.take(key, clip=self.canvas.brush_bounds,
                                         protect_subject=self.retouch.protect_remove.isChecked())
        if edit is None:
            if strokes:
                self._sync_gestures()
                self._sync_actions()
            return
        if self.canvas._paints_extension:
            edit[f"{key.tool}_extension"] = True
        if key.tool == "eraser":
            # Capture before queuing. A later crop must never reveal extra paint.
            frame = self.canvas.frame
            edit["eraser_frame"] = frame.record if frame else None
        if run:
            # Wait for each completed snapshot, not just the queue acknowledgement.
            run.following.append((key, strokes, edit))
        else:
            self._commit_brush(key, strokes, edit)
        self._sync_gestures()
        self._sync_actions()

    def _commit_brush(self, key, strokes, edit, following=None, undo_after=0, open_crop=False):
        photo = key.photo[1]
        row = self.state["photos"][photo]
        job, result = row["job"], row["result"]
        key = replace(key, revision=job["revision"])
        self._restored_stroke_errors.pop(photo, None)
        self._submitted_strokes[photo] = _StrokeSubmission(
            key, strokes, result["master"], following if following is not None else deque(), undo_after, open_crop,
        )
        if photo == self.active_id and key.tool in {"smooth", "refine_mask", "eraser"}:
            self.smooth_preview.submit(key, strokes, result)
        self._submit("edit", photo, mask_change={"action": "add", "edit": edit})

    def _restore_brush_queue(self, submission, revision):
        # A failed auto-commit must leave subsequent strokes available to retry.
        for key, strokes, _ in reversed(submission.following):
            self.pending_strokes.restore(replace(key, revision=revision), strokes)
        self.pending_strokes.restore(replace(submission.key, revision=revision), submission.strokes)

    def _restore_failed_strokes(self, photos):
        for photo_id, submission in tuple(self._submitted_strokes.items()):
            row = photos.get(photo_id)
            if row is None:
                continue
            revision = row["job"]["revision"]
            result = row.get("result")
            base = submission.key.revision
            if revision == base + 1 and not row["error"] and not submission.rolling_back:
                self.pending_strokes.advance_after_brush(submission.key.photo, base, revision)
                if (photo_id == self.active_id and self.current_view == "Retouch"
                        and self.canvas._photo_key == submission.key.photo):
                    self._brush_display_revision = submission.key.photo, revision
                    if self.canvas._gesture == (submission.key.photo, base) and self.canvas._stroke:
                        self.canvas._gesture = (submission.key.photo, revision)
            if submission.rolling_back and revision > base + 1:
                if result and result["master"] == submission.master:
                    key = DraftKey(submission.key.photo, revision,
                                   submission.key.mode, submission.key.tool)
                    self.pending_strokes.advance_after_brush(key.photo, base + 1, revision)
                    self._restore_brush_queue(submission, revision)
                    self._restored_stroke_errors[photo_id] = key, submission.error
                del self._submitted_strokes[photo_id]
            elif revision > base + 1 or revision == base + 1 and result:
                del self._submitted_strokes[photo_id]
                if revision == base + 1 and submission.following:
                    self._commit_brush(*submission.following.popleft(), following=submission.following,
                                       undo_after=submission.undo_after, open_crop=submission.open_crop)
                elif revision == base + 1:
                    if (submission.open_crop and not submission.undo_after and photo_id == self.active_id
                            and self.current_view == "Retouch" and self.retouch.tool == submission.key.tool):
                        QTimer.singleShot(0, self, self._open_crop)
                    for _ in range(submission.undo_after):
                        self._submit("undo", photo_id, mask_history=True)
            elif revision == base + 1 and row["error"] and not submission.rolling_back:
                submission.rolling_back = True
                submission.error = row["error"]
                QTimer.singleShot(0, lambda photo=photo_id: self._rollback_strokes(photo))

    def _rollback_strokes(self, photo_id):
        submission = self._submitted_strokes.get(photo_id)
        row = self.state["photos"].get(photo_id)
        if (submission and row and row["error"]
                and row["job"]["revision"] == submission.key.revision + 1):
            self._submit("undo", photo_id, mask_history=True)

    def _apply_brush(self, points, inverted):
        # Keep the existing revision queue path available for direct callers.
        self._mask_change({"action": "add", "edit": {
            "kind": "brush", "mask": "subject", "operation": "subtract" if inverted else "add",
            "points": points, "selection": None, "size": 36, "softness": .5,
            "opacity": 1.0, "flow": 1.0,
        }})

    def _start_refinement(self, photo_id, geometry, mode):
        row = self.state["photos"].get(photo_id)
        if not self._can_edit_settings(row):
            self._refinement_failed(photo_id, "The photo is unavailable.")
            return
        result = row["result"]
        if result is None or result.get("deferred_subject"):
            return  # Wait for the latest committed edit's matte.
        if not result.get("exportable", True):
            self._refinement_failed(photo_id, "The current matte is unavailable.")
            return
        ticket = RefinementTicket(row["job"], result.get("source_alpha", result["alpha"]), geometry, mode)
        directory = self._root / "attempts" / str(uuid4())
        try:
            directory.parent.mkdir(exist_ok=True)
            if directory.parent.is_symlink():
                raise ValueError("Expected a private attempt directory")
            future = self._refine_worker.submit(worker.refine_preview, ticket, directory, write_candidate=False)
        except (OSError, RuntimeError, ValueError) as error:
            self._refinement_failed(photo_id, error)
            return
        self._revision_requests[photo_id][0] = "refine_running", {}
        self._refine_futures[future] = ticket, directory
        self._register_processing_work({photo_id: row["job"]["revision"]}, self.state["photos"])
        self._processing.start((photo_id, row["job"]["revision"]), monotonic(), "Refining selection")
        self._refresh_photo_processing(photo_id, row)
        future.add_done_callback(self._refinement_ready.emit)

    def _refinement_failed(self, photo_id, error):
        self._revision_acknowledged(photo_id)
        row = self.state["photos"].get(photo_id)
        name = self._name(row) if row is not None else photo_id
        self.statusBar().showMessage(f"Refinement unavailable for {name}. {error}", 6000)

    @Slot(object)
    def _poll_refinement(self, completed):
        for future, (ticket, directory) in list(self._refine_futures.items()):
            if future is not completed:
                continue
            del self._refine_futures[future]
            photo_id = ticket.job["photo_id"]
            row = self.state["photos"].get(photo_id)
            self._processing.finish((photo_id, ticket.job["revision"]), monotonic())
            try:
                edit = future.result()["edit"]
                if not self._can_edit_settings(row) or row["job"] != ticket.job:
                    raise ValueError("The photo changed while refining.")
            except Exception as error:  # Worker boundary.
                shutil.rmtree(directory, ignore_errors=True)
                self._refresh_photo_processing(photo_id, row)
                self._refinement_failed(photo_id, error)
            else:
                self._submit_photo_event(
                    "edit", photo_id, acknowledge_revision=True, mask_change={"action": "add", "edit": edit},
                )

    def _restore_thumbnail_columns(self):
        settings = self.preferences.settings
        columns = settings.value("workspace/thumbnailColumns", THUMBNAIL_DEFAULT_COLUMNS, type=int)
        if not settings.contains("workspace/thumbnailColumns") and settings.contains("workspace/thumbnailSize"):
            size = min(1000, max(150, settings.value("workspace/thumbnailSize", 205, type=int)))
            width = max(1, self.width() - 2 * self.grid.frameWidth()
                        - self.grid.verticalScrollBar().sizeHint().width() - 1)
            # Older settings represented pixels up to 310, then a percentage
            # of the remaining range through the full-width endpoint.
            if size > 310:
                size = round(310 + (size - 310) / 690 * (max(width, 310) - 310))
            columns = 1 if size >= width else width // size
        self.thumb_size.setValue(THUMBNAIL_MAX_COLUMNS - columns)

    def _save_preferences(self):
        settings = self.preferences.settings
        if not self.isFullScreen():
            settings.setValue("workspace/geometry", self.saveGeometry())
        settings.setValue("workspace/thumbnailColumns", THUMBNAIL_MAX_COLUMNS - self.thumb_size.value())
        self.workspace_settings.auto_advance = self._auto_advance
        self.preferences.save(self.workspace_settings)

    def _resize_cards(self, size):
        columns = THUMBNAIL_MAX_COLUMNS - size
        self.thumb_size.setAccessibleDescription(
            "1 photo across" if columns == 1 else f"{columns} photos across"
        )
        self.grid.set_column_count(columns)

    def selected_ids(self):
        return [
            photo_id for photo_id, item in self._items.items()
            if item.isSelected() and not item.isHidden()
        ]

    def _action_ids(self):
        if self.current_view != "Grid":
            return [self.active_id] if self.active_id else []
        return self.selected_ids()

    def _active_action_id(self):
        if self.current_view != "Grid":
            return self.active_id
        item = self._items.get(self.active_id)
        if item is not None and item.isSelected() and not item.isHidden():
            return self.active_id
        return None

    def _select_all(self):
        if self.current_view == "Grid":
            self.grid.selectAll()

    def _apply_filter(self):
        available = {"All photos"}
        matches = {}
        for photo_id, item in self._items.items():
            row = self.state["photos"][photo_id]
            status = self._display_status(row)
            delivery_status = self._delivery_status(photo_id, row)
            matches[photo_id] = ("Approved" if status == "Reviewed" else status, delivery_status)
            available.update(matches[photo_id])

        model = self.filter.model()
        popup = self.filter._choices_popup
        for index, label in enumerate(FILTERS):
            entry = model.item(index)
            enabled = label in available
            if entry.isEnabled() != enabled:
                entry.setEnabled(enabled)
                if popup is not None:
                    popup.choices.item(index).setFlags(entry.flags())

        selected = self.filter.currentText()
        if selected not in available:
            for item in self._items.values():
                if item.isHidden() and item.isSelected():
                    item.setSelected(False)
            self.filter.setCurrentIndex(0)
            if popup is not None:
                popup.choices.setCurrentRow(0)
            return
        for photo_id, item in self._items.items():
            visible = selected == "All photos" or selected in matches[photo_id]
            item.setHidden(not visible)
        self._sync_actions()

    def _update_grid_counts(self, photos):
        visible = sum(not item.isHidden() for item in self._items.values())
        selected = len(self.selected_ids())
        approved = sum(row["status"] == "Reviewed" and not row["error"] for row in photos.values())
        unit = "photo" if visible == 1 else "photos"
        full = f"{visible} {unit}   ·   {selected} selected   ·   {approved} approved"
        self._grid_count_labels = (full, f"{visible} {unit} · {selected} sel. · {approved} appr.")
        self.grid_counts.setToolTip(full + "\nVisible and selected photos in Grid, plus approvals across the session")
        self._fit_grid_counts()

    def _fit_grid_counts(self):
        if self.current_view != "Grid" or not hasattr(self, "_grid_count_labels"):
            return
        # Leave room for the queue controls, progress and the time estimate.
        margins = self._footer.contentsMargins()
        available = self.width() - margins.left() - margins.right() - 2 * self._footer.horizontalSpacing()
        available -= self._footer_trailing.sizeHint().width()
        metrics = self.grid_counts.fontMetrics()
        full, compact = self._grid_count_labels
        text = full if metrics.horizontalAdvance(full) <= available else compact
        self.grid_counts.setMinimumWidth(min(available, metrics.horizontalAdvance(text) + 2))
        self.grid_counts.setText(text)
        self.grid_counts.setAccessibleName(full)

    def _toggle_grid_approval(self, photo_id):
        if self.current_view != "Grid" or self._approval_feedback is not None or self._host_error:
            return
        selected = self.selected_ids()
        targets = selected if photo_id in selected else [photo_id]
        photos = self.state["photos"]
        if photos[photo_id]["status"] == "Reviewed":
            ids = set(targets)
            keys = tuple(key for key in self.state["approvals"] if key[1] in ids)
            self.controller.submit({"type": "unapprove", "approval_keys": keys})
        elif photo_id in {key[1] for key in self._available_approval_keys(targets)}:
            self._prepare_approval(targets)

    def _grid_current(self, current, previous):
        if self.current_view != "Grid":
            return
        if current is None:
            self._sync_actions()
        elif not current.isHidden():
            self._set_active(current.data(PHOTO_ID))

    def _inspect_card(self, item):
        self._show_view("Retouch", start_id=item.data(PHOTO_ID))

    def _show_view(self, name, *, restart=False, start_id=None):
        if name not in self.views:
            name = "Grid"
        if name == "Grid":
            if self.current_view == "Retouch":
                self._leave_retouch_tool()
            self._brush_display_revision = None
            selection = (QItemSelectionModel.SelectionFlag.ClearAndSelect
                         if self.current_view != "Grid" and len(self.grid.selectedItems()) == 1
                         else QItemSelectionModel.SelectionFlag.NoUpdate)
            self.current_view = name
            self._navigating_retouch = False
            self.canvas.holding_navigation = False
            self.canvas.clear_selection()
            self.canvas.hide_subject_outline()
            self._selection_visible = self.retouch.mode == "refine"
            for photo_id in tuple(self._deferred_grid_activity):
                self._refresh_card(photo_id, self.state["photos"][photo_id])
            self.stack.setCurrentWidget(self.grid_page)
            item = self._items.get(self.active_id)
            if item is not None and not item.isHidden():
                self.grid.setCurrentItem(item, selection)
                self.grid.scrollToItem(item)
            self.grid.setFocus()
        else:
            entering = self.current_view == "Grid" or restart
            if entering:
                selected = self.selected_ids()
                visible = [photo_id for photo_id, item in self._items.items() if not item.isHidden()]
                use_selection = (restart or len(selected) > 1) and (start_id is None or start_id in selected)
                ids = selected if use_selection else visible
                if not ids:
                    self.views[self.current_view].setChecked(True)
                    return
                self.review_subset = ids
                self.canvas.reset_camera()
                self.before.setChecked(False)
                target = start_id or (selected[0] if selected else self.active_id)
                self._set_active(target if target in ids else ids[0])
            self.current_view = name
            self.stack.setCurrentWidget(self.detail)
            self.canvas.setFocus()
        self.views[name].setChecked(True)
        self._sync_actions()
        self._refresh_detail()
        self._summary()

    def _set_active(self, photo_id):
        if photo_id != self.active_id:
            self._finish_eraser()
            self._crop_request = None
            self.active_id = photo_id
            self._navigating_retouch = self.current_view == "Retouch"
            self._brush_display_revision = None
            self._selection_visible = self.retouch.mode == "refine"
            self.canvas.clear_selection()
            row = self.state["photos"][photo_id]
            if row["status"] == "Pending" and not row["error"]:
                self.controller.submit({"type": "prioritize", "photo_id": photo_id})
        self._sync_actions()
        self._refresh_detail()

    def _step(self, offset):
        if self.current_view == "Grid" or self.active_id not in self.review_subset:
            return
        index = self.review_subset.index(self.active_id) + offset
        if 0 <= index < len(self.review_subset):
            self._set_active(self.review_subset[index])

    @staticmethod
    def _display_status(row):
        return "Failed" if row["error"] else row["status"]

    def _delivery_status(self, photo_id, row):
        job = row["job"]
        key = (job["session_id"], photo_id, job["revision"])
        if key in self.state["receipts"]:
            if (self.pending_strokes.has_photo(key[:2], key[2])
                    or photo_id in self._revision_requests
                    or (self.current_view == "Retouch" and photo_id == self.active_id
                        and self._polygon_pending())):
                return "Edited"
            return "Exported"
        work = self._deliveries.get(key)
        if key in self.state["save_errors"] or (work and work.error):
            return "Failed Delivery"
        if key in self.state["saving"]:
            return "Exporting"
        prior = self._latest_receipts.get(key[:2])
        if prior and prior["revision"] < key[2]:
            return "Edited"
        return None

    @staticmethod
    def _name(row):
        job = row["job"]
        name = Path(job["source"]).name
        return name if job["copy_id"] == "original" else f"{name} (Virtual Copy {job['index'] + 1})"

    def _status(self, photo_id, row):
        if row["error"]:
            if row.get("rendition_failed"):
                return f"Lightroom rendition failed · {row['error']}"
            if row.get("recovery_blocked"):
                return f"Recovery blocked · {row['error']}"
            return f"Processing failed · Retry Photo · {row['error']}"
        job = row["job"]
        key = (job["session_id"], photo_id, job["revision"])
        if key in self.state["receipts"]:
            return "Reviewed · Saved to Lightroom"
        if key in self.state["save_errors"]:
            return f"{row['status']} · Save failed · {self.state['save_errors'][key]}"
        work = self._deliveries.get(key)
        if work:
            if work.error:
                return f"Reviewed · Retry Delivery · {work.error}"
            if work.final is not None:
                return "Reviewed · Waiting for Lightroom import"
            return "Reviewed · Saving"
        status = row["status"]
        render = self._processing.running.get((photo_id, job["revision"]))
        if render:
            return render.label
        if status == "Pending":
            if (photo_id, job["revision"]) in self._selection_previews:
                return "Subject selected · Queued"
            if not job.get("sha256") and is_plain_original(job):
                return "Unedited · Waiting for Lightroom"
            return "Queued" if "sha256" in job else "Waiting for Lightroom"
        if row["result"] and is_plain_original(job):
            return "Reviewed · Unedited" if status == "Reviewed" else "Unedited"
        return "Ready" if status == "Needs Review" and not row.get("manual_hold") else status

    @staticmethod
    def _approval_note(row):
        if method := row["approval_method"]:
            return f"Approval method · {method.capitalize()}"
        if row.get("manual_hold"):
            return "Manual review requested"
        return ""

    def _refresh_card(self, photo_id, row):
        self._deferred_grid_activity.discard(photo_id)
        item = self._items[photo_id]
        previous = item.data(CARD) or {}
        if previous.get("loading_path"):
            self._loading_cards.pop(previous["path"], None)
        displayed = displayed_result(row)
        name = self._name(row)
        message = self._status(photo_id, row)
        job = row["job"]
        render = self._processing.running.get((photo_id, job["revision"]))
        status = self._display_status(row)
        cropped = self._crop_cards.get(photo_id)
        pending_crop = self._pending_inward_crop(photo_id, row)
        if pending_crop:
            status, message, render = "Pending", "", None
        if row["error"]:
            render = None
        queued = status == "Pending" and bool(job.get("sha256")) and not pending_crop
        key = (job["session_id"], photo_id, job["revision"])
        toggleable = (status in ("Needs Review", "Reviewed") and render is None
                      and not row.get("recovery_blocked") and key not in self.state["receipts"]
                      and key not in self.state["saving"] and (row["result"] or {}).get("exportable", True))
        if status == "Needs Review" and not render:
            label = "Approve" if toggleable else "Needs Review"
            message = f"{label} · Unedited" if message == "Unedited" else label
        elif status == "Reviewed":
            message = message.replace("Reviewed", "Approved", 1)
        thumbnail = None
        loading_path = None
        path = displayed["master"] if displayed else self._saved_path(row) or (
            job["input"] if job.get("sha256") else None
        )
        if displayed:
            base = displayed.get("local_base") or {}
            if not displayed.get("local_operations") and base.get("result", {}).get("master") == displayed["master"]:
                thumbnail = base.get("pyramid", {}).get("384", {}).get("preview")
                if preview_in_transfer_folder(thumbnail, job["input"]):
                    thumbnail = None
            if job["revision"] == previous.get("revision") == 1:
                original = job["input"]
                if original in (previous.get("path"), previous.get("loading_path")):
                    final_path = path
                    ready = self.cache.get(final_path, display_profile=self.grid.display_profile, enqueue=False)
                    if ready is None or ready.isNull():
                        loading_path = original
                        self._loading_cards[final_path] = photo_id
            if not loading_path:
                self._selection_previews.pop((photo_id, job["revision"]), None)
        interim = (self._selection_previews.get((photo_id, job["revision"]))
                   if not displayed or loading_path else None)
        outline = None
        if isinstance(interim, bytes):
            interim = self._selection_previews[(photo_id, job["revision"])] = QImage.fromData(interim)
        elif isinstance(interim, tuple) and isinstance(interim[0], bytes):
            interim = self._selection_previews[(photo_id, job["revision"])] = tuple(
                QImage.fromData(data) for data in interim
            )
        if isinstance(interim, tuple):
            interim, outline = interim
        if cropped is not None:
            outline = None
            if pending_crop:
                if loading_path:
                    self._loading_cards.pop(path, None)
                    loading_path = None
                interim = cropped[1]
            elif (job["revision"] == cropped[0] + 1 and row["result"] is not None
                  and row["result"].get("exportable", True) and not row["error"]):
                final_path = path
                ready = self.cache.get(final_path, display_profile=self.grid.display_profile, enqueue=False)
                if ready is None or ready.isNull():
                    interim = cropped[1]
                    loading_path = job["input"]
                    self._loading_cards[final_path] = photo_id
                else:
                    self._crop_cards.pop(photo_id, None)
            else:
                self._crop_cards.pop(photo_id, None)
        complete = (row["result"] and row["result"].get("exportable", True) and not row["error"]
                    and cropped is None and previous.get("status") == "Pending"
                    and previous.get("revision") == job["revision"])
        self.grid.update_card_progress(item, job["revision"], render, queued=queued,
                                       complete=bool(complete), failed=bool(row["error"]))
        self.grid.update_card_approval(item, previous, job["revision"], status)
        item.setData(CARD, {
            "name": name, "message": message, "status": status,
            "delivery": self._delivery_status(photo_id, row),
            "revision": job["revision"], "toggleable": toggleable,
            "path": path, "loading_path": loading_path,
            "position": job["index"] + 1,
            "active": render is not None or queued,
            "thumbnail": thumbnail,
            "selection_preview": interim,
            "selection_outline": outline,
            "progress": render.fraction if render else None,
        })
        item.setText(name)
        info = [name, message]
        item.setData(Qt.ItemDataRole.AccessibleTextRole, ", ".join(info))
        if note := self._approval_note(row):
            info.append(note)
        item.setToolTip("\n".join(info))

    @Slot(object)
    def _update_state(self, state):
        previous_state = self.state
        previous = previous_state.get("photos", {})
        self.state = state
        if previous_state.get("receipts") != state["receipts"]:
            self._latest_receipts.clear()
            for key, receipt in state["receipts"].items():
                prior = self._latest_receipts.get(key[:2])
                if prior is None or prior["revision"] < key[2]:
                    self._latest_receipts[key[:2]] = receipt
        self._finish_grid_history()
        self._update_processing_batch(previous, state["photos"])
        self._restore_failed_strokes(state["photos"])
        for photo_id, row in state["photos"].items():
            job = row["job"]
            self.pending_strokes.discard_stale((job["session_id"], photo_id), job["revision"])
            restored = self._restored_stroke_errors.get(photo_id)
            if restored and restored[0].revision != job["revision"]:
                del self._restored_stroke_errors[photo_id]
        for key in tuple(self._selection_previews):
            row = state["photos"].get(key[0])
            if (not row or row["job"]["revision"] != key[1] or row["error"]
                    or (key[1] != 1 and row["result"])):
                del self._selection_previews[key]
        for photo_id, preview in tuple(self._local_previews.items()):
            row = state["photos"].get(photo_id)
            if not row or row["job"]["revision"] != preview["revision"] or row["result"] or row["error"]:
                del self._local_previews[photo_id]
        for photo_id, pending in tuple(self._revision_requests.items()):
            if pending[0][0] == "refine":
                self._send_revision_request(photo_id)
        saving = state["saving"]
        for key in tuple(self._deliveries):
            if key not in saving:
                del self._deliveries[key]
        for key, job in saving.items():
            attempt = state["save_attempts"][key]
            if attempt and key not in self._deliveries:
                work = self._deliveries[key] = _Delivery(
                    job, attempt, final=self._recovered_finals.pop(key, None)
                )
                self._start_delivery(work)
        delivery_changed = any(
            previous_state.get(field) != state[field]
            for field in ("saving", "save_errors", "receipts")
        )
        for photo_id, row in state["photos"].items():
            if photo_id not in self._items:
                item = QListWidgetItem()
                item.setData(PHOTO_ID, photo_id)
                self._items[photo_id] = item
                self.grid.addItem(item)
            if delivery_changed or previous.get(photo_id) != row:
                self._refresh_card(photo_id, row)
        if self.active_id is None and self._items:
            photo_id = self._initial_id if self._initial_id in self._items else next(iter(self._items))
            self.grid.setCurrentItem(self._items[photo_id])
        self._apply_filter()
        # An unrelated import must not rebind the canvas or restage a brush preview.
        if delivery_changed or previous.get(self.active_id) != state["photos"].get(self.active_id):
            self._refresh_detail()
        self._finish_crop()
        self._summary()
        self._confirm_batch()

    def _refresh_export_previews(self):
        if self._export_options_dialog is not None:
            self._export_options_dialog.fields.refresh_source()
        if self.shortcut_dialog is not None and self.shortcut_dialog.export.isVisible():
            self.shortcut_dialog.export.refresh_source()

    @Slot(dict)
    def _update_activity(self, event):
        kind = event["type"]
        if kind in {"storage_wait", "storage_ready"}:
            self._storage_wait = event.get("message")
            self._summary()
            return
        if kind in {"pause", "resume"}:
            self._paused = kind == "pause"
            self.pause_action.setText("Resume Queue" if self._paused else "Pause Queue")
            self.pause_action.setToolTip("Resume the processing queue" if self._paused
                                         else "Pause the processing queue")
            set_tool_icon(self, self.pause_action, "resume" if self._paused else "pause")
            self._summary()
            return
        photo_id = event["photo_id"]
        key = (photo_id, event["revision"])
        row = self.state.get("photos", {}).get(photo_id)
        if kind == "finish":
            self._processing.finish(key, event["timestamp"])
            self._intake_eta.finish(key, event["timestamp"])
            self._refresh_photo_processing(photo_id, row)
            return
        if not row or row["job"]["revision"] != event["revision"] or row["result"] or row["error"]:
            return
        if kind == "local_preview":
            self._local_previews[photo_id] = event
        elif kind == "start":
            self._processing.start(key, event["timestamp"])
            self._intake_eta.start(key, event["timestamp"])
        elif kind == "selection_preview":
            self._selection_previews[key] = event["image"]
        elif kind == "stage" and (render := self._processing.running.get(key)) is not None:
            render.stage(event["stage"], event["seconds"], timestamp=monotonic())
        self._refresh_photo_processing(photo_id, row)

    def _refresh_photo_processing(self, photo_id, row):
        if row:
            if self.current_view == "Grid":
                self._refresh_card(photo_id, row)
            else:
                self._deferred_grid_activity.add(photo_id)
        if self.active_id == photo_id:
            self._refresh_detail()
        self._summary()

    def _toggle_pause(self):
        self.controller.submit({"type": "resume" if self._paused else "pause"})

    def _register_processing_work(self, new_work, previous):
        if not any(
            not self._pending_inward_crop(photo_id, row)
            and (row["status"] == "Pending" and not row["error"]
                 or (photo_id, row["job"]["revision"]) in self._processing.running)
            for photo_id, row in previous.items()
        ):
            self._processing_queue_members.clear()
        self._processing_queue_members.update(new_work)
        self._processing_queue_generation += 1
        if self.processing_bar.completing:
            self.processing_bar.clear_progress()

    def _processing_queue_rows(self, photos):
        return {photo_id: row for photo_id, row in photos.items()
                if self._processing_queue_members.get(photo_id) == row["job"]["revision"]}

    def _update_processing_batch(self, previous, photos):
        timestamp = monotonic()
        for photo_id in tuple(self._intake_eta.pending.intersection(photos)):
            row = photos[photo_id]
            initial = row["job"]["revision"] == 1
            if initial and row["job"].get("sha256"):
                self._intake_eta.receive(photo_id)
            if row["status"] != "Pending" or row["error"] or not initial:
                self._intake_eta.settle(
                    photo_id, timestamp, completed=bool(initial and not row["error"] and row["result"]
                                                         and row["result"].get("exportable", True)),
                )
        new_work = {
            photo_id: row["job"]["revision"] for photo_id, row in photos.items()
            if row["status"] == "Pending" and not row["error"]
            and not self._pending_inward_crop(photo_id, row) and (
                not (prior := previous.get(photo_id)) or prior["status"] != "Pending"
                or prior["job"]["revision"] != row["job"]["revision"]
            )
        }
        if new_work:
            self._register_processing_work(new_work, previous)
        identity = self.processing_bar.identity
        if identity is None:
            return
        successful = {
            (photo_id, row["job"]["revision"]) for photo_id, row in photos.items()
            if row["result"] and row["result"].get("exportable", True) and not row["error"]
            and (prior := previous.get(photo_id)) and prior["status"] == "Pending"
            and prior["job"]["revision"] == row["job"]["revision"]
        }
        queue = self._processing_queue_rows(photos)
        if (identity[0] == "photo" and identity[1:] in successful) or (
            identity == ("queue", self._processing_queue_generation)
            and any(photo_id in queue for photo_id, _ in successful) and all(
                row["status"] != "Pending" and not row["error"]
                and (not row["result"] or row["result"].get("exportable", True))
                for row in queue.values()
            )
        ):
            self.processing_bar.finish_progress()

    def _show_export_progress(self):
        active = {key for key, work in self._deliveries.items() if not work.error}
        batch = self._export_progress
        now = monotonic()
        if active and (batch is None or not active.issubset(batch.pending)):
            # A new save or retry starts a fresh measurement for outstanding work.
            batch = self._export_progress = ExportProgress(active, now)
        if batch is None:
            return False
        published = {key for key, work in self._deliveries.items() if work.final is not None}
        batch.update(active, published, self.state["receipts"], now)
        if not active:
            self._export_progress = None
            if not batch.failed:
                self.processing_bar.finish_progress()
            return False
        description = f"Exporting to Lightroom · {len(batch.confirmed)} of {batch.total} imported"
        if batch.failed:
            description += f" · {len(batch.failed)} failed"
        self.processing_bar.show_progress(
            ("export", batch), batch.steps, 2 * batch.total, description,
        )
        return True

    def _summary(self):
        if self._host_error:
            self.processing_bar.clear_progress()
            self._update_intake_eta()
            return
        photos = self.state.get("photos", {})
        quiet = {photo_id for photo_id, row in photos.items() if self._pending_inward_crop(photo_id, row)}
        renders = [render for (photo_id, revision), render in self._processing.running.items()
                   if photo_id in photos and photo_id not in quiet
                   and photos[photo_id]["job"]["revision"] == revision]
        active = bool(renders)
        done = sum(
            (row["status"] != "Pending" or bool(row["error"]))
            and (photo_id, row["job"]["revision"]) not in self._processing.running
            for photo_id, row in photos.items()
        )
        waiting = {photo_id for photo_id, row in photos.items()
                   if row["status"] == "Pending" and not row["error"] and photo_id not in quiet}
        if self._show_export_progress():
            self.processing_bar.setAccessibleName("Export progress")
        elif quiet and not active and not waiting:
            self.processing_bar.clear_progress()
        elif not self.processing_bar.completing:
            self.processing_bar.setAccessibleName("Photo processing progress")
            if not photos and self._initial_unsaved_count:
                self.processing_bar.show_progress(("opening",), None, 1, "Opening Lightroom session")
            elif active or waiting:
                self._show_processing_progress(photos, waiting)
            else:
                self.processing_bar.clear_progress()
        self._update_intake_eta()
        self.queue_controls.setVisible(
            (active or bool(waiting) or self.cancel.isEnabled() and self._active_action_id() not in quiet)
            or self._paused or self.retry.isEnabled()
        )
        self._fit_grid_counts()
        if self._storage_wait:
            self.statusBar().showMessage(self._storage_wait)
        elif self.current_view == "Grid":
            messages = []
            if self._paused:
                messages.append(f"Queue paused · {len(photos) - done} remaining")
            failed = sum(bool(row["error"]) for row in photos.values())
            if failed:
                messages.append(f"{failed} failed" + (" · Retry Photo" if self.retry.isEnabled() else ""))
            if self.retry_delivery.isEnabled():
                messages.append("File → Retry Delivery" if self.width() < 900
                                else "Delivery interrupted · File → Retry Delivery")
            elif self.state.get("save_errors"):
                messages.append("Save failed · Check the affected photo")
            elif self._export_progress:
                messages.append("Waiting for Lightroom import" if self._export_progress.pending.issubset(
                    self._export_progress.published) else "Exporting to Lightroom")
            if messages:
                self.statusBar().showMessage("  ·  ".join(messages))
                if self._export_progress:
                    self._status_message_changed(self.statusBar().currentMessage())
            else:
                self.statusBar().clearMessage()
        else:
            key, error = self._restored_stroke_errors.get(self.active_id, (None, None))
            if error and key == self._draft_key() and self.pending_strokes.get(key):
                status = self.statusBar()
                message = error
                if "The painted area needs more clean samples" in error:
                    message = "Not enough clean pixels. Try a smaller stroke."
                status.showMessage(message)
                status.setToolTip(error)
                status.setAccessibleDescription(error)
                self._footer_status.setToolTip(error)
                self._footer_status.setAccessibleDescription(error)
            else:
                self.statusBar().clearMessage()

    def _update_intake_eta(self):
        identity = self.processing_bar.identity
        photos = self.state.get("photos", {})
        pending = self._intake_eta.pending
        text = ""
        if identity and identity[0] == "export" and self._export_progress:
            estimate = self._export_progress.text(monotonic())
            text = estimate or "Exporting"
            self.intake_eta.setToolTip(f"Exporting · {estimate}" if estimate else "Exporting")
            if self.intake_eta.fontMetrics().horizontalAdvance(text) > self.intake_eta.minimumWidth():
                text = text.removeprefix("About ")
        elif identity and not self._paused and not self._storage_wait and not self.processing_bar.completing:
            if identity[0] == "photo":
                initial_work = identity[2] == 1 and identity[1] in pending
            else:
                initial_work = identity[0] == "queue" and all(
                    row["job"]["revision"] == 1 and photo_id in pending
                    for photo_id, row in self._processing_queue_rows(photos).items()
                    if row["status"] == "Pending" and not row["error"]
                )
            if initial_work:
                text = self._intake_eta.text(monotonic(), self._processing.running)
        if not identity or identity[0] != "export":
            self.intake_eta.setToolTip("")
        if text != self.intake_eta.text():
            self.intake_eta.setText(text)
        self.intake_eta.setVisible(bool(text))
        self._fit_grid_counts()
        if text and not self._intake_timer.isActive():
            self._intake_timer.start()
        elif not text:
            self._intake_timer.stop()

    def _show_processing_progress(self, photos, waiting):
        if self.current_view == "Retouch" and (row := photos.get(self.active_id)):
            key = self.active_id, row["job"]["revision"]
            render = None if self._pending_inward_crop(self.active_id, row) else self._processing.running.get(key)
            if render or self.active_id in waiting:
                value = render.step if render and render.step else None
                self.processing_bar.show_progress(
                    ("photo", *key), value, STEPS, f"Processing {self._name(row)}",
                    moving=bool(render) or not self._paused,
                )
                return
        queue = self._processing_queue_rows(photos)
        running = [self._processing.running.get((photo_id, row["job"]["revision"]))
                   for photo_id, row in queue.items()]
        done = sum(render is None and row["status"] != "Pending"
                   for row, render in zip(queue.values(), running, strict=True))
        complete = done * STEPS + sum(render.step for render in running if render is not None)
        self.processing_bar.show_progress(
            ("queue", self._processing_queue_generation), complete, max(1, len(queue) * STEPS),
            f"{done} of {len(queue)} photos finished", moving=any(running) or not self._paused,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "processing_bar"):
            self.processing_bar.setFixedWidth(200 if event.size().width() >= 1024 else 96)
            if self._export_progress:
                self._update_intake_eta()
                self._status_message_changed(self.statusBar().currentMessage())
            else:
                self._fit_grid_counts()
        if hasattr(self, "_save_count"):
            self._balance_header()

    @Slot(str)
    def _show_error(self, message):
        self._host_error = message
        self._finish_crop()
        self.statusBar().showMessage(message)
        self._sync_actions()

    @Slot(tuple)
    def _preview_ready(self, key):
        self._finish_crop()
        request = getattr(self, "_crop_request", None)
        if request and key[:2] == (request[0], 1800):
            self._crop_request = None
            if request[1] == self._draft_key() and not QApplication.activeModalWidget():
                self._open_crop()
        if isinstance(key[1], tuple) or key[1] in THUMBNAIL_PREVIEW_EDGES:
            if key[1] != THUMBNAIL_PREVIEW_EDGES[-1] and key[0] in self._loading_cards:
                ready = self.cache.get(key[0], display_profile=self.grid.display_profile, enqueue=False)
                if ready is not None and not ready.isNull():
                    photo_id = self._loading_cards.pop(key[0])
                    self._crop_cards.pop(photo_id, None)
                    self._selection_previews.pop((photo_id, 1), None)
                    item = self._items[photo_id]
                    card = item.data(CARD)
                    item.setData(CARD, {**card, "loading_path": None, "selection_preview": None,
                                        "selection_outline": None})
            self.grid.viewport().update()
        elif self.current_view == "Retouch":
            self._refresh_detail()

    def _saved_path(self, row):
        job = row["job"]
        key = (job["session_id"], job["photo_id"], job["revision"])
        return self.state["receipts"].get(key, {}).get("final_path")

    @staticmethod
    def _before_geometry(original, commits, frame):
        """Map the original rendition to the displayed edit without resampling it on disk."""
        transform = QTransform()
        size = None
        if commits:
            shape, *_ = worker._tiff_format(Path(original))
            for commit in commits:
                committed = Frame.from_settings(commit["settings"], shape)
                a, b = committed.matrix()
                transform *= QTransform(a[0], b[0], a[1], b[1], a[2], b[2])
                shape = committed.height, committed.width
            size = QSize(shape[1], shape[0])
        if frame:
            a, b = frame.matrix()
            transform *= QTransform(a[0], b[0], a[1], b[1], a[2], b[2])
            size = QSize(frame.width, frame.height)
        return transform, size

    def _refresh_detail(self, *_):
        if self.canvas.crop_preview is not None:
            self._finish_crop()
        if self.current_view != "Retouch":
            self._subject_priority = None
            return
        self.retouch.set_selection_visible(self._selection_visible)
        row = self.state["photos"].get(self.active_id)
        if row is None:
            return
        self._sync_lasso_preview(row)
        result, job = displayed_result(row), row["job"]
        if not result:
            result = row.get("last_valid_result")
        subject_pending = bool((row["result"] or {}).get("deferred_subject"))
        priority = (self.active_id, job["revision"]) if subject_pending else None
        if self._subject_priority != priority:
            self._subject_priority = priority
            if priority is not None and self._can_change_revision(row):
                self._submit_photo_event("prepare_subject", self.active_id)
        saved_path = self._saved_path(row)
        original = job["input"] if job.get("sha256") else None
        before = (self.before.isChecked() or result is None) and not (saved_path and result is None)
        path = original if before else result["master"] if result else saved_path
        local_preview = self._local_previews.get(self.active_id) if not before else None
        local_image = self.cache.get(local_preview["preview"], detail=True) if local_preview else None
        image = self.cache.get(path, detail=True, current_detail=True)
        photo_key = job["session_id"], self.active_id
        if self.canvas.holding_navigation and photo_key == self.canvas._photo_key:
            # Reversing direction has brought the displayed photo back into focus.
            # Its Before rendition can still be loading independently.
            self.canvas.holding_navigation = False
            self._navigating_retouch = False
            self.canvas.reset_camera()
            self.zoom.setEnabled(True)
            self.fit.setEnabled(True)
            self.before.setEnabled(bool(result and original))
            self._sync_detail_position(row)
            self._sync_actions()
        navigating = (self._navigating_retouch and photo_key != self.canvas._photo_key
                      and not self.canvas.image.isNull())
        if navigating and path and image is None:
            self._hold_retouch_navigation(row)
            return
        comparing = (photo_key == self.canvas._photo_key and before != self.canvas._comparison
                     and (self.canvas.displayed_path or not self.canvas.image.isNull()))
        if comparing and image is None and path:
            # Leave the current rendition and its tiles on screen until the
            # requested preview arrives. The cache callback rechecks the active
            # photo and the current Before button state.
            self._sync_gestures()
            return
        if comparing and (image is None or image.isNull()):
            self._comparison_unavailable()
            return
        self.canvas.message = (
            self._status(self.active_id, row) if not path else
            "Loading preview…" if image is None else "Preview unavailable"
        )
        frame = Frame.from_record(result["frame"]) if result and result.get("frame") else None
        comparison_transform = working_size = brush_subject = None
        if before and original and result:
            commits = result.get("committed_frames", job.get("committed_frames", ()))
            try:
                comparison_transform, working_size = self._before_geometry(original, commits, frame)
            except (OSError, ValueError, TypeError, RuntimeError, MemoryError):
                if comparing:
                    self._comparison_unavailable()
                    return
                self.canvas.message = "Original preview unavailable"
                path = image = None
        has_subject = bool(result and result.get("alpha"))
        if not before and result and self.retouch.tool == "smooth":
            subject = result.get("native_masks", {}).get("subject") or result.get("alpha")
            brush_subject = self.cache.get(subject, detail=True, mask="subject") or QImage()
        elif not before and result and self.retouch.tool == "remove":
            masks = result.get("source_native_masks" if frame else "native_masks", {})
            subject = masks.get("subject") or result.get("source_alpha") or result.get("alpha")
            brush_subject = self.cache.get(subject, detail=True, mask="protected") or QImage()
        overlay = native_mask = None
        if self.workspace_settings.red_alpha_mask and self._selection_visible and has_subject and not before:
            # Use the display-frame mask for both the fit proxy and native zoom tiles.
            subject = result.get("native_masks", {}).get("subject")
            if subject:
                native_mask = (subject, "subject")
            mask_path = subject or result["alpha"]
            inspecting = photo_key == self.canvas._photo_key and self.canvas.is_inspecting
            if local_image is not None and not local_image.isNull() and not inspecting:
                mask_path = local_preview.get("preview_mask")
            overlay = self.cache.get(mask_path, detail=True, mask="subject")
        replaces_lasso = False
        if (not before and photo_key == self.canvas._photo_key and not self.canvas._comparison
                and frame == self.canvas.frame and self.canvas.displayed_path
                and path != self.canvas._identity[2]):
            edits = edits_for(job)
            replaces_lasso = bool(edits and edits[-1]["kind"] in LASSOS)
        needs_selection = not before and self._selection_visible and has_subject
        if (navigating and image is not None and not image.isNull() and needs_selection
                and self.workspace_settings.red_alpha_mask and overlay is None):
            self._hold_retouch_navigation(row)
            return
        if ((comparing or replaces_lasso) and (image is None or (
                needs_selection and self.workspace_settings.red_alpha_mask and overlay is None))):
            # Hold the displayed pair while its replacement photo or coverage decodes.
            self._sync_gestures()
            return
        if ((comparing or replaces_lasso) and needs_selection
                and not self.workspace_settings.red_alpha_mask):
            size = (QSize(frame.source_width, frame.source_height) if frame
                    else self.canvas.working_size)
            path_to_alpha = result.get("source_alpha", result["alpha"])
            masks = result.get("source_native_masks" if frame else "native_masks", {})
            if not self.canvas.prepare_subject_outline(photo_key, size, masks.get("subject"), path_to_alpha):
                self._sync_gestures()
                return
        was_holding = self.canvas.holding_navigation
        self._navigating_retouch = False
        failed_before = self._retouch_preview_failed
        self._retouch_preview_failed = bool(path and image is not None and image.isNull())
        self.canvas.set_source(
            photo_key, job["revision"], path,
            image if image is not None else QImage(), overlay or QImage(), frame=frame, native_mask=native_mask,
            local_proxy=local_image, comparison=before,
            source_revision=result["revision"] if result and not before else None,
            comparison_transform=comparison_transform, working_size=working_size, brush_subject=brush_subject,
        )
        self._sync_gestures()
        self.zoom.setEnabled(bool(path) and not self._retouch_preview_failed)
        self.fit.setEnabled(self.zoom.isEnabled())
        self.before.setEnabled(bool(result and original))
        self._sync_detail_position(row)
        if was_holding or failed_before != self._retouch_preview_failed:
            self._sync_actions()
        else:
            self._sync_retouch_actions()
            self._sync_review_badge(row)

    def _hold_retouch_navigation(self, row):
        self.canvas.hold_for_navigation()
        self.zoom.setEnabled(False)
        self.fit.setEnabled(False)
        self.before.setEnabled(False)
        self._sync_detail_position(row)
        self._sync_gestures()
        self._sync_actions()

    def _sync_detail_position(self, row):
        index = self.review_subset.index(self.active_id)
        position = f"{index + 1} of {len(self.review_subset)}"
        self.position.setText(position)
        name = self._name(row)
        self.photo_name.setText(name)
        width = QFontMetrics(self.photo_name.font()).horizontalAdvance(name) + 3
        self.detail_title.setMaximumWidth(width)
        self._balance_header()
        self._balance_detail_controls()
        self.prev.setEnabled(index > 0)
        self.next.setEnabled(index + 1 < len(self.review_subset))

    def _comparison_unavailable(self):
        with QSignalBlocker(self.before):
            self.before.setChecked(self.canvas._comparison)
        self._sync_gestures()
        self.statusBar().showMessage("Comparison preview unavailable", 4000)

    def _sync_review_badge(self, row):
        if not row or self.current_view != "Retouch":
            return
        status = self._display_status(row)
        message = self._status(self.active_id, row)
        hint = self.bindings["apply_strokes"][0]
        focus = QApplication.focusWidget()
        revision = self.active_id, row["job"]["revision"]
        draft = self._draft_key()
        crop = self.canvas.crop_preview
        if crop and crop[0] == self.active_id and revision[1] in (crop[1], crop[1] + 1):
            message = ""
        if self.canvas.holding_navigation:
            label = "Loading preview…"
        elif focus is not None and focus.window() is self and self._numeric_editor(focus):
            label = "Return to commit value"
        elif self._polygon_pending():
            label = (f"{hint} to close selection" if len(self.canvas.selection_points) >= 3
                     else "Add at least 3 points")
        elif self.pending_strokes.get(draft) and not self.before.isChecked():
            label = f"{hint} to apply"
        elif draft and self.pending_strokes.has_photo(draft.photo, draft.revision):
            label = "Apply or cancel pending edits"
        elif revision in self._processing.running or status == "Pending":
            label = ""
        elif status in {"Needs Review", "Reviewed"}:
            label = "Unedited" if message in {"Unedited", "Reviewed · Unedited"} else ""
            if status == "Reviewed" and message.startswith("Reviewed · "):
                detail = message.removeprefix("Reviewed · ")
                job = row["job"]
                work = self._deliveries.get((job["session_id"], self.active_id, job["revision"]))
                if detail.startswith("Save failed"):
                    label = "Save failed"
                elif work and work.error:
                    label = "Delivery interrupted · Retry Delivery"
                else:
                    label = detail
        elif status == "Failed":
            label = "Processing failed · Retry Photo" if self.retry.isEnabled() else "Failed"
        else:
            label = message
        if self.photo_status.text() != label:
            self.photo_status.setText(label)
            self.photo_status.setAccessibleName(label)
        diagnostic = "Manual mask" if row["job"].get("foreground_mask") else DEFAULT_QUALITY
        details = [message, self._approval_note(row)]
        if row["result"] and row["result"].get("alpha"):
            details.append(f"Subject selection · {diagnostic}")
        self.photo_status.setToolTip("\n".join(filter(None, details)))

    def _sync_lasso_preview(self, row):
        preview = self.canvas.lasso_preview
        if preview is None:
            return
        job = row["job"]
        if (preview.photo != (job["session_id"], self.active_id) or row["error"]
                or job["revision"] not in (preview.revision, preview.revision + 1)):
            self.canvas.lasso_preview = None
            return
        if job["revision"] == preview.revision + 1 and (result := row["result"]):
            if result.get("exportable", True):
                preview.final_master = result["master"]
            else:
                self.canvas.lasso_preview = None

    def _sync_retouch_actions(self):
        for action, button in self._retouch_shortcut_actions.values():
            action.setEnabled(self.current_view == "Retouch" and button.isEnabled())

    def _sync_actions(self):
        if not hasattr(self, "approve_all"):
            return
        self._sync_retouch_actions()
        self._refresh_export_previews()
        photos = self.state.get("photos", {})
        # A draft can change the current card before a new revision is submitted.
        item = self._items.get(self.active_id)
        if item is not None and self.active_id in photos and (card := item.data(CARD)):
            status = self._delivery_status(self.active_id, photos[self.active_id])
            if card["delivery"] != status:
                item.setData(CARD, {**card, "delivery": status})
                self._apply_filter()
        active = photos.get(self._active_action_id(), {})
        selected_ids = self._action_ids()
        selected = [photos[photo_id] for photo_id in selected_ids]
        available = self._host_error is None
        idle = available and self._approval_feedback is None
        holding = self.current_view == "Retouch" and self.canvas.holding_navigation
        self._update_grid_counts(photos)
        self.pause_action.setEnabled(available and (self._paused or any(
            row["status"] == "Pending" and not row["error"] for row in photos.values()
        )))
        self.retry.setEnabled(
            available and bool(active.get("error"))
            and not active.get("recovery_blocked") and not active.get("rendition_failed")
        )
        stopping = self._stop_import_targets()
        self.cancel.setEnabled(available and bool(stopping or self._can_cancel_edit()))
        self.cancel.setToolTip(
            f"Use the Lightroom originals for {len(stopping)} selected photos" if len(stopping) > 1
            else "Use the Lightroom original for this photo" if stopping
            else "Cancel processing for the active photo"
        )
        preparing_grid_history = self.current_view == "Grid" and self._grid_history_request is not None
        self.revert_original.setEnabled(not holding and not preparing_grid_history and bool(
            self._revision_targets(can_revert_original)
        ))
        self.perform_import_processing.setEnabled(not holding and not preparing_grid_history and bool(
            self._revision_targets(can_perform_import_processing)
        ))
        self.review_selected.setEnabled(self.current_view == "Grid" and bool(selected))
        approvable = {key[1] for key in self._available_approval_keys()}
        self.approve_selected.setEnabled(idle and bool(approvable.intersection(selected_ids)))
        self.approve_all.setEnabled(idle and bool(approvable))
        editable = not holding and self._can_edit_settings(active)
        self.crop_action.setEnabled(self.current_view == "Retouch" and editable and bool(active.get("result")))
        self.frame_action.setEnabled(editable and bool((active.get("result") or {}).get("alpha")))
        self.sync_settings.setEnabled(available and self.current_view == "Grid" and bool(active) and len(selected) > 1)
        self.save_preset.setEnabled(available and bool(active))
        can_edit_selected = any(map(self._can_edit_settings, selected))
        self.load_preset.setEnabled(not holding and can_edit_selected)
        self.mark_review.setEnabled(available and not holding and any(
            (row["status"] == "Reviewed" or not row.get("manual_hold"))
            and not row.get("recovery_blocked")
            and (row["job"]["session_id"], row["job"]["photo_id"], row["job"]["revision"])
            not in self.state["receipts"].keys() | self.state["saving"].keys()
            for row in selected
        ))
        if hasattr(self, "save_reviewed"):
            save_count = len(self._available_save_snapshot())
            save_enabled = available and self._export_options_dialog is None and bool(save_count)
            self.save_reviewed.setEnabled(save_enabled)
            self._update_save_button(save_count)
            self.retry_delivery.setEnabled(
                available and any(work.error and not work.finished for work in self._deliveries.values())
            )
        if self.background_action is not None:
            self.background_action.setEnabled(bool(self._editable_mask_row()))
        self.surface_action.setEnabled(bool(self._editable_mask_row()))
        self.select_all.setEnabled(self.current_view == "Grid" and bool(photos))
        self.deselect_all.setEnabled(self.current_view == "Grid" and (
            self.grid.selectionModel().hasSelection() or self.grid.currentIndex().isValid()
        ))
        single_photo = self.current_view == "Retouch"
        self.reset_action.setEnabled(self._can_reset(active))
        for redo, action, label in ((False, self.undo_action, "Undo"), (True, self.redo_action, "Redo")):
            if single_photo:
                enabled = self._can_redo(active) if redo else self._can_undo(active)
            else:
                group, enabled = self._grid_history_actions(redo)
                if group:
                    count = len(group.checkpoints)
                    noun = "Photo" if count == 1 else "Photos"
                    label = f"{label} {_GRID_HISTORY_COMMANDS[group.command]} ({count} {noun})"
            action.setText(label)
            action.setEnabled(enabled)
        self.approve_and_advance.setEnabled(single_photo and idle and self.active_id in approvable)
        approved = single_photo and active.get("status") == "Reviewed"
        action = self.detail_approve_action
        job = active.get("job", {})
        identity = (self.active_id, job["revision"]) if single_photo and job else None
        feedback = self._approval_feedback
        busy = bool(identity and feedback and (job["session_id"], *identity) in feedback["keys"])
        self.detail_approve.set_approved(approved, identity=identity, busy=busy)
        label = action.text()
        action.setToolTip(shortcut_tooltip(
            label, shortcut_hint(self.bindings, "toggle_approval", primary=True)
        ))
        self.detail_approve.setAccessibleDescription(
            "Mark this photo as Needs Review" if approved else "Mark this photo approved"
        )
        draft = self._draft_key()
        pending = single_photo and (
            self._polygon_pending() or (draft and self.pending_strokes.has_photo(draft.photo, draft.revision))
        )
        action.setEnabled(single_photo and idle and not pending and (
            self.mark_review.isEnabled() if approved else self.active_id in approvable
        ))
        self._update_panels()
        self._sync_review_badge(active)
        if self._close_dialog is not None:
            self._sync_close_dialog()
        if hasattr(self, "processing_bar"):
            self._summary()

    def _update_save_button(self, count):
        self._save_count = count
        full = f"{_SAVE_APPROVED} ({count})"
        self.save_button.setAccessibleName(full)
        photo_count = f"{count} approved photo" if count == 1 else f"{count} approved photos"
        self.save_button.setToolTip(f"Choose export settings for {photo_count}")
        self.save_button.setEnabled(self.save_reviewed.isEnabled())
        if self.current_view == "Grid":
            self._balance_header()

    def _submit(self, kind, photo_id, **fields):
        if kind == "undo" and self.smooth_preview.token and self.smooth_preview.token[0].photo[1] == photo_id:
            self.smooth_preview.clear()
        if kind in {"edit", "undo", "reset", "retry", "refine"}:
            if self.canvas.lasso_preview and self.canvas.lasso_preview.photo[1] == photo_id:
                self.canvas.lasso_preview = None
                self.canvas._redraw()
            pending = self._revision_requests.setdefault(photo_id, deque())
            pending.append((kind, fields))
            if len(pending) == 1:
                self._send_revision_request(photo_id)
        else:
            self._submit_photo_event(kind, photo_id, **fields)

    def _send_revision_request(self, photo_id):
        kind, fields = self._revision_requests[photo_id][0]
        if kind == "refine":
            self._start_refinement(photo_id, **fields)
        else:
            self._submit_photo_event(kind, photo_id, acknowledge_revision=True, **fields)

    @Slot(str)
    def _revision_acknowledged(self, photo_id):
        pending = self._revision_requests[photo_id]
        kind, fields = pending.popleft()
        submission = self._submitted_strokes.get(photo_id)
        row = self.state["photos"].get(photo_id)
        preview = self.canvas.lasso_preview
        if (preview and preview.photo[1] == photo_id and kind == "edit"
                and row and row["job"]["revision"] == preview.revision):
            self.canvas.lasso_preview = None
        if submission and row:
            revision = row["job"]["revision"]
            if kind == "edit" and "mask_change" in fields and revision == submission.key.revision:
                if self.smooth_preview.token and self.smooth_preview.token[0] == submission.key:
                    self.smooth_preview.clear()
                self._restore_brush_queue(submission, revision)
                del self._submitted_strokes[photo_id]
            elif kind == "undo" and submission.rolling_back:
                submission.rolling_back = False
        if pending:
            self._send_revision_request(photo_id)
        else:
            del self._revision_requests[photo_id]
            self._finish_grid_history()
            if row and photo_id in self._crop_cards:
                self._refresh_card(photo_id, row)
                self._summary()
            self._finish_crop()
            self._sync_actions()
            if self.active_id == photo_id:
                self._refresh_detail()

    def _submit_photo_event(self, kind, photo_id, **fields):
        job = self.state["photos"][photo_id]["job"]
        self.controller.submit({
            "type": kind, "session_id": job["session_id"],
            "photo_id": photo_id, "revision": job["revision"], **fields,
        })

    def _submit_active(self, kind):
        photo_id = self._active_action_id()
        if photo_id is not None:
            self._submit(kind, photo_id)

    def _mark_review(self):
        for photo_id in self._action_ids():
            self._submit("mark_needs_review", photo_id)

    def _toggle_approval(self):
        if self.current_view != "Retouch":
            return
        row = self.state["photos"].get(self.active_id, {})
        if row.get("status") == "Reviewed":
            self._submit("mark_needs_review", self.active_id)
        else:
            self._approve_active(self._auto_advance)

    def _toggle_active_review(self):
        """Use the same review target as the badge in each workspace."""
        if self._approval_feedback is not None or self._host_error:
            return
        photo_id = self._active_action_id()
        if self.current_view == "Grid":
            selected = self.selected_ids()
            if selected:
                self._toggle_grid_approval(photo_id or selected[0])
            return
        if not photo_id or not self.detail_approve_action.isEnabled():
            return
        row = self.state["photos"][photo_id]
        job = row["job"]
        key = (job["session_id"], photo_id, job["revision"])
        if key in self.state["saving"] or key in self.state["receipts"]:
            return
        if row["status"] == "Reviewed":
            self._submit("mark_needs_review", photo_id)
        else:
            self._prepare_approval([photo_id])

    def _approve_active(self, advance):
        if self.current_view != "Retouch":
            return
        active = self._active_action_id()
        if active and self.state["photos"][active]["status"] == "Needs Review":
            self._prepare_approval([active], advance_from=active if advance else None)
        elif advance and active and self.state["photos"][active]["status"] == "Reviewed":
            self._step(1)

    def _available_approval_keys(self, photo_ids=None):
        blocked = set(self._revision_requests)
        if self.current_view == "Retouch" and self.active_id is not None:
            row = self.state["photos"].get(self.active_id)
            if self._polygon_pending() or not self._inspection_ready(row, allow_before=True):
                blocked.add(self.active_id)
        return tuple(key for key in approval_keys(self.state, photo_ids)
                     if key[1] not in blocked and not self.pending_strokes.has_photo(key[:2], key[2]))

    def _prepare_approval(self, photo_ids=None, *, advance_from=None):
        if self._approval_feedback is not None or self._host_error:
            return
        keys = self._available_approval_keys(photo_ids)
        if not keys:
            return
        event = {"type": "prepare_approval", "approval_keys": keys}
        self._approval_feedback = {"advance_from": advance_from, "request": None, "keys": keys}
        self._sync_actions()
        self.controller.submit(event)

    def _confirm_batch(self):
        feedback = self._approval_feedback
        if feedback is None:
            return
        batch = self.state["approval_batch"]
        if batch is None:
            if feedback["request"] is not None:
                photo_id = feedback["advance_from"]
                if photo_id and self.active_id == photo_id and self.state["photos"][photo_id]["status"] == "Reviewed":
                    self._step(1)
                self._approval_feedback = None
                self._sync_actions()
            return
        if feedback["request"] == batch["request_id"]:
            return
        feedback["request"] = batch["request_id"]
        self.controller.submit({
            "type": "confirm_approval", "request_id": batch["request_id"], "accept_warnings": True,
        })

    def _export_preview_photos(self):
        photos = []
        for photo_id in self._action_ids():
            row = self.state["photos"][photo_id]
            result = displayed_result(row)
            master = result and result.get("master")
            revision = (result or row["job"])["revision"]
            capture = row["job"].get("input")
            photos.append((Path(master) if master else None, revision, self._name(row),
                           Path(capture) if capture else None))
        return tuple(photos)

    def _show_export_settings(self, *, snapshot=None):
        if self._export_options_dialog is not None:
            self._export_options_dialog.raise_()
            return
        photos = self._export_preview_photos
        prior = {}
        if snapshot is not None:
            prior = {key: self._latest_receipts[key[:2]] for key in snapshot
                     if key[:2] in self._latest_receipts}
            preview = tuple(
                (Path(job["master"]), job["revision"], self._name({"job": job}),
                 Path(job["input"]) if job.get("input") else None)
                for job in snapshot.values()
            )
            photos = lambda: preview
        dialog = _ExportOptions(
            self, self._export_settings, photos=photos, scratch=self._root,
            save_count=len(snapshot) if snapshot is not None else None,
            previous_exports=prior,
        )
        self._export_options_dialog = dialog

        def finish(answer):
            self._export_options_dialog = None
            if answer == QDialog.DialogCode.Accepted:
                self._export_settings = dialog.settings()
                self._has_session_export_override = True
                if snapshot is not None:
                    self._save_export_snapshot(
                        snapshot, self._export_settings, overwrite_receipts=dialog.overwrite_receipts(),
                    )
            self._sync_actions()

        dialog.finished.connect(finish)
        self._sync_actions()
        dialog.open()

    def _available_save_snapshot(self):
        return {
            key: result for key, result in save_snapshot(self.state).items()
            if key[1] not in self._revision_requests
            and not self.pending_strokes.has_photo(key[:2], key[2])
        }

    def _open_save_settings(self):
        snapshot = self._available_save_snapshot()
        if snapshot:
            self._show_export_settings(snapshot=snapshot)

    def _save_export_snapshot(self, snapshot, settings, *, overwrite_receipts=None):
        current = self._available_save_snapshot()
        confirmed = {key: result for key, result in snapshot.items() if current.get(key) == result}
        if confirmed:
            overwrite = {key: receipt for key, receipt in (overwrite_receipts or {}).items()
                         if key in confirmed and receipt == self._latest_receipts.get(key[:2])}
            self.controller.submit({
                "type": "save_reviewed", "snapshot": confirmed, "attempt_id": uuid4().hex,
                "export_settings": settings.copy(),
                "overwrite_receipts": overwrite,
            })

    def _start_delivery(self, work):
        work.error = None
        work.request = None
        if work.final is None:
            work.future = self._delivery_worker.submit(delivery.publish, work.job, Path(work.job["master"]))
        else:
            work.future = self._delivery_worker.submit(
                delivery.request_import, self._root, work.job, work.final, token=self._token
            )

    def _retry_deliveries(self):
        for work in self._deliveries.values():
            if work.error and not work.finished:
                self._start_delivery(work)
        self._refresh_deliveries()

    def _advance_delivery(self, work):
        if not work.future.done():
            return False
        future, work.future = work.future, None
        try:
            result = future.result()
        except delivery.PublicationUncertain as exc:
            work.error = f"Save needs recovery · {exc}"
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            if work.final is None:
                work.finished = True
                self.controller.submit({
                    **work.job, "type": "save_failed", "attempt_id": work.attempt_id,
                    "error": str(exc) or type(exc).__name__,
                })
            else:
                work.error = f"Import failed · {exc}"
        else:
            if work.final is None:
                work.final = result
                self._start_delivery(work)
            else:
                work.request = result
                work.wait_until = monotonic() + 60
        return True

    def _check_import(self, work):
        try:
            receipt = delivery.read_receipt(self._root, work.request)
            if receipt is None:
                if work.error or monotonic() < work.wait_until:
                    return False
                work.error = "Waiting for Lightroom acknowledgment"
                return True
        except (OSError, ValueError) as exc:
            work.error = f"Import response could not be read · {exc}"
        else:
            if receipt["ok"]:
                work.finished = True
                self.controller.submit({
                    "type": "receipt", "receipt": {**receipt, "attempt_id": work.attempt_id},
                })
            else:
                work.error = f"Lightroom import failed · {receipt['error']}"
        work.request = None
        return True

    def _poll_delivery(self):
        changed = False
        for work in self._deliveries.values():
            if work.future is not None:
                changed |= self._advance_delivery(work)
            elif work.request is not None:
                changed |= self._check_import(work)
        if changed:
            self._refresh_deliveries()

    def _refresh_deliveries(self):
        for key in self._deliveries:
            photo_id = key[1]
            self._refresh_card(photo_id, self.state["photos"][photo_id])
        self._refresh_detail()
        self._apply_filter()

    def _has_submitted_edits(self):
        return bool(self._submitted_strokes or self._revision_requests or any(
            row["job"]["revision"] > 1 and row["status"] == "Pending" and not row["error"]
            for row in self.state.get("photos", {}).values()
        ))

    def _close_drafts(self):
        drafts = []
        for photo_id, row in self.state.get("photos", {}).items():
            job = row["job"]
            photo = (job["session_id"], photo_id)
            tools = [TOOL_NAMES[tool] for mode, brushes in BRUSHES.items() for tool in brushes
                     if self.pending_strokes.get(DraftKey(photo, job["revision"], mode, tool))]
            if photo_id == self.active_id and self.canvas.selection_active:
                tools.append(TOOL_NAMES[self.retouch.tool])
            if tools:
                drafts.append(f"{self._name(row)} ({', '.join(tools)})")
        return drafts

    def _unsaved_photo_count(self):
        if "photos" not in self.state:
            return self._initial_unsaved_count
        return sum(
            (job["session_id"], job["photo_id"], job["revision"]) not in self.state["receipts"]
            for job in (row["job"] for row in self.state["photos"].values())
        )

    def _sync_close_dialog(self):
        drafts = self._close_drafts()
        submitted = self._has_submitted_edits()
        self._close_keep_button.setEnabled(not (drafts or submitted))
        count = self._unsaved_photo_count()
        if count is None:
            summary = "The number of photos still to save to Lightroom is unavailable."
        elif count == 1:
            summary = "1 photo still to save to Lightroom."
        else:
            summary = f"{count} photos still to save to Lightroom."
        if self._catalog_name:
            summary = f"Lightroom catalog “{self._catalog_name}”\n{summary}"
        self._close_dialog.setText(summary)
        details = ["To reopen this session, open the original catalog in Lightroom and choose "
                   "Recover Light Work Session. Finished files and pending imports are kept either way."]
        if drafts:
            names = " · ".join(drafts[:3])
            if len(drafts) > 3:
                names += f" and {len(drafts) - 3} more"
            details.append(f"Unapplied edits on {names}. Choose Cancel, then return to the listed "
                           "photos and tools in Retouch to apply or cancel their edits.")
        if submitted:
            details.append("Keep for Later becomes available when submitted edits finish processing.")
        self._close_dialog.setInformativeText("\n\n".join(details))

    def closeEvent(self, event):
        if self._managed and not (self._discard_confirmed or self._keep_for_later):
            if self._unsaved_photo_count() != 0 or self._close_drafts() or self._has_submitted_edits():
                event.ignore()
                if self._close_dialog is None:
                    self._finish_eraser()
                    dialog = QMessageBox(self)
                    dialog.setWindowTitle("Close Light Work?")
                    dialog.setTextFormat(Qt.TextFormat.PlainText)
                    dialog.setStandardButtons(
                        QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel
                    )
                    dialog.button(QMessageBox.StandardButton.Discard).setText("Discard Unsaved Work")
                    self._close_keep_button = keep = dialog.addButton(
                        "Keep for Later", QMessageBox.ButtonRole.AcceptRole,
                    )
                    dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
                    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
                    self._close_dialog = dialog
                    self._sync_close_dialog()
                    dialog.finished.connect(lambda result: self._resolve_close(result, dialog.clickedButton() is keep))
                    dialog.open()
                return
        self.updates.close()
        self._update_notice_timer.stop()
        QApplication.instance().removeEventFilter(self)
        self._save_preferences()
        self._refine_worker.shutdown(wait=True, cancel_futures=True)
        self.smooth_preview.close()
        for _, directory in self._refine_futures.values():
            shutil.rmtree(directory, ignore_errors=True)
        self._refine_futures.clear()
        self._delivery_timer.stop()
        self._delivery_worker.shutdown(wait=self._managed, cancel_futures=True)
        self.controller.close()
        self.cache.close()
        self.canvas.shutdown()
        if self._managed and not self._keep_for_later:
            try:
                recovery.discard_unsaved(self._root)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Light Work", f"Temporary cleanup failed. {exc}")
        super().closeEvent(event)

    def _resolve_close(self, result, keep):
        self._close_dialog = None
        self._discard_confirmed = result == QMessageBox.StandardButton.Discard
        self._keep_for_later = keep and not (self._close_drafts() or self._has_submitted_edits())
        if self._discard_confirmed or self._keep_for_later:
            self.close()


def open_session(root: Path, *, recovered=None, token=None) -> QMainWindow:
    return ReviewWindow(root, recovered=recovered, token=token)
