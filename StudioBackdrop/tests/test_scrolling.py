import pytest
from PySide6.QtCore import QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QScrollArea, QSpinBox, QVBoxLayout, QWidget

from StudioBackdrop.app import scrolling
from StudioBackdrop.app.dropdowns import AnchoredComboBox
from StudioBackdrop.app.views import PhotoGrid


@pytest.fixture(autouse=True)
def standard_wheel_settings(monkeypatch):
    monkeypatch.setattr(QApplication, "wheelScrollLines", lambda: 3)
    monkeypatch.setattr(scrolling, "reduce_motion_enabled", lambda: False)


def wheel(widget, *, angle=(0, -120), pixel=(0, 0), phase=Qt.ScrollPhase.NoScrollPhase,
          position=None, inverted=False):
    pos = widget.rect().center() if position is None else position
    QApplication.sendEvent(widget, QWheelEvent(
        QPointF(pos), QPointF(widget.mapToGlobal(pos)), QPoint(*pixel), QPoint(*angle),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier, phase, inverted,
    ))


def scroll_panel(qtbot, *, horizontal=False):
    view = QScrollArea()
    qtbot.addWidget(view)
    contents = QWidget()
    contents.resize(2100 if horizontal else 160, 160 if horizontal else 2100)
    view.setWidget(contents)
    view.resize(240, 220)
    if horizontal:
        view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scrolling.enable_wheel_scrolling(view, horizontal_wheel=horizontal)
    view.show()
    return view


def test_wheel_steps_ease_accelerate_and_reverse(qtbot):
    view = scroll_panel(qtbot)
    bar = view.verticalScrollBar()
    trace = []
    bar.valueChanged.connect(trace.append)
    wheel(view.viewport())
    assert 0 < bar.value() < 66
    qtbot.waitUntil(lambda: bar.value() == 66)
    assert sorted(trace) == trace and len(trace) > 3
    assert trace[-1] - trace[-2] < trace[1] - trace[0]

    for _ in range(4):
        wheel(view.viewport())
        qtbot.wait(23)
    qtbot.waitUntil(lambda: bar.value() > 66 * 5)
    qtbot.waitUntil(lambda: not QApplication.instance()._lightwork_wheel_scrolling._timer.isActive())
    assert bar.value() < 66 + 4 * 66 * 2.2

    wheel(view.viewport())
    current = bar.value()
    trace.clear()
    wheel(view.viewport(), angle=(0, 120))
    qtbot.waitUntil(lambda: bar.value() == current - 66)
    assert trace == sorted(trace, reverse=True)


@pytest.mark.parametrize("inverted", [True, False])
def test_trackpad_pixels_including_momentum_follow_os_deltas(qtbot, inverted):
    view = scroll_panel(qtbot)
    bar = view.verticalScrollBar()
    bar.setValue(100)
    wheel(view.viewport())
    start = bar.value()
    for delta, phase in [
        (-3, Qt.ScrollPhase.ScrollBegin), (-31, Qt.ScrollPhase.ScrollUpdate),
        (11, Qt.ScrollPhase.ScrollUpdate), (-7, Qt.ScrollPhase.ScrollMomentum),
        (0, Qt.ScrollPhase.ScrollEnd),
    ]:
        if not delta:
            wheel(view.viewport(), angle=(0, 0), phase=phase)
        else:
            wheel(view.viewport(), angle=(0, 120), pixel=(0, delta), phase=phase, inverted=inverted)
        start -= delta
        assert bar.value() == start
    qtbot.wait(250)
    assert bar.value() == start


@pytest.mark.parametrize("interrupt", ["key", "click", "resize", "relayout", "hide", "new_view"])
def test_stale_wheel_motion_stops_on_new_input(qtbot, interrupt):
    view = scroll_panel(qtbot)
    other = scroll_panel(qtbot)
    bar = view.verticalScrollBar()
    wheel(view.viewport())
    if interrupt == "key":
        qtbot.keyClick(view, Qt.Key.Key_PageDown)
    elif interrupt == "click":
        qtbot.mouseClick(view.widget(), Qt.MouseButton.LeftButton, pos=QPoint(12, 12))
    elif interrupt == "resize":
        view.resize(250, 240)
    elif interrupt == "relayout":
        scrolling.stop_wheel_scrolling(view)
    elif interrupt == "hide":
        view.hide()
    else:
        wheel(other.viewport(), angle=(0, 120))
    current = bar.value()
    assert not QApplication.instance()._lightwork_wheel_scrolling._timer.isActive()
    qtbot.wait(50)
    assert bar.value() == current


def test_reduce_motion_steps_immediately_without_acceleration(qtbot, monkeypatch):
    monkeypatch.setattr(scrolling, "reduce_motion_enabled", lambda: True)
    view = scroll_panel(qtbot)
    bar = view.verticalScrollBar()
    for i in range(1, 5):
        wheel(view.viewport())
        assert bar.value() == i * 66
    assert not QApplication.instance()._lightwork_wheel_scrolling._timer.isActive()
    wheel(view.viewport(), angle=(0, 0), pixel=(0, -17), phase=Qt.ScrollPhase.ScrollMomentum)
    assert bar.value() == 4 * 66 + 17


def test_nested_boundaries_and_value_controls(qtbot):
    view = scroll_panel(qtbot)
    controls = QVBoxLayout(view.widget())
    number = QSpinBox()
    number.setValue(10)
    controls.addWidget(number)
    inner = QScrollArea()
    inner.setFixedHeight(75)
    contents = QWidget()
    contents.resize(100, 500)
    inner.setWidget(contents)
    controls.addWidget(inner)
    controls.addStretch()
    scrolling.enable_wheel_scrolling(inner)
    inner.show()
    bar = inner.verticalScrollBar()
    outer_bar = view.verticalScrollBar()

    wheel(inner.viewport(), pixel=(0, -32))
    assert bar.value() == 32 and outer_bar.value() == 0
    bar.setValue(bar.maximum())
    wheel(inner.viewport(), pixel=(0, -38))
    assert bar.value() == bar.maximum() and outer_bar.value() == 38
    number.setFocus()
    wheel(number, angle=(0, 120))
    assert number.value() == 11 and outer_bar.value() == 38


def test_horizontal_toolbar_uses_horizontal_pixels_and_accepts_mouse_wheel(qtbot):
    view = scroll_panel(qtbot, horizontal=True)
    bar = view.horizontalScrollBar()
    target = view.widget()
    wheel(target, pixel=(-32, 0))
    assert bar.value() == 32
    wheel(target, pixel=(0, -18))
    assert bar.value() == 32
    wheel(target)
    qtbot.waitUntil(lambda: bar.value() == 98)


def test_grid_frame_inset_and_viewport_scroll_equally(qtbot):
    grid = PhotoGrid()
    qtbot.addWidget(grid)
    grid.setViewMode(PhotoGrid.ViewMode.IconMode)
    grid.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    grid.setStyleSheet("QListWidget { padding: 6px; }")
    grid.addItems([f"Photo {n}" for n in range(30)])
    grid.setGridSize(QSize(185, 260))
    grid.resize(610, 390)
    grid.show()
    grid.setCurrentRow(0)
    QApplication.processEvents()
    qtbot.waitUntil(lambda: grid.verticalScrollBar().maximum() > 66)
    assert grid.viewport().geometry().left() > 4
    bar = grid.verticalScrollBar()
    wheel(grid, pixel=(0, -14), position=QPoint(4, 90))
    assert bar.value() == 14
    wheel(grid.viewport(), pixel=(0, -14))
    assert bar.value() == 28
    wheel(grid, position=QPoint(4, 90))
    qtbot.waitUntil(lambda: bar.value() == 94)
    assert grid.currentRow() == 0


def test_dropdown_wheel_scroll_keeps_choice_and_keyboard_selection(qtbot):
    host = QWidget()
    qtbot.addWidget(host)
    layout = QVBoxLayout(host)
    combo = AnchoredComboBox(host)
    layout.addWidget(combo)
    combo.addItems([f"Option {index}" for index in range(80)])
    host.show()
    combo.showPopup()
    choices = combo._choices_popup.choices
    bar = choices.verticalScrollBar()
    QApplication.processEvents()
    qtbot.waitUntil(lambda: bar.maximum() > 66)
    wheel(choices.viewport())
    qtbot.waitUntil(lambda: bar.value() == 66)
    assert combo.currentIndex() == 0
    qtbot.keyClick(choices, Qt.Key.Key_Down)
    qtbot.keyClick(choices, Qt.Key.Key_Return)
    assert combo.currentIndex() == 1
