"""Display coverage for a large feathered brush at inspection zoom."""

import numpy as np
import pytest
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QTransform

from StudioBackdrop.app.brush_preview import radial_preview
from StudioBackdrop.app.strokes import Stroke
from StudioBackdrop.app.views import RetouchCanvas


def _alpha(image):
    return np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.width(), 4)[:, :, 3]


@pytest.mark.parametrize("tool,dpr", [("smooth", 1), ("smooth", 2), ("smooth_mask", 2)])
def test_large_draft_uses_continuous_falloff(qtbot, tool, dpr):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = tool
    canvas.paint_opacity = .5
    brush = Stroke(((150, 150),), 273 / 2, 65, 100, 0)
    bounds = QRectF(0, 0, 960 / dpr, 960 / dpr)
    transform = QTransform.fromScale(3.09 / dpr, 3.09 / dpr)
    origin, image = canvas._render_brush_layer((brush,), transform, bounds, bounds, dpr, live=True)
    center = transform.map(QPointF(*brush.points[0]))
    x, y = (center - QPointF(origin)).toTuple()
    row = _alpha(image)[int(y * dpr)]
    left = row[:int(x * dpr)]
    assert len(np.unique(left)) > 105
    # Compare the individual readable 8-bit samples with the continuous
    # profile, permitting less than two alpha levels for interpolation and dither.
    distance = (x * dpr - np.arange(len(left)) - .5) / (brush.radius * 3.09)
    t = np.clip(1 - distance, 0, 1)
    expected = 255 * canvas.paint_opacity * t * t * (3 - 2 * t)
    np.testing.assert_allclose(left, expected, rtol=0, atol=1.5)

    preview_origin, preview = radial_preview(
        bounds, center, brush.radius * transform.m11(), 0,
        canvas.paint_color, canvas.paint_opacity, dpr,
    )
    # The smaller resize overlay uses tighter bounds than the pending stroke.
    dx = (preview_origin.x() - origin.x()) * dpr
    dy = (preview_origin.y() - origin.y()) * dpr
    np.testing.assert_array_equal(_alpha(preview), _alpha(image)[
        dy:dy + preview.height(), dx:dx + preview.width(),
    ])


def test_straight_path_keeps_continuous_coverage_without_seams(qtbot):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = "smooth"
    radius, opacity = 65, canvas.paint_opacity
    path = ((75, 100), (120, 126 + 2 / 3), (165, 153 + 1 / 3), (210, 180))
    brush = Stroke(path, radius, 65, 100, 0)
    bounds = QRectF(0, 0, 300, 315)
    origin, image = canvas._render_brush_layer((brush,), QTransform(), bounds, bounds, 1.)
    alpha = _alpha(image)
    y, x = np.ogrid[origin.y():origin.y()+image.height(), origin.x():origin.x()+image.width()]
    distances = []
    for (x0, y0), (x1, y1) in zip(path, path[1:]):
        dx, dy = x1 - x0, y1 - y0
        ox, oy = x + .5 - x0, y + .5 - y0
        t = np.clip((ox * dx + oy * dy) / (dx**2 + dy**2), 0, 1)
        distances.append(np.hypot(ox - dx*t, oy - dy*t))
    weight = np.clip(1 - np.minimum.reduce(distances) / radius, 0, 1)
    expected = 255 * opacity * weight**2 * (3 - 2 * weight)
    np.testing.assert_allclose(alpha, expected, rtol=0, atol=1.5)


@pytest.mark.parametrize("tool,dpr", [("smooth", 1), ("smooth", 1.5), ("smooth_mask", 2)])
def test_option_stroke_matches_hardness_and_strength_without_erasing_later_paint(qtbot, tool, dpr):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = tool
    canvas.paint_opacity = .4
    viewport = QRectF(0, 0, 500, 320)
    center = QPointF(250.5, 160.5)
    points = (center.toTuple(),)
    paint = Stroke(points, 120, 65, 100, 0)
    erase = Stroke(points, 120, 50, 100, 0, erase=True)
    shoulder = center + QPointF(60, 0)

    def samples(*strokes, live=False):
        origin, image = canvas._render_brush_layer(
            strokes, QTransform(), viewport, viewport, dpr, live=live
        )
        alpha = _alpha(image)
        return tuple(float(alpha[int((p.y()-origin.y())*dpr), int((p.x()-origin.x())*dpr)])
                     for p in (center, shoulder))

    uncut = samples(paint)
    assert uncut == pytest.approx((102, 51), abs=1)
    assert samples(paint, erase, live=True) == pytest.approx((51, 38.25), abs=1.5)
    assert samples(paint, erase, erase) == pytest.approx((25.5, 28.7), abs=1.5)
    assert samples(paint, erase, paint) == pytest.approx((102, 70.125), abs=1.5)

    crisp = Stroke(points, 120, 50, 0, 0, erase=True)
    assert samples(paint, crisp) == pytest.approx((51, 25.5), abs=1.5)
    feathered_full = Stroke(points, 120, 100, 100, 0, erase=True)
    assert samples(paint, feathered_full) == pytest.approx((0, 25.5), abs=1.5)
    crisp_full = Stroke(points, 120, 100, 0, 0, erase=True)
    _, cleared = canvas._render_brush_layer(
        (paint, crisp_full), QTransform(), viewport, viewport, dpr
    )
    assert cleared.isNull()


def test_one_option_drag_caps_subtraction_at_strength_even_when_retraced(qtbot):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = "smooth"
    canvas.paint_opacity = .5
    bounds = QRectF(0, 0, 400, 300)
    start, end = (100, 150), (300, 150)
    paint = Stroke((start, end), 100, 80, 0, 0)

    def alpha(points):
        erase = Stroke(points, 80, 60, 80, 0, erase=True)
        _, image = canvas._render_brush_layer((paint, erase), QTransform(), bounds, bounds, 1)
        return _alpha(image).copy()

    np.testing.assert_allclose(alpha((start, end, start)), alpha((start, end)), rtol=0, atol=1)


@pytest.mark.parametrize("tool", ["smooth", "smooth_mask"])
def test_overlapping_dabs_compound_without_exceeding_overlay_opacity(qtbot, tool):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = tool
    canvas.paint_opacity = .4
    bounds = QRectF(0, 0, 550, 350)
    radius = 100
    first = Stroke(((225.5, 175.5),), radius, 65, 100, 0)
    second = Stroke(((325.5, 175.5),), radius, 65, 100, 0)

    origin, image = canvas._render_brush_layer((first, second), QTransform(), bounds, bounds, 2.)
    alpha = _alpha(image)
    midpoint = (QPointF(275.5, 175.5) - QPointF(origin)) * 2
    assert alpha.max() == 102
    assert float(alpha[int(midpoint.y()), int(midpoint.x())]) == pytest.approx(102 * .75, abs=1.5)


def test_inside_a_bend_builds_up_without_double_painting_its_rounded_cap(qtbot):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = "smooth"
    canvas.paint_opacity = .5
    bounds = QRectF(0, 0, 500, 420)
    radius = 120
    path = ((150.5, 250.5), (320.5, 250.5), (320.5, 80.5))
    stroke = Stroke(path, radius, 65, 100, 0)
    origin, image = canvas._render_brush_layer((stroke,), QTransform(), bounds, bounds, 1.)
    alpha = _alpha(image)

    def sample(x, y):
        return float(alpha[int(y - origin.y()), int(x - origin.x())])

    joint_distance = np.hypot(60, 60)
    t = 1 - joint_distance / radius
    cap = t**2 * (3 - 2 * t)
    # At the interior bisector both arms leave 50% coverage. Subtract the
    # exposure they share at the joint before applying the second arm.
    inside = .5 + .5 * (.5 - cap) / (1 - cap)
    assert sample(260.5, 190.5) == pytest.approx(127.5 * inside, abs=1.5)
    assert sample(380.5, 310.5) == pytest.approx(127.5 * cap, abs=1.5)


def test_returning_legs_compound_independent_of_collinear_input_samples(qtbot):
    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas._brush_tool = "smooth"
    canvas.paint_opacity = .5
    bounds = QRectF(0, 0, 550, 380)
    path = np.array(((135.5, 120.5), (400.5, 120.5), (400.5, 212.5), (135.5, 212.5)))
    dense = np.concatenate([np.linspace(start, end, 80) for start, end in zip(path, path[1:])])

    def render(points):
        stroke = Stroke(tuple(map(tuple, points)), 92, 65, 100, 0)
        origin, image = canvas._render_brush_layer((stroke,), QTransform(), bounds, bounds, 1.)
        return origin, _alpha(image).copy()

    origin, alpha = render(path)
    dense_origin, dense_alpha = render(dense)
    assert origin == dense_origin
    np.testing.assert_allclose(alpha, dense_alpha, rtol=0, atol=1)
    assert float(alpha[166 - origin.y(), 210 - origin.x()]) == pytest.approx(127.5 * .75, abs=2)
