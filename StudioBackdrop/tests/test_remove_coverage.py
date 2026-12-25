import numpy as np
import pytest

from StudioBackdrop.app.masks import closes_remove_loop, remove_coverage
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke


def _circle(x, y, *, gap=0, radius=10, start=0):
    angles = np.linspace(start, start + 2 * np.pi - np.deg2rad(gap), 65)
    return np.column_stack((x + radius * np.cos(angles), y + radius * np.sin(angles)))


@pytest.mark.parametrize("gap", [0, 12])
def test_a_thin_remove_loop_fills_the_entire_interior(gap):
    stroke = {"points": _circle(23.25, 21.25, gap=gap), "radius": .5}
    coverage = remove_coverage((42, 46), [stroke])
    assert coverage.dtype == np.float32
    assert np.all(coverage[16:27, 18:29] == 1)
    assert coverage[21, 35] == 0
    assert not remove_coverage((42, 46), [stroke], fill_last=False)[21, 23]


def test_thin_fit_scale_loop_closes_across_a_small_source_gap():
    loop = {"points": _circle(278, 299, gap=3, radius=250), "radius": 1.5}
    coverage = remove_coverage((600, 600), [loop])
    assert coverage[299, 278] == 1
    assert coverage[299, 530] == 0


def test_open_strokes_do_not_fill_but_each_enclosed_region_does():
    first = _circle(17, 21)
    second = _circle(37, 21, start=np.pi)
    figure_eight = {"points": np.concatenate((first, second)), "radius": .5}
    open_circle = {"points": _circle(69, 21, gap=65), "radius": .5}
    coverage = remove_coverage((44, 84), [figure_eight, open_circle])
    assert coverage[21, 17] == coverage[21, 37] == 1
    assert coverage[21, 69] == 0
    assert coverage[21, 59] > 0
    assert coverage[21, 52] == 0


def test_remove_fill_is_independent_of_crop_and_has_ordered_erasers():
    strokes = [
        {"points": _circle(18, 17), "radius": .5},
        {"points": [(18, 17)], "radius": 2, "erase": True},
        {"points": [(18, 17)], "radius": .5},
        {"points": [(62, 12)], "radius": 2},
    ]
    coverage = remove_coverage((45, 80), strokes)
    assert coverage[17, 18] == 1
    assert coverage[17, 19] == 0
    assert coverage[17, 22] == 1
    assert coverage[12, 62] == 1
    assert coverage[12, 54] == 0
    cropped = [{**stroke, "points": np.asarray(stroke["points"]) - (15, 16)} for stroke in strokes]
    assert np.allclose(remove_coverage((9, 9), cropped), coverage[16:25, 15:24])


def test_one_pixel_remove_dab_keeps_subpixel_coverage():
    centered = remove_coverage((8, 8), [{"points": [(4, 4)], "radius": .5}])
    assert centered[4, 4] == 1
    fractional = remove_coverage((8, 8), [{"points": [(4.5, 4.5)], "radius": .5}])
    assert fractional[5, 5] == 1
    assert np.count_nonzero((fractional > 0) & (fractional < 1)) == 3


def test_pending_remove_accepts_eraser_in_filled_region():
    pending = PendingStrokes()
    key = DraftKey(("session", "photo"), 1, "clean", "remove")
    outline = Stroke(tuple(map(tuple, _circle(22, 24))), .5, 100, 50, 0)
    eraser = Stroke(((22, 24),), .5, 100, 50, 0, erase=True)
    assert pending.add(key, outline)
    assert pending.add(key, eraser)
    edit = pending.take(key)
    assert edit["smart_remove"] is True
    assert remove_coverage((45, 50), edit["strokes"])[24, 22] == 0


def test_explicit_simple_loop_is_filled_and_a_miss_stays_open():
    points = _circle(24, 24, radius=16)
    assert closes_remove_loop(points, radius=3, scale=1)
    assert not closes_remove_loop(points[:-8], radius=8, scale=1)
    stroke = {"points": points, "radius": 3}
    assert remove_coverage((50, 50), [dict(stroke, closed_loop=True)])[24, 24] == 1
    assert remove_coverage((50, 50), [stroke], explicit_closure=True)[24, 24] == 0
    assert remove_coverage((50, 50), [dict(stroke, closed_loop=False)])[24, 24] == 0


def _slow_remove_loop():
    corners = [(10, 10), (36, 10), (36, 36), (10, 36), (10, 10)]
    points = np.concatenate([np.linspace(start, end, 200, endpoint=False)
                             for start, end in zip(corners, corners[1:])])
    # Pause mid-edge, then backtrack by one screen pixel.
    points = np.insert(points, 103, [points[102], points[102] - (1, 0)], axis=0)
    # Jitter across both edges at the seam before releasing on the start.
    return np.vstack((points, (10, 9.65), (10.32, 10.28), (10, 10), (10, 10)))


@pytest.mark.parametrize("scale", [.2, 1, 4])
def test_slow_remove_loop_fills_even_with_tiny_retraces_and_release_jitter(scale):
    screen_points = _slow_remove_loop()
    assert closes_remove_loop(screen_points / scale, radius=2 / scale, scale=scale)
    assert not closes_remove_loop(screen_points[:-100] / scale, radius=8 / scale, scale=scale)
    stroke = {"points": screen_points, "radius": 2, "closed_loop": True}
    assert remove_coverage((46, 46), [stroke])[23, 23] == 1


@pytest.mark.parametrize("scale", [.2, 1, 4])
@pytest.mark.parametrize(("gap", "closed"), [(10.8, True), (11.2, False)])
def test_remove_release_requires_twenty_percent_brush_overlap(gap, closed, scale):
    # With an eight-pixel radius, these gaps give 21.12% and 18.81% overlap.
    points = np.array([(20, 20), (65, 20), (65, 65), (20, 65), (20, 20 + gap)])
    assert closes_remove_loop(points / scale, radius=8 / scale, scale=scale) == closed


@pytest.mark.parametrize("end", [(23, 16), (23, 20), (23, 22), (20, 20)])
def test_remove_loop_accepts_a_short_overshoot_at_the_seam(end):
    points = [(20, 20), (65, 20), (65, 65), (20, 65), (15, 25), end]
    assert closes_remove_loop(points, radius=8, scale=1)
    stroke = {"points": points, "radius": 8, "closed_loop": True}
    coverage = remove_coverage((86, 86), [stroke])
    assert coverage[42, 42] == 1
    assert coverage[42, 8] == 0


def test_23_pixel_remove_brush_can_overshoot_in_fit_view():
    scale = .2
    points = np.array([(0, 0), (40, 0), (40, 35), (0, 35), (-2, 3), (2, -1.4)])
    assert closes_remove_loop(points / scale, radius=11.5, scale=scale)


@pytest.mark.parametrize(("tail", "closed"), [
    ([(0, 1), (2, -9)], True),
    ([(8, 1), (2, -9)], False),
    ([(0, 1), (2, -11)], False),
])
def test_low_overlap_only_closes_after_a_short_direct_overshoot(tail, closed):
    points = [(0, 0), (50, 0), (50, 40), (0, 40), *tail]
    assert closes_remove_loop(points, radius=5, scale=1) == closed


@pytest.mark.parametrize(("gap", "closed"), [(5.39, True), (5.6, False)])
def test_narrow_remove_brush_has_a_small_release_target_on_a_large_outline(gap, closed):
    points = [(0, 0), (50, 0), (50, 40), (0, 40), (0, gap)]
    assert closes_remove_loop(points, radius=2.3, scale=1) == closed


def test_virtual_edge_fills_the_polygon_without_painting_outside_it():
    points = [(10, 10), (45, 10), (45, 45), (10, 45), (10, 15)]
    assert closes_remove_loop(points, radius=1, scale=1)
    stroke = {"points": points, "radius": 1, "closed_loop": True}
    coverage = remove_coverage((55, 55), [stroke])
    assert coverage[12, 11] == 1
    assert coverage[12, 9] == 0


@pytest.mark.parametrize("points", [
    [(5, 5), (30, 30), (5, 30), (30, 5), (5, 5)],
    [(5, 5), (30, 5), (30, 30), (5, 30), (5, 5), (13, 20)],
    [(5, 5), (30, 5), (19, 5), (19, 30), (5, 5)],
    [(5, 5), (30, 5), (5, 30), (30, 30), (8, 3), (6, 5)],
])
def test_incidental_enclosures_are_unfilled(points):
    assert not closes_remove_loop(points, radius=2, scale=1)
    coverage = remove_coverage((36, 36), [{"points": points, "radius": 2, "closed_loop": False}])
    assert coverage[15, 27] == 0


def test_figure_eight_ending_at_its_start_has_two_empty_lobes():
    points = np.concatenate((_circle(17, 21), _circle(37, 21, start=np.pi)[1:]))
    assert not closes_remove_loop(points, radius=2, scale=1)
    coverage = remove_coverage((44, 62), [{"points": points, "radius": 2, "closed_loop": False}])
    assert coverage[21, 17] == coverage[21, 37] == 0


@pytest.mark.parametrize("scale", [.2, 1., 3.])
@pytest.mark.parametrize("gap, closed", [(3, True), (11, False)])
def test_canvas_closes_near_same_source_point_at_any_zoom(scale, gap, closed):
    from types import SimpleNamespace

    from PySide6.QtGui import QTransform

    from StudioBackdrop.app.views import RetouchCanvas

    points = [(20, 20), (80, 20), (80, 72), (20, 72), (20, 20 + gap)]
    canvas = SimpleNamespace(
        _brush_tool="remove", _stroke=points,
        _stroke_options=dict(size=4, erase=False, connected=False),
        source_transform=QTransform.fromScale(scale, scale),
    )
    assert not RetouchCanvas._active_stroke(canvas).closed_loop
    recorded = RetouchCanvas._active_stroke(canvas, release=True)
    assert recorded.closed_loop is closed
