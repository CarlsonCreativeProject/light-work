"""Exact coverage checks against the pre-banding Smooth sweep."""

import numpy as np
import pytest

from StudioBackdrop.app import adaptive_smooth


def _reference_sweep(amount, start, end, radius, feather, strength, *, continued, erase, bounds=None):
    margin = radius + 1
    left, top = np.maximum(0, np.floor(np.minimum(start, end) - margin).astype(int))
    right, bottom = np.minimum(amount.shape[::-1], np.ceil(np.maximum(start, end) + margin).astype(int))
    if right <= left or bottom <= top:
        return

    x = np.arange(left, right, dtype=np.float32) - np.float32(start[0])
    y = np.arange(top, bottom, dtype=np.float32)[:, None] - np.float32(start[1])
    dx, dy = np.asarray(end - start, np.float32)
    length_squared = dx * dx + dy * dy
    t = np.clip((x * dx + y * dy) / length_squared, 0, 1) if length_squared else 0
    initial_squared = x * x + y * y
    minimum_squared = (x - t * dx)**2 + (y - t * dy)**2 if length_squared else initial_squared
    target = amount[top:bottom, left:right]
    if erase:
        target[minimum_squared <= (radius + .5)**2] = 0
        return

    def profile(squared):
        edge = np.clip((radius + .5 - np.sqrt(squared)) / feather, 0, 1)
        return edge * edge * (3 - 2 * edge) * strength

    peak = profile(minimum_squared)
    if continued:
        initial = profile(initial_squared)
        peak = np.maximum(0., peak - initial) / np.maximum(1e-7, 1 - initial)
    target += peak * (1 - target)


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("softness", [0, 96])
def test_banded_sweep_matches_saved_coverage(monkeypatch, native, softness):
    edit = {"strokes": [
        {"points": [(75.25, 151.5), (581.5, 151.5), (580, 150.25), (193, 88.5),
                    (193, 500.5), (193, 630)], "radius": 390, "softness": softness,
         "strength": 100},
        {"points": [(684, 98), (325.5, 262.5)], "radius": 57, "erase": True},
        {"points": [(425.25, 334.5)], "radius": 93, "softness": softness, "strength": 65},
    ]}
    shape = (537, 874)
    result = adaptive_smooth.paint(shape, edit, native=native)
    if native:
        bounds = (106, 167, 833, 512)
        cropped = adaptive_smooth.paint(shape, edit, native=True, bounds=bounds)
        np.testing.assert_array_equal(cropped, result[167:512, 106:833])
    monkeypatch.setattr(adaptive_smooth, "_sweep", _reference_sweep)
    expected = adaptive_smooth.paint(shape, edit, native=native)
    np.testing.assert_array_equal(result, expected)


def test_native_smooth_hardness_keeps_broad_brush_edge_at_the_same_radius():
    shape = (1, 100)
    bounds = (0, 0, 100, 1)
    stroke = dict(points=[(1550, 0)], radius=1500, radial_falloff=True)
    hard, almost_hard, soft = [
        adaptive_smooth.paint(shape, {"strokes": [{**stroke, "softness": softness}]},
                              native=True, bounds=bounds)[0]
        for softness in (0, 1, 100)
    ]
    assert np.all(soft <= almost_hard) and np.all(almost_hard <= hard)
    assert np.all(hard[:50] == 0) and hard[50] == .5 and hard[51] == 1
    assert 0 < soft[50] < almost_hard[50] < hard[50]
    assert np.all(np.diff(soft[50:]) > 0)


def test_native_smooth_weighted_subtraction_caps_each_gesture_and_preserves_old_edits():
    shape = (160, 170)
    paint = dict(points=[(20, 78), (140, 78)], radius=26, strength=100, softness=0,
                 radial_falloff=True)
    subtract = dict(points=[(48, 78), (110, 78), (48, 78)], radius=20, strength=40, softness=100,
                    erase=True, radial_falloff=True)

    def coverage(*strokes, bounds=None):
        return adaptive_smooth.paint(shape, {"strokes": [paint, *strokes]}, native=True, bounds=bounds)

    weighted = {**subtract, "weighted_subtract": True}
    baseline, single, double = coverage(), coverage(weighted), coverage(weighted, weighted)
    assert single[78, 80] == pytest.approx(.6)
    assert double[78, 80] == pytest.approx(.36)
    assert single[78, 80] < single[89, 80] < single[98, 80] < baseline[98, 80]
    assert single[99, 80] == baseline[99, 80]
    assert coverage(subtract)[78, 80] == coverage(subtract)[98, 80] == 0
    assert coverage(weighted, {**weighted, "erase": False})[78, 80] > single[78, 80]
    np.testing.assert_array_equal(
        coverage(weighted, weighted, bounds=(52, 63, 97, 95)), double[63:95, 52:97])


def test_corner_feather_has_a_smooth_cross_section_and_keeps_the_single_pass():
    region = np.s_[0:210, 0:190]
    path = [(20, 60), (135, 60), (135, 180)]
    legacy = adaptive_smooth.radial_coverage(path, region, 64, 1)
    blended = adaptive_smooth.radial_coverage(path, region, 64, 1, blend_overlap=True)
    np.testing.assert_allclose(blended[:, :65], legacy[:, :65], atol=1e-6)
    assert blended[95, 100] > legacy[95, 100] + .15
    legacy_ridge = legacy[94, 99] + legacy[96, 101] - 2 * legacy[95, 100]
    blended_ridge = blended[94, 99] + blended[96, 101] - 2 * blended[95, 100]
    assert abs(blended_ridge) < .05 * abs(legacy_ridge)


def test_rounded_serpentine_blends_between_legs_regardless_of_input_density():
    shape = (252, 342)

    def sweep(points):
        stroke = dict(points=points, radius=51, strength=58, softness=100,
                      radial_falloff=True, blend_overlap=True)
        return adaptive_smooth.paint(shape, {"strokes": [stroke]}, native=True)

    arc = np.linspace(-np.pi / 2, np.pi / 2, 13)
    turn = np.column_stack((250 + 26 * np.cos(arc), 113 + 26 * np.sin(arc)))
    points = np.asarray([(42, 87), *turn, (42, 139)])
    subdivided = [point for start, end in zip(points, points[1:])
                  for point in (start, .75 * start + .25 * end, .25 * start + .75 * end)]
    sparse, dense = sweep(points), sweep([*subdivided, points[-1]])
    assert dense[113, 136] > .43
    assert abs(dense[112, 136] + dense[114, 136] - 2 * dense[113, 136]) < .002
    np.testing.assert_allclose(sparse, dense, rtol=0, atol=1e-6)


def test_overlap_turn_detection_ignores_large_straight_intervals():
    points = [(0, 0), (1e9, 0), (1e9, 40), (0, 40)]
    chunks = adaptive_smooth.overlap_segments(points, 64)
    assert len(chunks) == 2 and all(reset for _, reset in chunks)
    np.testing.assert_allclose(chunks[1][0][0], (1e9, 20))
