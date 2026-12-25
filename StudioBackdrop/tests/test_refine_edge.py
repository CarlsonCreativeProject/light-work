"""Regression tests for Refine Mask Brush on known native alpha."""

import numpy as np
import pytest

from StudioBackdrop.app.refine import refine_regions


def _stroke(**options):
    return {"radius": 24, "points": [[110, 60], [110, 120]], "strength": 75, "softness": 50, **options}


def _u16(a):
    return np.rint(a * 65535).astype(np.uint16)


def test_no_rgb_boundary_preserves_matte():
    y, x = np.indices((180, 220))
    matte = _u16(np.clip(.5 + (110 - x + 4 * np.sin(y / 14)) / 4, 0, 1))
    rgb = np.full((*matte.shape, 3), 34247, np.uint16)
    result = refine_regions(matte, rgb, {"kind": "refine_mask", "strokes": [_stroke()]})
    np.testing.assert_array_equal(result, matte)


def test_disconnected_translucent_strands_retain_distinct_opacities():
    matte = np.zeros((180, 220), np.uint16)
    matte[:, :100] = 65535
    expected = matte.astype(np.float32) / 65535
    strands = [105, 111, 117]
    expected[:, strands] = [.38, .68, .50]
    rgb = _u16(.65 - .48 * expected[..., None]) * np.ones(3, np.uint16)
    result = refine_regions(matte, rgb, {"kind": "refine_mask", "strokes": [_stroke(strength=100)]})
    np.testing.assert_allclose(result[77:103, strands] / 65535, expected[77:103, strands], atol=.12)
    assert not np.any(result[77:103, [104, 106, 110, 112, 116, 118]])


@pytest.mark.parametrize("shift", [-2.5, 0, 2.5])
def test_snap_uses_native_colors_then_shifts_and_respects_erasure(shift):
    matte = np.zeros((180, 220), np.uint16)
    matte[:, :110] = 65535
    matte[60:121, 105:110] = 0
    rgb = np.full((*matte.shape, 3), 42000, np.uint16)
    rgb[:, :110] = [55200, 31300, 21100]
    edit = {"kind": "refine_mask", "strokes": [
        _stroke(shift_edge=shift, strength=100),
        _stroke(erase=True, points=[[110, 90]], radius=10),
    ]}
    result = refine_regions(matte, rgb, edit)
    for row in (70, 110):
        assert abs(np.flatnonzero(result[row] >= 32768)[-1] - (109 + shift)) <= .5
    np.testing.assert_array_equal(result[90, 101:120], matte[90, 101:120])
    np.testing.assert_array_equal(result[:, :86], matte[:, :86])
    np.testing.assert_array_equal(result[:, 135:], matte[:, 135:])
    np.testing.assert_array_equal(result[:36], matte[:36])
    np.testing.assert_array_equal(result[145:], matte[145:])


def test_correct_defocused_edge_is_not_forced_to_a_hard_cut():
    y, x = np.indices((180, 220))
    alpha = .5 - .5 * np.tanh((x - 110 + np.sin(y / 19)) / 2.6)
    rgb = _u16(.65 - .48 * alpha[..., None]) * np.ones(3, np.uint16)
    result = refine_regions(_u16(alpha), rgb, {"kind": "refine_mask", "strokes": [_stroke()]})
    error = np.abs(result.astype(np.float32) / 65535 - alpha)
    assert error[70:110, 102:118].mean() < .01
    assert error.max() < .05
