import cv2 as cv
import numpy as np

from StudioBackdrop.app.remove_strands import repair_backdrop_strands


def _photo():
    height, width = 160, 210
    y, x = np.indices((height, width))
    tone = 57_600 + 4*x - 3*y
    grain = np.random.default_rng(17).normal(0, 145, tone.shape)
    return np.stack([tone + grain + shift for shift in (0, 440, 860)], axis=-1).round().astype('H')


def _apply(rgb, painted):
    values = repair_backdrop_strands(rgb, painted, ~painted)
    assert values is not None
    result = rgb.copy()
    result[painted] = values.round().clip(0, 65535).astype('H')
    np.testing.assert_array_equal(result[~painted], rgb[~painted])
    return result


def test_faint_curved_strand_retains_grain_and_stops_at_paint():
    clean = _photo()
    y, x = np.indices(clean.shape[:2])
    line = 76 + .003 * (y - 75)**2
    defect = (abs(x - line) < 2) & (y >= 12) & (y < 153)
    damaged = clean.copy()
    damaged[defect] -= 790
    painted = (abs(x - line) < 12) & (y > 24) & (y < 138)

    output = _apply(damaged, painted)
    tested = defect & painted
    error = abs(output[tested].astype('i') - clean[tested])
    assert np.median(error) < 220
    assert np.std(output[tested, 0].astype('f') - (57_600 + 4*x[tested] - 3*y[tested])) > 80


def test_unprotected_overpaint_keeps_visible_subject_edge():
    clean = _photo()
    y, x = np.indices(clean.shape[:2])
    head = x >= 134 + .43 * (y - 75)
    clean[head] = (11_000, 6600, 5600)
    damaged = clean.copy()
    strand = (abs(x - 111 + .18*(y-75)) < 1.65) & (y > 23) & (y < 144)
    damaged[strand & ~head] -= 11_000
    painted = (abs(x - 111 + .18*(y-75)) < 14) & (y > 18) & (y < 149)

    assert (painted & head).any()
    output = _apply(damaged, painted)
    np.testing.assert_array_equal(output[head], damaged[head])
    away_from_head = cv.dilate(head.view(np.uint8), np.ones((7, 7), np.uint8)) == 0
    tested = strand & ~head & away_from_head
    assert np.median(abs(output[tested].astype('i') - clean[tested])) < 280


def test_wide_color_change_defers_to_general_reconstruction():
    rgb = _photo()
    painted = np.zeros(rgb.shape[:2], bool)
    painted[20:143, 81:112] = True
    rgb[20:143, 87:106] = (22000, 26000, 21000)
    assert repair_backdrop_strands(rgb, painted, ~painted) is None


def test_line_over_two_materials_defers_to_general_reconstruction():
    rgb = _photo()
    rgb[:, 105:] -= 32_000
    painted = np.zeros(rgb.shape[:2], bool)
    painted[63:85, 20:194] = True
    rgb[70:77, 22:192] -= 12_000
    assert repair_backdrop_strands(rgb, painted, ~painted) is None
