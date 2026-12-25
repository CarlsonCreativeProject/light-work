from types import SimpleNamespace

import cv2 as cv
import numpy as np

from studio_backdrop.cleanup_scene import render


def _render(source, alpha=None, shadow=None, support=None):
    shape = source.shape[:2]
    alpha = np.zeros(shape, 'f') if alpha is None else alpha
    shadow = np.zeros(shape, 'f') if shadow is None else shadow
    support = np.ones(shape, bool) if support is None else support
    floor = np.broadcast_to((np.arange(shape[0]) >= shape[0] * .8)[:, None], shape).astype('f')
    aux = {'paper': support, 'valid': support & (alpha == 0), 'shadow': shadow, 'floor': floor}
    metrics = {}
    baseline = np.full_like(source, .2)
    result = render(source, baseline, alpha, aux, SimpleNamespace(smooth_strength=.95), metrics)
    return result, metrics['cleanup_scene']


def _image(y):
    return np.repeat(y[..., None], 3, axis=2).astype('f')


def test_paper_corrects_local_scuff_and_preserves_subject_and_shadow():
    h, w = 200, 280
    rows, columns = np.indices((h, w), dtype='f')
    clean = .27 + rows * .0008 - columns * .0003
    photo = _image(clean - .066 * np.exp(-((rows - 72) / 5)**2 - ((columns - 110) / 11)**2))
    photo[38, 85] -= .12
    photo[90:140, 175:200] = .83
    photo[148:178, 162:223] *= .55
    subject = np.zeros((h, w), 'f')
    subject[90:140, 175:200] = 1
    shadow = np.zeros_like(subject)
    shadow[148:178, 162:223] = 1
    result, metrics = _render(photo, subject, shadow)
    assert metrics['material'] == 'paper'
    assert abs(result[72, 110, 0] - clean[72, 110]) < .029
    assert abs(result[38, 85, 0] - clean[38, 85]) < .012
    np.testing.assert_array_equal(result[subject > 0], photo[subject > 0])
    np.testing.assert_array_equal(result[shadow > 0], photo[shadow > 0])


def test_canvas_extension_reflects_mottle_and_preserves_floor_join():
    h, w = 220, 300
    rng = np.random.default_rng(17)
    texture = cv.GaussianBlur(rng.normal(0, 1, (h, w)).astype('f'), (0, 0), 3.2)
    texture /= texture.std()
    photo = _image(.14 + .019 * texture + .05 * (np.arange(h)[:, None] >= 176))
    photo[:, 266:] = .75
    result, metrics = _render(photo)
    assert metrics['material'] == 'canvas'
    assert .105 < metrics['extension_fraction'] < .15
    np.testing.assert_array_equal(result[:, :255], photo[:, :255])
    assert .008 < result[:160, 277:, 0].std() < .028
    assert result[185:205, 277:, 0].mean() - result[145:169, 277:, 0].mean() > .03
    assert result[:, 275:].max() < .30


def test_paper_extension_detects_equipment_without_legacy_support():
    h, w = 210, 280
    rows, columns = np.indices((h, w), dtype='f')
    clean = _image(.21 + .00065 * rows + .00025 * columns)
    photo = clean.copy()
    photo[:25] = (.05, .083, .12)
    photo[:, 255:] = (.68, .63, .58)
    result, metrics = _render(photo)
    assert metrics['material'] == 'paper'
    assert .17 < metrics['extension_fraction'] < .26
    assert np.max(abs(result[10, 80:220] - clean[10, 80:220])) < .023
    assert np.max(abs(result[50:170, 273] - clean[50:170, 273])) < .023


def test_insufficient_support_keeps_original():
    photo = _image(np.full((90, 100), .33))
    support = np.zeros(photo.shape[:2], bool)
    support[:5, :5] = True
    result, metrics = _render(photo, support=support)
    np.testing.assert_array_equal(result, photo)
    assert metrics['material'] == 'uncertain'


def test_paper_repairs_small_colored_marks_and_leaves_larger_objects():
    photo = _image(np.full((260, 300), .26, dtype='f'))
    photo[110:114, 113:120] = (.04, .09, .49)
    photo[169:211, 139:163] = (.04, .09, .49)
    result, metrics = _render(photo)
    assert metrics['material'] == 'paper'
    np.testing.assert_allclose(result[111:113, 114:119], .26, atol=.025)
    np.testing.assert_array_equal(result[173:206, 143:159], photo[173:206, 143:159])


def test_native_repair_at_tile_boundary():
    photo = _image(np.full((662, 668), .25, dtype='f'))
    photo[639, 639] = .37
    photo[641, 641] = .13
    result, _ = _render(photo)
    np.testing.assert_allclose(result[[639, 641], [639, 641], 0], .25, atol=.002)
