import cv2 as cv
import numpy as np

from StudioBackdrop.app import remove_structure


def _distance(paint):
    return cv.distanceTransform((~paint).view(np.uint8), cv.DIST_L2, 5)


def test_translucent_color_cast_preserves_a_silhouette_without_a_matte():
    y, x = np.indices((280, 340))
    edge = (x > 178) & (y > 150)
    light = np.where(edge, 21000, 45100) + 3*x + 5*y
    grain = np.random.default_rng(2).integers(-180, 181, edge.shape)
    original = ((light + grain)[..., None] + [1000, 0, -1700]).astype(np.uint16)
    opacity = np.maximum(0, 1 - ((x-164)/53)**2 - ((y-138)/48)**2)**1.8
    damaged = np.rint(original * (1-opacity[..., None] * [.25, .39, .17])).astype(np.uint16)
    paint = (x-164)**2 + (y-138)**2 <= 74**2
    restored = remove_structure.restore(damaged, paint, ~paint, _distance(paint))
    assert restored is not None
    marked = opacity[paint] > .08
    expected = original[paint].astype(np.float32)
    prior_error = abs(damaged[paint][marked] - expected[marked]).mean()
    assert abs(restored[marked] - expected[marked]).mean() < .14 * prior_error
    outside_cast = opacity[paint] == 0
    assert np.count_nonzero(np.any(restored[outside_cast] != expected[outside_cast], axis=1)) > 900
    assert abs(restored[outside_cast] - expected[outside_cast]).mean() < 400
    assert remove_structure.restore(original, paint, ~paint, _distance(paint)) is None


def test_colored_flare_over_a_floor_edge_and_cast_shadow():
    y, x = np.indices((470, 680))
    floor = y > 220 + .13*x
    dip = y - (252 + .15*x + .00033*(x-329)**2)
    shadow = abs(dip) < 17
    grain = np.random.default_rng(28).normal(0, 310, floor.shape)
    baseline = 24500 + 17*x + 8*y + 6500*floor - 10500*np.exp(-(dip/16)**4) + grain
    clean = (baseline[..., None] + [0, 3400, 6000]).astype(np.uint16)
    opacity = np.maximum(0, 1-np.hypot((x-329)/57, (y-287)/41))**.8
    damaged = np.clip(clean + opacity[..., None]*[17000, 23000, 25400], 0, 65535).astype(np.uint16)
    paint = (x-329)**2 + (y-287)**2 <= 220**2
    restoration = remove_structure.restore(
        damaged, paint, ~paint, _distance(paint), floor=floor, shadow=shadow,
    )
    assert restoration is not None
    marked = opacity[paint] > .06
    expected = clean[paint].astype(np.float32)
    assert abs(restoration[marked] - expected[marked]).mean() < 900
    assert abs(restoration[~marked] - expected[~marked]).mean() < 600


def test_opaque_mark_crossing_a_dark_edge_reconstructs_the_brush_fringe():
    y, x = np.indices((260, 330))
    edge = x + .16*y > 186
    grain = np.random.default_rng(16).integers(-145, 146, edge.shape)
    tone = np.where(edge, 46000, 10500) + grain
    clean = np.repeat(tone[..., None], 3, axis=2).astype(np.uint16)
    damaged = clean.copy()
    occlusion = (abs(y-.31*x-65) < 5) & (x > 79) & (x < 242)
    damaged[occlusion] = [59000, 4000, 1000]
    paint = (abs(y-.31*x-65) < 17) & (x > 68) & (x < 257)
    result = remove_structure.restore(damaged, paint, ~paint, _distance(paint))
    assert result is not None
    marked = occlusion[paint]
    expected = clean[paint].astype(np.float32)
    assert abs(result[marked] - expected[marked]).mean() < 6500
    assert np.count_nonzero(np.any(result[~marked] != expected[~marked], axis=1)) > 1500
