import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import general_remove, remove_spots
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage


def _edit(points, radius, engine=general_remove.SPOTS_CLASSIC, protect=False):
    return dict(kind="remove_background", smart_remove=True, protect_subject=protect,
                remove_engine=engine, strokes=[dict(points=points, radius=radius, strength=100,
                                                 softness=0, closed_loop=False)])


@pytest.mark.parametrize("scene", ["edge", "shadow", "deep_blue", "scratches"])
def test_remove_repairs_weak_marks_without_repainting_lighting(scene):
    y, x = np.indices((280, 356), dtype=np.float32)
    rng = np.random.default_rng(49)
    grain = rng.normal(0, 66, x.shape)
    floors = np.where(y > 145, 65535, 0).astype(np.uint16)
    shadow = np.zeros(x.shape, np.uint16)
    offset = np.array([0., 650., 980.])
    if scene == "edge":
        tone = 12600 + 31 * x - 13 * y + .055 * (y - 125)**2
        offset = np.array([0., 2800., 7400.])
        mark = 1180 * np.exp(-.5 * (((x - 25) / 42)**2 + ((y - 143) / 7)**2))
        edit = _edit([[0, 143], [106, 143]], 24)
    elif scene == "shadow":
        slope = y - .29 * x - 106
        tone = 19000 + 4 * x + 4900 / (1 + np.exp(-slope / 13))
        mark = 1060 * np.exp(-.5 * (((x - 177) / 23)**2 + ((y - 136) / 14)**2))
        shadow[slope < 0] = 65535
        edit = _edit([[154, 136], [205, 136]], 37)
    elif scene == "deep_blue":
        tone = 4650 + 24 * x + .075 * (130 - y)**2
        offset = np.array([0., 1300., 9500.])
        mark = 920 * np.exp(-.5 * (((x - 179) / 27)**2 + ((y - 135) / 23)**2))
        edit = _edit([[161, 134], [196, 136]], 56)
    else:
        slope = y - .36 * x - 92
        tone = 22500 + 3 * x + 2700 / (1 + np.exp(-slope / 10))
        mark = -930 * np.exp(-.5 * (((x - 177) / 8)**2 + ((y - 154) / 1.2)**2))
        mark += 710 * np.exp(-.5 * (((x - 192) / 2)**2 + ((y - 160) / 2)**2))
        shadow[slope < 0] = 65535
        edit = _edit([[162, 155], [199, 156]], 11)
    clean = np.rint((tone + grain)[..., None] + offset).astype(np.uint16)
    damaged = np.rint(clean.astype(float) + mark[..., None]).astype(np.uint16)
    matte = np.zeros(x.shape, np.uint16)
    surfaces = dict(floor=floors, shadow=shadow, generated=x < 16)
    repaired = clean_regions(damaged, matte, surfaces, edit)
    paint = remove_coverage(x.shape, edit["strokes"], explicit_closure=True) > 0
    np.testing.assert_array_equal(repaired[~paint], damaged[~paint])
    core = paint & (abs(mark) > abs(mark).max() * .5)
    error = abs(repaired.astype(float) - clean)
    assert np.mean(error[core]) < np.mean(abs(mark[core])) * .23
    assert np.quantile(error[paint & (abs(mark) < 30)], .98) < 95


def test_spot_candidate_refuses_structure_that_continues_outside_the_dab():
    y, x = np.indices((170, 190))
    tone = np.where(y > x - 8, 14000, 23000) + 12 * x
    rgb = np.repeat(tone[..., None], 3, axis=2).astype(np.uint16)
    paint = (x - 95)**2 + (y - 90)**2 < 44**2
    distance = cv.distanceTransform((~paint).astype(np.uint8), cv.DIST_L2, 5)
    assert remove_spots.repair(rgb, paint, ~paint, np.ones_like(paint), distance) is None


def test_spot_candidate_leaves_clean_bent_shadow_untouched():
    y, x = np.indices((380, 480), dtype=np.float32)
    contour = y - 175 - .0015 * (x - 270)**2
    tone = 29000 + 5 * x - 6900 * np.exp(-.5 * (contour / 13)**2)
    grain = np.random.default_rng(51).normal(0, 250, x.shape)
    rgb = np.repeat(np.rint(tone + grain)[..., None], 3, axis=2).astype(np.uint16)
    paint = (x - 240)**2 + (y - 178)**2 < 100**2
    distance = cv.distanceTransform((~paint).astype(np.uint8), cv.DIST_L2, 5)
    assert remove_spots.repair(rgb, paint, ~paint, np.ones_like(paint), distance) is None
