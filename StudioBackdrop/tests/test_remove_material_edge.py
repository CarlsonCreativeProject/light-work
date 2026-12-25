"""Native saved-stroke replays for repairs beside an internal material edge."""

import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import general_remove
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage


@pytest.fixture(params=[general_remove.MATERIAL_EDGE_CLASSIC, general_remove.MATERIAL_EDGE,
                        general_remove.SUBJECT_FIRST_CLASSIC, general_remove.SUBJECT_FIRST])
def engine(request):
    if (request.param in (general_remove.MATERIAL_EDGE, general_remove.SUBJECT_FIRST)
            and not general_remove._model_available()):
        pytest.skip("Verified local model is unavailable")
    return request.param


def _materials():
    row, col = np.indices((310, 420), dtype=np.float32)
    edge = 104 + .15 * (col - 205) + .0016 * (col - 205)**2
    across = row - edge
    weave = 420 * np.sin(1.22 * col + .92 * row) + 220 * np.cos(1.7 * row - .32 * col)
    warm = (11500 + 79 * col + 950 * np.tanh(across / 16) + weave)[..., None] + [7600, 0, -4600]
    navy = (3700 + 8 * col + 20 * (row - 100) + weave * .65)[..., None] + [-1200, 0, 2100]
    blend = np.clip((across + 1.2) / 2.4, 0, 1)[..., None]
    clean = np.rint(navy * (1 - blend) + warm * blend).clip(0, 65535).astype(np.uint16)
    return row, col, across, clean


@pytest.mark.parametrize("crosses_edge", [False, True])
def test_remove_rebuilds_material_without_importing_or_blurring_its_edge(crosses_edge, engine):
    row, col, across, clean = _materials()
    if crosses_edge:
        points = [[166, 103], [205, 108], [239, 115]]
        radius = 22
        defect = (np.abs(across - 5) < 4) & (col > 172) & (col < 228)
    else:
        points = [[166, 125], [193, 126], [216, 132]]
        radius = 19
        defect = (abs(row - (126 + .14 * (col - 193))) < 4) & (col > 170) & (col < 209)
    damaged = clean.copy()
    damaged[defect] = [44000, 33500, 27000]
    strokes = [dict(points=points, radius=radius, strength=100, closed_loop=False)]
    operation = dict(kind="remove_background", smart_remove=True, protect_subject=False,
                     remove_engine=engine, strokes=strokes)
    matte = np.full(row.shape, 65535, np.uint16)
    paint = remove_coverage(row.shape, strokes, explicit_closure=True)
    repaired = clean_regions(damaged, matte, {}, operation)
    np.testing.assert_array_equal(repaired[paint == 0], damaged[paint == 0])
    error = abs(repaired.astype(np.int32) - clean)
    assert error[defect].mean() < 1200
    assert np.quantile(error[(paint == 1) & (abs(across) > 4)], .95) < 1900
    if crosses_edge:
        seam = (paint == 1) & (abs(across) < 4)
        assert np.mean(error[seam]) < 2200
    band = (paint == 1) & (across > 10) & (col > 175) & (col < 208)
    channel = repaired[..., 1].astype(np.float32)
    reference = clean[..., 1].astype(np.float32)
    high = channel - cv.GaussianBlur(channel, (0, 0), 1.2)
    reference -= cv.GaussianBlur(reference, (0, 0), 1.2)
    assert .70 < high[band].std() / reference[band].std() < 1.45


def test_long_remove_inside_subject_cannot_use_backdrop_as_a_smooth_surface(engine):
    row, col = np.indices((370, 540), dtype=np.float32)
    subject = (row > 135) & (row < 256) & (col > 55) & (col < 500)
    warp = 135 * np.sin(col * 1.2 + row * .92) + 80 * np.cos(row * 1.7)
    warm = (17700 + 26 * col - 34 * row + 3900 * np.tanh((row-174)/23)
            + warp)[..., None] + [8800, 2600, 0]
    pale = (46000 + 8 * row + 12 * col)[..., None] + [0, 170, 225]
    clean = np.where(subject[..., None], warm, pale).astype(np.uint16)
    defect = (abs(row-198) < 5) & (col > 196) & (col < 321)
    damaged = clean.copy()
    damaged[defect] += 7500
    strokes = [dict(points=[[188, 198], [251, 201], [333, 198]], radius=24,
                    strength=100, closed_loop=False)]
    paint = remove_coverage(row.shape, strokes, explicit_closure=True)
    assert subject[paint > 0].all()
    operation = dict(kind="remove_background", smart_remove=True, protect_subject=False,
                     remove_engine=general_remove.SCALED_SURFACE_CLASSIC, strokes=strokes)
    matte = subject.astype(np.uint16) * 65535
    previous = clean_regions(damaged, matte, {}, operation)
    assert np.mean(previous[defect, 1]) > 42000
    operation["remove_engine"] = engine
    repaired = clean_regions(damaged, matte, {}, operation)
    np.testing.assert_array_equal(repaired[paint == 0], damaged[paint == 0])
    assert np.mean(abs(repaired[defect].astype(np.int32) - clean[defect])) < 1400
