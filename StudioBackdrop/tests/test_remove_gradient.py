import numpy as np
import pytest

from StudioBackdrop.app import general_remove, remove_gradient
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke


def _scene(shape, center, width, strength):
    y, x = np.indices(shape, dtype=np.float32)
    u, v = x / shape[1] - .5, y / shape[0] - .5
    light = 36000 - 27000 * u*u - 21800 * v*v + 4700*u*v + 9000*u
    grain = np.random.default_rng(82).normal(0, 110, shape).astype(np.float32)
    light += grain
    reference = np.stack((light + 4000*v, light - 4300*u, light - 5400*v), axis=2).astype("H")
    cx, cy = center
    radial = (((x-cx) / (.43*width))**2 + ((y-cy) / (.36*width))**2)
    mark = np.maximum(0, 1 - radial)**2
    image = (reference + mark[..., None] * np.array([-.7, 1., .75], np.float32) * strength).astype("H")
    return reference, image, mark


def _edit(shape, center, width, engine, *, erased=False, protected=False):
    pending = PendingStrokes()
    key = DraftKey(("large-gradient", "remove"), 1, "clean", "remove")
    clip = (0, 0, shape[1], shape[0])
    pending.add(key, Stroke((center,), width / 2, 100, 0, 0), clip=clip)
    if erased:
        pending.add(key, Stroke(((center[0]+18, center[1]+11),), 12, 100, 0, 0, erase=True), clip=clip)
    return dict(pending.take(key, protect_subject=protected, clip=clip), remove_engine=engine)


@pytest.mark.parametrize("center", [(360, 260), (102, 245), (83, 105)])
def test_broad_tint_repairs_color_without_replacing_clean_gradient(center):
    shape = 520, 720
    width = 355
    clean, image, mark = _scene(shape, center, width, 3300)
    matte = np.zeros(shape, "H")
    edit = _edit(shape, center, width, general_remove.GRADIENT_CLASSIC)
    result = clean_regions(image, matte, {}, edit)
    target = mark > .1
    np.testing.assert_array_equal(result[mark == 0], image[mark == 0])
    residual = abs(result[target].astype("f") - clean[target]).mean()
    original = abs(image[target].astype("f") - clean[target]).mean()
    assert residual < original * .16


def test_versioned_gradient_route_preserves_protection_erasure_and_prior_dispatch(monkeypatch):
    shape = 520, 720
    center, width = (360, 260), 360
    _, image, mark = _scene(shape, center, width, 8500)
    matte = np.zeros(shape, "H")
    matte[205:249, 360:380] = 17000
    edit = _edit(shape, center, width, general_remove.GRADIENT_CLASSIC, erased=True, protected=True)
    draft = remove_coverage(shape, edit["strokes"], explicit_closure=True) > 0
    scope = draft & (matte == 0)
    result = clean_regions(image, matte, {}, edit)
    np.testing.assert_array_equal(result[~scope], image[~scope])
    assert np.any(result[scope & (mark > .7)] != image[scope & (mark > .7)])
    alternative = image.copy()
    alternative[matte != 0] = (1200, 11000, 57000)
    rerendered = clean_regions(alternative, matte, {}, edit)
    np.testing.assert_array_equal(rerendered[scope], result[scope])

    def unexpected(*_):
        pytest.fail("A saved stable-engine record must bypass the new route")

    monkeypatch.setattr(remove_gradient, "reconstruct", unexpected)
    clean_regions(image, matte, {}, dict(edit, remove_engine=general_remove.STABLE_CLASSIC))


@pytest.mark.parametrize("width", [1150, 1510, 1900])
def test_full_size_gradient_across_proxy_resolution(width):
    shape = 2900, 3800
    center = (1900, 1450)
    clean, image, mark = _scene(shape, center, width, 2800)
    matte = np.zeros(shape, "H")
    edit = _edit(shape, center, width, general_remove.GRADIENT_CLASSIC)
    result = clean_regions(image, matte, {}, edit)
    target = mark > .20
    residual = abs(result[target].astype("f") - clean[target]).mean()
    original = abs(image[target].astype("f") - clean[target]).mean()
    assert residual < .13 * original
    np.testing.assert_array_equal(result[::12, ::12][mark[::12, ::12] == 0],
                                  image[::12, ::12][mark[::12, ::12] == 0])


def test_dark_cable_uses_two_fitted_floor_banks(monkeypatch):
    y, x = np.indices((450, 640), dtype=np.float32)
    floor = y > 212 + .08 * x
    light = 44000 + 7 * x - 12 * y - 9600 * floor
    light += np.random.default_rng(11).normal(0, 130, floor.shape)
    clean = np.stack((light - 3800, light, light + 2100), axis=2).astype("H")
    wire_x = 321 + 46 * np.sin(y / 82)
    core = abs(x - wire_x) <= 7
    image = clean.copy()
    image[core] = [6600, 7100, 7700]
    pending = PendingStrokes()
    key = DraftKey(("floor-cable", "remove"), 1, "clean", "remove")
    points = tuple((round(321 + 46 * np.sin(row / 82), 3), row) for row in range(-10, 462, 8))
    clip = (0, 0, 640, 450)
    pending.add(key, Stroke(points, 39, 100, 0, 0), clip=clip)
    edit = dict(pending.take(key, clip=clip), remove_engine=general_remove.GRADIENT)
    monkeypatch.setattr(general_remove, "_predict", lambda *_args, **_kw: pytest.fail("floor cable is classical"))
    result = clean_regions(image, np.zeros(floor.shape, "H"), {"floor": floor.astype("H") * 65535}, edit)
    assert abs(result[core].astype("f") - clean[core]).mean() < 360
    np.testing.assert_array_equal(result[~core], image[~core])


def test_isolated_opaque_color_in_wide_paint_preserves_most_surroundings():
    y, x = np.indices((430, 630), dtype=np.float32)
    light = 34000 + 9*x + 12000*(y > 220 + .06*x)
    clean = np.stack((light, light + 1100, light + 2800), axis=2).astype("H")
    core = ((x - 315) / 46)**2 + ((y - 235) / 9)**2 <= 1
    image = clean.copy()
    image[core] = (56000, 15500, 4000)
    edit = _edit(core.shape, (315, 235), 180, general_remove.GRADIENT_CLASSIC)
    scope = remove_coverage(core.shape, edit["strokes"], explicit_closure=True) > 0
    result = clean_regions(image, np.zeros(core.shape, "H"), {}, edit)
    residual = abs(result[core].astype("f") - clean[core]).mean()
    original = abs(image[core].astype("f") - clean[core]).mean()
    assert residual < .12 * original
    np.testing.assert_array_equal(result[~scope], image[~scope])
    assert np.count_nonzero(np.any(abs(result.astype("i") - image) > 771, axis=2) & ~core) < 150


@pytest.mark.parametrize("small_dark", [False, True])
def test_color_localization_defers_ambiguous_subset_of_a_larger_subject(small_dark):
    import cv2 as cv

    from StudioBackdrop.app.remove_isolated import opaque_color

    y, x = np.indices((410, 610), dtype=np.float32)
    painted = (x - 305)**2 + (y - 205)**2 < 130**2
    light = 34000 + (y > 205) * 10500
    colors = np.stack((light, light + 1000, light + 1800), axis=2).astype("H")
    if small_dark:
        # Dark color can describe a deep shadow on a multicolored subject.
        colors[(x - 305)**2 + (y - 205)**2 < 18**2] = (14500, 7000, 2500)
    else:
        # A high-chroma garment with varied light may be only part of it.
        stripe = (abs(x - 305) < 46) & (abs(y - 205) < 32)
        lighting = (y[stripe] - 205) * 170
        colors[stripe] = np.column_stack((53000 + lighting, 22000 + lighting, 10000 + lighting))
    distance = cv.distanceTransform((~painted).view(np.uint8), cv.DIST_L2, 5)
    assert opaque_color(colors, painted, ~painted, distance) is None
