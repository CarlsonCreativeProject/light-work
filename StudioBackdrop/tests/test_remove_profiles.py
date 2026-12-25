import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import general_remove, remove_profiles
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke


@pytest.mark.parametrize("protect_subject", [False, True])
def test_transmission_retains_edge_and_respects_saved_coverage(protect_subject, monkeypatch):
    shape = 280, 340
    y, x = np.indices(shape)
    backdrop = np.where((x > 178) & (y > 150), 21000, 45100) + 3*x + 5*y
    grain = np.random.default_rng(2).integers(-180, 181, shape)
    clean = ((backdrop + grain)[..., None] + [1000, 0, -1700]).astype("H")
    opacity = np.maximum(0, 1 - ((x-164)/53)**2 - ((y-138)/48)**2)**1.8
    damaged = np.rint(clean * (1-opacity[..., None] * [.25, .39, .17])).astype("H")
    matte = np.where((x > 178) & (y > 150), 32768, 0).astype("H")
    key = DraftKey(("profile", "remove"), 1, "clean", "remove")
    pending = PendingStrokes()
    clip = (0, 0, shape[1], shape[0])
    pending.add(key, Stroke(((164, 138),), 74, 100, 0, 0), clip=clip)
    pending.add(key, Stroke(((131, 116),), 7, 100, 0, 0, erase=True), clip=clip)
    edit = dict(pending.take(key, protect_subject=protect_subject, clip=clip),
                remove_engine=general_remove.PROFILE_CLASSIC)
    coverage = remove_coverage(shape, edit["strokes"], explicit_closure=True) > 0
    effective = coverage & (matte == 0) if protect_subject else coverage
    result = clean_regions(damaged, matte if protect_subject else None, {}, edit)
    marked = effective & (opacity > .08)
    error = abs(result[marked].astype("f") - clean[marked]).mean()
    original_error = abs(damaged[marked].astype("f") - clean[marked]).mean()
    assert error < .14 * original_error
    np.testing.assert_array_equal(result[~effective], damaged[~effective])
    np.testing.assert_array_equal(result[131:143, 246:], damaged[131:143, 246:])

    def unexpected(*args):
        pytest.fail("Saved gradient edits must bypass the newer color fit")

    monkeypatch.setattr(remove_profiles, "repair", unexpected)
    clean_regions(damaged, matte, {}, dict(edit, remove_engine=general_remove.GRADIENT_CLASSIC))


def test_periodic_weave_recovers_lighting_and_phase_within_local_stain():
    y, x = np.indices((250, 300))
    fibers = 2900*np.sin(x * (2*np.pi/5)) + 2250*np.cos(y * (2*np.pi/6))
    light = 4900*np.cos(x/28) + 10*y
    clean = np.rint((fibers + light)[..., None] + [27800, 34100, 40600]).astype("H")
    brush = (x-139)**2 + (y-120)**2 < 54**2
    opacity = np.maximum(0, 1 - ((x-139)/36)**2 - ((y-120)/22)**2)**1.7
    damaged = np.rint(clean * (1-opacity[..., None] * [.15, .55, .62])).astype("H")
    distance = cv.distanceTransform((~brush).view("B"), cv.DIST_L2, 5)
    fitted = remove_profiles.repair_weave(damaged, brush, ~brush, distance)
    assert fitted is not None
    marked = opacity[brush] > .15
    error = abs(fitted[marked] - clean[brush][marked]).mean()
    old = abs(damaged[brush][marked].astype("f") - clean[brush][marked]).mean()
    assert error < .10 * old
    np.testing.assert_allclose(fitted[opacity[brush] == 0], damaged[brush][opacity[brush] == 0], atol=.01)
    opaque = damaged.copy()
    opaque[opacity > .18] = [40000, 14000, 18000]
    assert remove_profiles.repair_weave(opaque, brush, ~brush, distance) is None


def test_shadow_join_softens_weak_shoulder_without_removing_cast_shadow():
    y, x = np.indices((280, 440), dtype="f")
    u = y - (127 + .13*x)
    broad_shadow = 90 + .25*u + .0016*(u-9)**2
    crease = (3.7/(1+np.exp(-np.clip(u/1.1, -80, 80))) - 1.85)
    clean = np.rint(257*(broad_shadow + crease))[..., None].astype("H")
    image = np.repeat(clean, 3, axis=2)
    mask = ((x < 280) & (abs(u) < 40)) | ((x-280)**2+(y-163.4)**2 < 40**2)
    shadow = u < 16
    replacement = remove_profiles.soften_shadow_join(image, mask, ~mask, shadow)
    assert replacement is not None
    result = image.copy()
    result[mask] = replacement.round().astype("H")
    ys = np.rint((127 + .13 * np.arange(30, 180))).astype(int)
    cols = np.arange(30, 180)
    old = (image[ys+2, cols, 0] - image[ys-2, cols, 0]).mean()
    new = (result[ys+2, cols, 0] - result[ys-2, cols, 0]).mean()
    assert new < .73 * old
    np.testing.assert_array_equal(result[abs(u) > 20], image[abs(u) > 20])
    turned = remove_profiles.soften_shadow_join(image.transpose(1, 0, 2), mask.T.copy(),
                                               (~mask).T, shadow.T)
    restored = image.transpose(1, 0, 2).copy()
    restored[mask.T] = turned.round().astype("H")
    np.testing.assert_allclose(restored.transpose(1, 0, 2), result, atol=1)
    np.testing.assert_array_equal(restored[~mask.T], image.transpose(1, 0, 2)[~mask.T])
    hard = (image.astype("f") + (u >= 0)[..., None] * 6000).astype("H")
    assert remove_profiles.soften_shadow_join(hard, mask, ~mask, shadow) is None


@pytest.mark.parametrize("offset, angle, falloff", [((10, -9), .57, 2.6), ((-17, 8), -.81, 1.19)])
def test_supported_rotated_tint_with_off_center_coverage(offset, angle, falloff):
    y, x = np.indices((225, 270), dtype=np.float32)
    c, s = np.cos(angle), np.sin(angle)
    u, v = x-130-offset[0], y-112-offset[1]
    extent = ((c*u+s*v)/47)**2 + ((-s*u+c*v)/34)**2
    opacity = np.maximum(0, 1-extent)**falloff
    light = 37400 + 48*x - 23*y - .09*(x-110)**2
    grain = np.random.default_rng(4).integers(-220, 221, light.shape)
    clean = np.rint((light + grain)[..., None] + [-1300, 500, 2300]).astype("H")
    damaged = np.rint(clean * (1-opacity[..., None]*[.19, .31, .15])).astype("H")
    coverage = (x-130)**2 + (y-112)**2 < 72**2
    fitted = remove_profiles.repair(damaged, coverage, ~coverage, np.ones(coverage.shape, bool))
    assert fitted is not None
    marked = opacity[coverage] > .09
    error = abs(fitted[marked] - clean[coverage][marked]).mean()
    original = abs(damaged[coverage][marked].astype("f") - clean[coverage][marked]).mean()
    assert error < .09 * original
    np.testing.assert_allclose(fitted[opacity[coverage] == 0],
                               damaged[coverage][opacity[coverage] == 0], atol=257)


def test_weave_maps_a_large_painted_fringe_in_two_dimensions(monkeypatch):
    y, x = np.indices((265, 270))
    weave = 2850*np.sin(x * (2*np.pi/5)) + 2200*np.cos(y * (2*np.pi/6))
    clean = np.rint((weave + 2*x + 3*y)[..., None] + [29000, 35000, 41500]).astype("H")
    brush = (abs(x-135) < 110) & (abs(y-132) < 110)
    # A substantial pale fringe stays under the strong core threshold.
    core = np.maximum(0, 1 - ((x-135)/49)**2 - ((y-132)/34)**2)**1.7
    fringe = brush & ((x-135)**2 + (y-132)**2 > 62**2)
    opacity = .052 * fringe + .62 * core
    damaged = np.rint(clean * (1-opacity[..., None] * [.14, .64, .58])).astype("H")
    distance = cv.distanceTransform((~brush).view("B"), cv.DIST_L2, 5)
    captured = []
    remap = cv.remap

    def record_map(field, map_x, map_y, interpolation):
        captured.append(map_x.shape)
        return remap(field, map_x, map_y, interpolation)

    monkeypatch.setattr(cv, "remap", record_map)
    fitted = remove_profiles.repair_weave(damaged, brush, ~brush, distance)
    assert fitted is not None
    assert len(captured) == 1
    rows, columns = captured[0]
    assert 0 < rows <= 220 and 0 < columns <= 220
    assert rows * columns > 32767
    assert np.count_nonzero(np.any(abs(fitted - damaged[brush]) > 1, axis=1)) > 32767
    assert np.isfinite(fitted).all()
