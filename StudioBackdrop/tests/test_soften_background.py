import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app.cleanup import clean_regions


def _edit(*strokes, version=2):
    return {"kind": "smooth_background", "smooth_algorithm": version, "strokes": strokes}


def _brush(points, radius=64, strength=100, softness=35, **options):
    return dict(points=points, radius=radius, strength=strength, softness=softness, **options)


def _rgb(light):
    return np.rint(light[..., None] + [0, 1000, 2700]).astype(np.uint16)


@pytest.mark.parametrize("version", [2, 3])
def test_smooth_softens_both_sides_of_floor_transition_and_marked_shadow(version):
    y, x = np.mgrid[:240, :320]
    floor = y >= 133
    shadow = (x > 117) & (x < 202) & (y > 99) & (y < 158)
    source = _rgb(34000 + 6500 * floor - 10000 * shadow)
    stroke = _brush([(67, 125), (247, 125)], 68)
    result = clean_regions(source, np.zeros_like(floor), {"floor": floor, "shadow": shadow},
                           _edit(stroke, version=version))
    assert abs(int(result[133, 90, 0]) - int(result[132, 90, 0])) < 250
    assert result[95, 160, 0] < source[95, 160, 0] - 1000
    assert result[105, 160, 0] > source[105, 160, 0] + 2500
    np.testing.assert_array_equal(result[:56], source[:56])


@pytest.mark.parametrize("version", [2, 3])
def test_smoothing_excludes_subject_and_invalid_pixels_from_blur_and_grain(version):
    y, x = np.mgrid[:200, :240]
    matte = np.zeros_like(x, np.uint16)
    matte[(x - 116)**2 + (y - 85)**2 < 28**2] = 1
    valid = x > 16
    protected = (matte > 0) | ~valid
    source = _rgb(37500 + 1600 * np.sin(x / 18) - 4700 * np.exp(-((y - 105) / 8)**2))
    edited = source.copy()
    edited[protected] = (100, 64600, 3500)
    edit = _edit(_brush([(7, 105), (156, 105)], 66), version=version)
    output = clean_regions(edited, matte, {"valid": valid}, edit)
    expected = clean_regions(source, matte, {"valid": valid}, edit)
    np.testing.assert_array_equal(output[protected], edited[protected])
    np.testing.assert_array_equal(output[~protected], expected[~protected])
    assert output[105, 155, 0] > edited[105, 155, 0] + 1000


@pytest.mark.parametrize("version", [2, 3])
def test_repeated_passes_soften_light_while_retaining_correlated_grain(version):
    y, x = np.mgrid[:192, :260]
    grain = cv.GaussianBlur(np.random.default_rng(52).normal(size=x.shape).astype(np.float32),
                            (0, 0), .68)
    grain *= 1150 / grain.std()
    source = _rgb(42000 - 10000 * np.exp(-((y - 96) / 11)**2) + grain)
    matte = np.zeros_like(x, np.uint16)
    stroke = _brush([(55, 96), (200, 96)], 60, 65)
    first = clean_regions(source, matte, {}, _edit(stroke, version=version))
    repeated = clean_regions(source, matte, {}, _edit(stroke, stroke, stroke, stroke, version=version))
    committed = clean_regions(first, matte, {}, _edit(stroke, stroke, stroke, version=version))
    core = np.s_[78:114, 71:190, 0]

    def texture(array):
        patch = array[core].astype(np.float32)
        return (patch - cv.GaussianBlur(patch, (0, 0), 2.0))[5:-5, 5:-5].ravel()

    original = texture(source)
    for output in (first, repeated, committed):
        retained = texture(output)
        assert .88 < retained.std() / original.std() < 1.10
        assert np.corrcoef(retained, original)[0, 1] > .96
    assert source[96, :, 0].mean() < first[96, :, 0].mean() < repeated[96, :, 0].mean()
    assert first[96, :, 0].mean() < committed[96, :, 0].mean()


@pytest.mark.parametrize("version", [2, 3])
def test_radius_controls_blur_scale_and_eraser_resets_all_prior_radii(version):
    y, x = np.mgrid[:180, :260]
    source = _rgb(39000 - 10000 * np.exp(-((y - 90) / 18)**2))
    matte = np.zeros_like(x, np.uint16)
    small = _brush([(50, 90), (200, 90)], 22)
    broad = _brush([(50, 90), (200, 90)], 69)
    erase = _brush([(130, 90)], 9, erase=True)
    repaint = _brush([(130, 90)], 6)
    narrow = clean_regions(source, matte, {}, _edit(small, version=version))
    wide = clean_regions(source, matte, {}, _edit(broad, version=version))
    reset = clean_regions(source, matte, {}, _edit(small, broad, erase, repaint, version=version))
    repainted = clean_regions(source, matte, {}, _edit(repaint, version=version))
    assert wide[90, 80, 0] > narrow[90, 80, 0] + 3000
    np.testing.assert_array_equal(reset[90, 138], source[90, 138])
    np.testing.assert_array_equal(reset[90, 130], repainted[90, 130])


def test_large_blur_at_frame_boundary_matches_a_supported_crop():
    from StudioBackdrop.app.soften_background import support

    y, x = np.mgrid[:340, :480]
    source = _rgb(40000 + 15*x + 1800*np.sin(y / 23) + 2600*np.cos(x / 41))
    matte = np.zeros_like(x, np.uint16)
    stroke = _brush([(85, 38), (479, 5)], 100, 80, 85)
    whole = clean_regions(source, matte, {}, _edit(stroke))
    x0 = 231 - support(stroke["radius"])
    translated = {**stroke, "points": [(px - x0, py) for px, py in stroke["points"]]}
    cropped = clean_regions(source[:, x0:], matte[:, x0:], {}, _edit(translated))
    np.testing.assert_allclose(cropped[:, 231 - x0:], whole[:, 231:], atol=1)
    assert np.max(np.abs(whole[:40, -80:, 0].astype(int) - source[:40, -80:, 0])) > 500


def test_grain_restoration_does_not_reintroduce_a_sharp_diagonal_contour():
    y, x = np.mgrid[:240, :270]
    grain = cv.GaussianBlur(np.random.default_rng(56).normal(size=x.shape).astype(np.float32),
                            (0, 0), .68)
    grain *= 80 / grain.std()
    edge = 15000 * (.5 + .5 * np.tanh((y - .5 * x - 48) / 3))
    source = _rgb(32000 + edge + grain)
    stroke = _brush([(44, 70), (228, 162)], radius=76)
    output = clean_regions(source, np.zeros_like(y, np.uint16), {}, _edit(stroke))
    cols = np.arange(56, 220, 2)
    centers = cols // 2 + 48
    offsets = np.arange(-14, 15)[:, None]

    def narrow_contour(array):
        profile = array[centers + offsets, cols, 0].mean(axis=1).astype(np.float32)
        slow = cv.GaussianBlur(profile[:, None], (1, 0), 4.5)[:, 0]
        return np.max(np.abs(profile[6:-6] - slow[6:-6]))

    assert narrow_contour(output) < .06 * narrow_contour(source)


def test_adjacent_smooth_passes_do_not_mix_opposing_gels_at_an_expanded_edge():
    from StudioBackdrop.app.composition import Frame
    from StudioBackdrop.app.quick_render import _smooth_frame_regions, _region
    from StudioBackdrop.app.soften_background import ALGORITHM

    y, x = np.ogrid[:570, :820]
    edge = 307 + .13 * (x - 590)
    fraction = .5 + .5 * np.tanh((y - edge) / 3.2)
    red, blue = np.array([58500, 11300, 12700]), np.array([5000, 17500, 57500])
    grain = np.random.default_rng(346).normal(0, 175, (570, 820))
    crease = 3900 * np.exp(-((y - edge - 24 - np.sin(x / 45) * 5) / 2.1)**2)
    source = np.rint(blue + fraction[..., None] * (red - blue)
                     + (grain - crease)[..., None]).astype(np.uint16)
    matte = np.zeros(source.shape[:2], np.uint16)
    frame = Frame.from_settings({"right": 125, "bottom": 96}, source.shape)
    scene = frame.render(source, matte)
    first = _brush([(620, 302), (720, 323)], 60, 92, 66)
    second = _brush([(751, 339.93), (816, 347.93)], 31, 100, 64)

    def apply(before, stroke, version):
        output = before.copy()
        edit = dict(_edit(stroke), smooth_algorithm=version, smooth_extension=True)
        for box, _, result in _smooth_frame_regions(
                before, frame, edit, lambda box: matte[_region(box)], {}):
            output[_region(box)] = result
        return output

    def edge_change(before, after):
        def gradient(rgb):
            rgb = rgb.astype(np.float32) / 257
            opponent = np.stack((rgb[..., 0] - rgb[..., 1], rgb[..., 2] - rgb[..., 1]), axis=2)
            local = cv.GaussianBlur(opponent, (0, 0), 2.2)
            return np.linalg.norm(local[8:] - local[:-8], axis=2)

        old, new = gradient(before), gradient(after)
        test_area = np.s_[320:395, 733:810]
        return np.count_nonzero((old[test_area] < 1.5) &
                                (new[test_area] > np.maximum(3, old[test_area] + 2)))

    first_old = apply(scene, first, 2)
    first_new = apply(scene, first, ALGORITHM)
    old = apply(first_old, second, 2)
    new = apply(first_new, second, ALGORITHM)
    old_artifact = edge_change(first_old, old)
    assert old_artifact > 100
    assert edge_change(first_new, new) <= old_artifact * .25
    assert np.count_nonzero(new != first_new) > 1000
    from StudioBackdrop.app.adaptive_smooth import paint

    affected = (paint(scene.shape[:2], _edit(first, second), native=True) > 0)
    np.testing.assert_array_equal(new[~affected], scene[~affected])


def test_mixed_brush_sizes_match_separate_applies_across_tile_edges(monkeypatch):
    from StudioBackdrop.app import quick_render as qr
    from StudioBackdrop.app.soften_background import ALGORITHM

    y, x = np.mgrid[:344, :540]
    rgb = _rgb(39000 + 200 * np.sin(x / 7) - 9000 * np.exp(-((y - 161) / 13)**2))
    matte = (x > 425) & (y < 179)
    wide = _brush([(105, 149), (449, 162)], 66, 83, 69)
    small = _brush([(125, 169), (377, 162)], 29, 94, 64)
    edit = dict(_edit(wide, small), smooth_algorithm=ALGORITHM)
    first = clean_regions(rgb, matte, {}, dict(edit, strokes=[wide]))
    expected = clean_regions(first, matte, {}, dict(edit, strokes=[small]))
    np.testing.assert_array_equal(clean_regions(rgb, matte, {}, edit), expected)
    shape = rgb.shape
    monkeypatch.setattr(qr, "_WORK_PIXELS", 49_000)
    assert sum(len(list(qr._background_areas(edit, box))) for box in qr._boxes(edit, shape)) > 1
    result = qr.render_regions({"rgb": rgb, "matte": matte, "surfaces": {}}, edit, 2)
    tiled = rgb.copy()
    for tile, (pixels, masks) in result["patches"].items():
        tiled[qr._region(tile)] = pixels
        np.testing.assert_array_equal(masks, matte[qr._region(tile)])
    np.testing.assert_array_equal(tiled, expected)
    np.testing.assert_array_equal(tiled[matte], rgb[matte])


@pytest.mark.parametrize("weighted", [False, True])
def test_long_mixed_scrub_bounds_support_and_preserves_later_subtraction(tmp_path, monkeypatch, weighted):
    from StudioBackdrop.app import quick_render as qr, soften_background

    y, x = np.mgrid[:145, :173]
    rgb = _rgb(29000 + 1800 * np.sin(x / 7) + 1700 * np.cos(y / 12))
    matte = np.zeros_like(x, dtype=np.uint16)
    strokes = [_brush([(84, 65)], radius=r) for r in (42, 36, 48, 36)]
    strokes += [_brush([(60, 72)], radius=17, strength=50, softness=100, erase=True,
                       radial_falloff=True, weighted_subtract=weighted)]
    edit = _edit(*strokes, version=3)
    expected = clean_regions(rgb, matte, {}, edit)
    if weighted:
        baseline = clean_regions(rgb, matte, {}, dict(edit, strokes=strokes[:-1]))
        center = (72, 60)
        applied = np.abs(expected[center].astype(int) - rgb[center])
        original = np.abs(baseline[center].astype(int) - rgb[center])
        assert np.all((applied > 0) & (applied < original))
    monkeypatch.setattr(soften_background, "support", lambda radius: 350)
    assert len(list(qr._smooth_passes(edit))) == 4
    context = dict(rgb=rgb, matte=matte, surfaces={}, tile_directory=tmp_path)
    result = qr.render_regions(context, edit, 8)
    assert result["revision"] == 8
    np.testing.assert_array_equal(result["patches"][(0, 0, 173, 145)][0], expected)
