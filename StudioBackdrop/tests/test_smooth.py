import numpy as np
import pytest

from StudioBackdrop.app.cleanup import _paint, clean_regions
from StudioBackdrop.app.quick_render import render_regions
from StudioBackdrop.app.sampling import InvalidSample


def _edge_fixture():
    y, x = np.indices((700, 1000))
    light = 49000 + 2.5 * (y - 300) - .021 * (y - 370)**2 - .009 * (x - 500)**2
    expected = np.round(light[:, :, None] + [0, 850, 2200]).astype(np.uint16)
    band = 13500 * np.exp(-((y - 367) / 61)**2) * np.clip((x - 508) / 430, 0, 1)
    image = np.round(expected - band[:, :, None]).astype(np.uint16)
    matte = np.zeros(y.shape, dtype=np.uint16)
    matte[331:360, 490:518] = 1200
    shadow = np.zeros_like(matte)
    shadow[489:503, 595:624] = 65535
    image[matte > 0] = (13000, 8500, 11000)
    image[shadow > 0] -= 2700
    return expected, image, matte, {"shadow": shadow}


def _brush(strength=65, softness=21):
    return {"kind": "smooth_background", "strokes": [{
        "points": [(697, 343), (865, 342), (999, 367)],
        "radius": 181, "strength": strength, "softness": softness,
    }]}


def _assemble(base, patches):
    result = base.copy()
    for (x0, y0, x1, y1), (pixels, _) in patches.items():
        result[y0:y1, x0:x1] = pixels
    return result


def test_broad_smooth_recovers_curved_illumination_at_frame_over_multiple_passes():
    expected, image, matte, surfaces = _edge_fixture()
    edit = _brush()
    base = {"rgb": image, "matte": matte, "surfaces": surfaces}
    patches = render_regions(base, edit, 1)["patches"]
    first = _assemble(image, patches)
    np.testing.assert_array_equal(first, clean_regions(image, matte, surfaces, edit))
    next_patches = render_regions({**base, "patches": patches}, edit, 2)["patches"]
    second = _assemble(first, next_patches)

    stripe = np.s_[344:391, -35:, :]
    target = expected[stripe].astype(int)
    first_error = np.mean(abs(first[stripe] - target))
    assert first_error < .25 * np.mean(abs(image[stripe] - target))
    assert np.mean(abs(second[stripe] - target)) < first_error * .7
    protected = (matte > 0) | (surfaces["shadow"] != 0)
    np.testing.assert_array_equal(second[protected], image[protected])
    np.testing.assert_array_equal(second[:, :510], image[:, :510])


def test_broad_smooth_preserves_zero_strength_and_respects_softness():
    _, image, matte, surfaces = _edge_fixture()
    np.testing.assert_array_equal(clean_regions(image, matte, surfaces, _brush(0)), image)
    low = clean_regions(image, matte, surfaces, _brush(30))
    middle = clean_regions(image, matte, surfaces, _brush(65))
    high = clean_regions(image, matte, surfaces, _brush(100))
    assert image[367, -1, 0] < low[367, -1, 0] < middle[367, -1, 0] < high[367, -1, 0]
    # The same geometric outline has a gentler weight slope as softness increases.
    outer = np.s_[179:230, -1]
    slopes = [np.max(abs(np.diff(_paint(matte.shape, _brush(65, softness))[outer])))
              for softness in (0, 21, 80)]
    assert slopes[2] < slopes[1] < slopes[0]


def test_disconnected_small_smooth_brush_keeps_its_local_fit():
    _, image, matte, surfaces = _edge_fixture()
    image[155:162, 288:295] -= 6000
    small = {"points": [(291, 158)], "radius": 10, "softness": 30, "strength": 65}
    edit = _brush()
    edit["strokes"].append(small)
    joint = clean_regions(image, matte, surfaces, edit)
    local = clean_regions(image, matte, surfaces, {**edit, "strokes": [small]})
    np.testing.assert_array_equal(joint[140:175, 270:310], local[140:175, 270:310])


def _adaptive(points, radius=21, strength=65, softness=45):
    return {"kind": "smooth_background", "adaptive_smooth": True, "strokes": [{
        "points": points, "radius": radius, "strength": strength, "softness": softness,
    }]}


def test_scrubbing_counts_passes_per_pixel_without_dwell_or_event_rate_gain():
    shape = (100, 235)
    start, end, halfway = (28, 50), (205, 50), (108, 50)
    once = _paint(shape, _adaptive([start, end]))
    twice = _paint(shape, _adaptive([start, end, halfway]))
    three = _paint(shape, _adaptive([start, end, halfway, end]))
    assert .5 < once[50, 150] < .8
    assert once[50, 150] < twice[50, 150] < three[50, 150] < 1
    assert three[50, 150] - twice[50, 150] < twice[50, 150] - once[50, 150]
    np.testing.assert_array_equal(once[:, :80], three[:, :80])
    dense = [(x, 50) for x in range(28, 206)] + [end] * 50 + [(x, 50) for x in range(205, 107, -1)]
    np.testing.assert_allclose(_paint(shape, _adaptive(dense)), twice, atol=2e-6)
    np.testing.assert_array_equal(_paint(shape, _adaptive([start] * 50)), _paint(shape, _adaptive([start])))
    lifted = _adaptive([start, end])
    lifted["strokes"].append(_adaptive([end, halfway])["strokes"][0])
    np.testing.assert_allclose(_paint(shape, lifted)[50, 150], twice[50, 150], atol=2e-6)


def test_short_reversal_under_a_broad_brush_survives_dense_turn_events():
    def center(points):
        return _paint((100, 170), _adaptive(points, radius=80))[50, 85]

    start, end = (63, 50), (106, 50)
    once = center([start, end])
    twice = center([start, end, start])
    assert twice > once
    assert center([start, end, (105, 50.25), (100, 50.25), start]) == pytest.approx(twice)
    assert center([start, end, (105, 50.25), end]) == pytest.approx(once)


def test_scrubbing_lifts_marked_shadows_without_touching_subject_or_erasures():
    y, x = np.indices((190, 300))
    expected = np.stack((42000 + x - y, 43000 + 2*x, 44000 + 2*y - x), axis=-1).astype(np.uint16)
    matte = np.zeros(x.shape, np.uint16)
    matte[42:93, 97:159] = 65535
    matte[93, 97:159] = 1
    shadow = np.zeros_like(matte)
    shadow[94:113, 75:220] = 65535
    image = expected.copy()
    image[shadow > 0] -= 14000
    image[matte > 0] = [65535, 18000, 23000]
    edit = _adaptive([(50, 100), (245, 100)], radius=40)

    def apply():
        return clean_regions(image, matte, {"shadow": shadow}, edit)

    first = apply()
    edit["strokes"] *= 6
    final = apply()
    assert image[94, 110, 0] < first[94, 110, 0] < final[94, 110, 0]
    assert np.max(abs(final[shadow > 0].astype(int) - expected[shadow > 0])) < 40
    np.testing.assert_array_equal(final[matte > 0], image[matte > 0])
    np.testing.assert_array_equal(final[:60], image[:60])
    erase = {"points": [(110, 100)], "radius": 15, "erase": True}
    edit["strokes"].append(erase)
    np.testing.assert_array_equal(apply()[94:102, 105:115], image[94:102, 105:115])
    edit["strokes"].append(_adaptive([(110, 100)])["strokes"][0])
    np.testing.assert_array_equal(apply()[100, 110], first[100, 110])


def test_adaptive_preserves_real_grain_on_curved_light_and_corrects_wrinkles():
    y, x = np.indices((410, 570))
    light = 43000 - .035 * (x - 245)**2 - .04 * (y - 120)**2
    grain = np.random.default_rng(240).normal(0, 100, (*x.shape, 1))
    expected = np.rint(light[..., None] + grain + [0, 1200, 2100]).astype(np.uint16)
    crease = 3800 * np.exp(-((y - 220 + 10 * np.cos(x / 45)) / 4)**2)
    shadow = 4200 * np.exp(-((y - 202) / 49)**2 - ((x - 260) / 110)**2)
    image = expected - np.rint(crease + shadow).astype(np.uint16)[..., None]
    stroke = _adaptive([(100, 207), (480, 207)], 131)
    matte = np.zeros_like(x, np.uint16)
    core = np.s_[163:246, 180:390, 0]
    errors = []
    for n in (1, 3, 6):
        edit = {**stroke, "strokes": stroke["strokes"] * n}
        result = clean_regions(image, matte, {}, edit)
        delta = result[core].astype(int) - expected[core]
        errors.append(np.mean(abs(delta)))
        np.testing.assert_array_equal(result[:75], image[:75])
    assert errors[2] < errors[1] < errors[0] and errors[2] < 120
    retained = np.diff(result[core].astype(int), axis=1)
    original = np.diff(expected[core].astype(int), axis=1)
    assert .75 < retained.std() / original.std() < 1.2
    assert np.corrcoef(retained.ravel(), original.ravel())[0, 1] > .7


def test_adaptive_small_stroke_inside_marked_shadow_finds_clean_light_beyond_it():
    y, x = np.indices((160, 200))
    expected = np.stack((41000 + x, 41600 - y, 42000 + 2*x + y), axis=-1).astype(np.uint16)
    shadow = np.hypot(x - 100, y - 80) < 53
    image = expected.copy()
    image[shadow] -= 8000
    edit = _adaptive([(100, 80)], radius=9, strength=100)
    out = clean_regions(image, np.zeros_like(shadow), {"shadow": shadow}, edit)
    np.testing.assert_allclose(out[80, 100], expected[80, 100], atol=2)
    np.testing.assert_array_equal(out[:, :90], image[:, :90])
    with pytest.raises(InvalidSample, match="clean"):
        clean_regions(image, np.zeros_like(shadow), {"shadow": np.ones_like(shadow)}, edit)


def test_adaptive_splits_real_floor_step_and_keeps_both_sides():
    y, x = np.indices((200, 250))
    floor = np.where(y >= 106, 65535, 0).astype(np.uint16)
    expected = np.stack((42000+x, 43000-y, 45500+x), axis=-1) + (floor[..., None] > 0) * 8400
    image = expected.astype(np.uint16)
    image[101:111, 108:135] -= 9600
    edit = _adaptive([(90, 105), (159, 105)], radius=22, strength=100)
    out = clean_regions(image, np.zeros_like(floor), {"floor": floor}, edit)
    np.testing.assert_allclose(out[102:110, 110:132], expected[102:110, 110:132], atol=2)


def test_adaptive_zero_strength_and_exact_eraser_cancel_without_donor_fit():
    image = np.zeros((40, 40, 3), np.uint16)
    coverage = np.zeros(image.shape[:2], np.uint16)
    inactive = _adaptive([(12, 14)], radius=120, strength=0)
    np.testing.assert_array_equal(clean_regions(image, coverage, {}, inactive), image)
    stroke = _adaptive([(12, 14)], radius=120)
    stroke["strokes"].append({**stroke["strokes"][0], "erase": True})
    np.testing.assert_array_equal(clean_regions(image, coverage, {}, stroke), image)


def test_repeated_adaptive_smooth_preserves_strong_correlated_grain():
    import cv2 as cv

    y, x = np.mgrid[:330, :450]
    noise = np.random.default_rng(412923).normal(size=x.shape).astype(np.float32)
    noise = cv.GaussianBlur(noise, (0, 0), .68)
    noise *= 1250 / noise.std()
    clean = 38000 + 2 * x + 4 * y + noise
    defect = 5600 * np.exp(-((x - 224) / 103)**4 - ((y - 175) / 33)**2)
    expected = np.rint(clean[..., None] + [0, 700, 1800]).astype(np.uint16)
    source = np.rint(expected - defect[..., None]).astype(np.uint16)
    operation = _adaptive([(103, 175), (346, 175)], 105)
    operation["strokes"] *= 3
    result = clean_regions(source, np.zeros(x.shape, np.uint16), {}, operation)
    core = np.s_[142:208, 148:303, 0]

    def texture(image):
        patch = image[core].astype(np.float32)
        return (patch - cv.GaussianBlur(patch, (0, 0), 2.5))[8:-8, 8:-8]

    original = texture(expected)
    repaired = texture(result)
    assert .9 < repaired.std() / original.std() < 1.1
    assert np.corrcoef(original.ravel(), repaired.ravel())[0, 1] > .98
    assert np.abs(result[core].astype(float) - expected[core]).mean() < 650
    np.testing.assert_array_equal(source[:65], result[:65])


def test_adaptive_broad_corner_preserves_colored_lighting_while_smoothing_a_crease():
    y, x = np.mgrid[:640, :820]
    transition = .5 + .5 * np.tanh((y - .41*x - 245) / 53)
    clean = np.rint([4100, 14800, 22800] + transition[..., None] * [47000, 37200, 31200])
    clean = clean.astype(np.uint16)
    center = 550 - 12 * np.cos(x / 45)
    crease = np.rint(1900 * np.exp(-((y - center) / 3)**2 - ((x - 692) / 160)**2))
    source = clean - crease.astype(np.uint16)[..., None]
    floor = np.where((y > 330) & (x > 625), 65535, 0).astype(np.uint16)
    edit = _adaptive([(470, 595), (796, 526), (819, 630)], 190, 85, 86)
    target = clean[505:, 620:].astype(np.int32)
    repaired = clean_regions(source, np.zeros_like(floor), {"floor": floor}, edit)
    delta = repaired[505:, 620:] - target
    assert np.quantile(np.max(np.abs(delta), axis=-1), .99) < 1500
    assert np.quantile(np.ptp(delta, axis=-1), .99) < 500
    wrinkle = (np.abs(y - center) < 1) & (x >= 655) & (x <= 755)
    assert np.mean(np.abs(repaired[wrinkle].astype(int) - clean[wrinkle])) < .7 * crease[wrinkle].mean()
    np.testing.assert_array_equal(repaired[:330], source[:330])


@pytest.mark.parametrize("rotation", [0, 1, 2, 3])
def test_adaptive_edge_fit_does_not_extrapolate_small_donor_ripples(rotation):
    y, x = np.mgrid[:700, :1000]
    light = 47000 + 3*x - 6*y + 80*np.sin(x/32) + 100*np.sin(y/25)
    clean = np.rint(light[..., None] + [0, 700, 1400]).astype(np.uint16)
    band = 12500 * np.exp(-((y - 560) / 48)**2 - ((x - 1000) / 500)**2)
    source = clean - np.rint(band).astype(np.uint16)[..., None]
    points = [(410, 560), (999, 560)]
    height, width = y.shape
    for _ in range(rotation):
        points = [(py, width - 1 - px) for px, py in points]
        height, width = width, height
    edit = _adaptive(points, 180, 100, 40)
    rotated = np.rot90(source, rotation).copy()
    repaired = clean_regions(rotated, np.zeros(rotated.shape[:2], np.uint16), {}, edit)
    result = np.rot90(repaired, -rotation)
    edge = np.s_[535:585, 930:]
    error = np.abs(result[edge].astype(int) - clean[edge])
    assert error.mean() < 1100
