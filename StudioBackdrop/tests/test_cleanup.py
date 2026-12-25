import numpy as np
import pytest

from StudioBackdrop.app.quick_render import render_regions
from StudioBackdrop.app.sampling import InvalidSample


def clean(image, subject, surfaces, edit):
    from StudioBackdrop.app.cleanup import clean_regions

    return clean_regions(image, subject, surfaces, edit)


def gradient(shape=(96, 112)):
    y, x = np.indices(shape)
    return np.stack((28000 + 27*x - 11*y, 31000 + 21*x - 8*y,
                     35000 + 15*x - 5*y), axis=-1).astype(np.uint16)


def brush(points, radius=10, kind="smooth_background", strength=100, softness=50):
    return {"kind": kind, "strokes": [{"points": points, "radius": radius,
                                      "strength": strength, "softness": softness}]}


@pytest.mark.parametrize("x,y", [(0, 48), (111, 48), (56, 0), (56, 95), (0, 0), (111, 95)])
def test_smooth_reconstructs_dark_edges_and_corners(x, y):
    expected = gradient()
    image = expected.copy()
    yy, xx = np.indices(expected.shape[:2])
    distance = np.hypot(xx - x, yy - y)
    image[distance <= 7] -= 10500
    out = clean(image, np.zeros(distance.shape, np.uint16), {}, brush([(x, y)]))
    assert np.max(abs(out[y, x].astype(int) - expected[y, x])) <= 3
    assert np.array_equal(out[distance > 11], image[distance > 11])


def test_thin_gesture_fits_clean_samples_outside_entire_stroke():
    expected = gradient()
    image = expected.copy()
    image[47:50, 8:101] -= 7000
    out = clean(image, np.zeros(image.shape[:2], np.uint16), {},
                brush([(7, 48), (102, 48)], radius=2, softness=0))
    assert np.array_equal(out[48, 8:101], expected[48, 8:101])
    assert np.array_equal(out[52], image[52])


def test_robust_fit_rejects_an_unpainted_dark_neighbor():
    expected = gradient()
    image = expected.copy()
    image[40:56, 47:65] -= 9000
    image[65:70, 34:80] -= 15000
    out = clean(image, np.zeros(image.shape[:2], np.uint16), {}, brush([(56, 48)], 13))
    assert np.max(abs(out[48, 56].astype(int) - expected[48, 56])) <= 3
    assert np.array_equal(out[65:70], image[65:70])


def test_remove_reconstructs_each_surface_and_protects_adjacent_limb():
    expected = gradient()
    expected[50:] += 6900
    image = expected.copy()
    subject = np.zeros(image.shape[:2], np.uint16)
    floor, shadow = subject.copy(), subject.copy()
    floor[50:] = 65535
    shadow[47:59, 47:63] = 65535
    shadow[68:71, 33:70] = 65535
    image[shadow > 0] -= 7500
    subject[28:69, 45:47] = 65535
    subject[28:69, 47] = 1200
    image[subject > 0] = [47000, 12000, 16000]
    out = clean(image, subject, {"floor": floor, "shadow": shadow},
                brush([(54, 48), (54, 56)], 11, "remove_background"))
    for y in (48, 52, 56):
        assert np.max(abs(out[y, 54].astype(int) - expected[y, 54])) <= 3
    assert np.array_equal(out[subject > 0], image[subject > 0])
    assert np.array_equal(out[68:71], image[68:71])


def test_smooth_preserves_a_painted_contact_shadow():
    image = gradient()
    shadow = np.zeros(image.shape[:2], np.uint16)
    shadow[42:52, 51:62] = 65535
    image[shadow > 0] -= 5000
    out = clean(image, np.zeros_like(shadow), {"shadow": shadow}, brush([(56, 48)]))
    assert np.array_equal(out, image)


def test_no_clean_donors_leave_input_unchanged_for_review():
    image = gradient()
    before = image.copy()
    subject = np.full(image.shape[:2], 65535, np.uint16)
    subject[42:55, 50:63] = 0
    with pytest.raises(InvalidSample, match="clean"):
        clean(image, subject, {}, brush([(56, 48)], 12))
    assert np.array_equal(image, before)


def test_remove_transfers_backdrop_texture_to_a_floor_scuff():
    image = gradient()
    y, x = np.indices(image.shape[:2])
    texture = np.where((x + y) % 2 == 0, 160, -160)
    image = (image.astype(int) + texture[..., None]).astype(np.uint16)
    floor = np.full(image.shape[:2], 65535, np.uint16)
    image[42:55, 48:64] -= 7000
    out = clean(image, np.zeros_like(floor), {"floor": floor},
                brush([(56, 48)], 13, "remove_background"))
    residual = out[45:52, 53:60, 0].astype(int) - gradient()[45:52, 53:60, 0]
    assert abs(residual.mean()) < 50
    assert 100 < residual.std() < 220


def test_wide_render_is_seamless_and_next_pass_works_on_latest_tiles():
    expected = gradient((1700, 1700))
    image = expected.copy()
    for row in range(100, 1600):
        image[row - 3:row + 4, row] -= 7000
    subject = np.zeros(image.shape[:2], np.uint16)
    base = {"rgb": image, "matte": subject, "surfaces": {}}
    edit = brush([(100, 100), (1599, 1599)], 12, strength=65)
    first = render_regions(base, edit, 2)["patches"]
    second = render_regions({**base, "patches": first}, edit, 3)["patches"]
    for coordinate in (380, 770, 868, 900, 1520):
        tile_start = coordinate // 256 * 256
        pos = coordinate - tile_start
        tile_end = min(tile_start + 256, image.shape[0])
        key = (tile_start, tile_start, tile_end, tile_end)
        target = int(expected[coordinate, coordinate, 0])
        pass_one = int(first[key][0][pos, pos, 0])
        pass_two = int(second[key][0][pos, pos, 0])
        assert abs(pass_one - (target - 2450)) <= 3
        assert abs(pass_two - (target - 858)) <= 3



def test_wide_tiled_result_matches_one_continuous_fit():
    image = gradient((1500, 1500))
    y, x = np.indices(image.shape[:2])
    image = (image.astype(int) + (900 * np.sin(x / 250))[..., None]).astype(np.uint16)
    image[abs(x - y) < 4] -= 6000
    subject = np.zeros(image.shape[:2], np.uint16)
    edit = brush([(0, 0), (1499, 1499)], 12)
    whole = clean(image, subject, {}, edit)
    tiled = render_regions({"rgb": image, "matte": subject, "surfaces": {}}, edit, 2)
    assembled = image.copy()
    for (x0, y0, x1, y1), (pixels, _) in tiled["patches"].items():
        assembled[y0:y1, x0:x1] = pixels
    np.testing.assert_array_equal(assembled, whole)

def test_undo_restores_previous_native_cleanup_pass(tmp_path):
    import cv2 as cv
    import imagecodecs
    import tifffile

    from StudioBackdrop.app.quick_render import render_revision
    from StudioBackdrop.app.review import reduce
    from StudioBackdrop.tests.test_worker import make_job

    image = gradient()
    image[35:53, 64:79] -= 8500
    job = make_job(tmp_path, image, profile=imagecodecs.cms_profile("adobergb"))
    matte_path = tmp_path / "empty.png"
    cv.imwrite(str(matte_path), np.zeros(image.shape[:2], np.uint8))
    job.update(foreground_mask=str(matte_path), floor_start=.8, backdrop_box=[0, 0, 111, 95])
    initial = render_revision(job, tmp_path / "initial", None)
    state = reduce({}, {"type": "initialize", "jobs": [job]})
    state = reduce(state, {"type": "complete", "result": initial})
    edit = brush([(71, 44)], 17, strength=55)
    results = []
    current = initial
    for name in ("first", "second", "undo"):
        job = state["photos"]["42"]["job"]
        event = ({"type": "undo", "mask_history": True} if name == "undo" else {
            "type": "edit", "mask_change": {"action": "add", "edit": edit},
        })
        state = reduce(state, {**job, **event})
        current = render_revision(state["photos"]["42"]["job"], tmp_path / name, None, current)
        state = reduce(state, {"type": "complete", "result": current})
        results.append(tifffile.imread(current["master"]))
    first, second, undone = results
    assert not np.array_equal(first, second)
    np.testing.assert_array_equal(undone, first)


@pytest.mark.parametrize("kind", ["smooth_background", "remove_background"])
def test_continuous_floor_ramp_has_no_step_at_the_analysis_boundary(kind):
    y, x = np.indices((370, 440))
    boundary = 224 - x // 5
    distance = y - boundary
    ramp = 29000 + 16 * x + 12 * y + 4200 / (1 + np.exp(-distance / 24))
    image = np.repeat(np.rint(ramp)[:, :, None], 3, axis=2).astype(np.uint16)
    floor = np.where(distance >= 0, 65535, 0).astype(np.uint16)
    out = clean(image, np.zeros_like(floor), {"floor": floor},
                brush([(225, 193), (439, 143)], 112, kind))
    step = abs(out[boundary[0, 285:], x[0, 285:], 0].astype(int)
               - out[boundary[0, 285:] - 1, x[0, 285:], 0])
    assert step.max() < 180


def test_shallow_one_sided_donors_cannot_extrapolate_a_bright_corner():
    y, x = np.indices((290, 330))
    # The clean strip rolls off gently at its edge. Its gradient points at
    # the brush, but continues for a far shorter distance than the brush radius.
    intensity = 35300 - np.clip(14 * (y - 204), -600, 900) + 2 * x
    image = np.repeat(intensity[:, :, None], 3, axis=2).astype(np.uint16)
    valid = np.ones(intensity.shape, np.uint16)
    valid[205:, :] = 0
    edit = brush([(0, 0), (170, 0)], 200)
    out = clean(image, np.zeros_like(valid), {"valid": valid}, edit)
    assert out[0, 45, 0] <= 36800
    assert np.array_equal(out[205:], image[205:])


def test_smooth_tapers_into_a_retained_contact_shadow():
    image = gradient((250, 320))
    y, _ = np.indices(image.shape[:2])
    falloff = np.rint(5500 * np.exp(-((y - 150) / 24)**2)).astype(np.uint16)
    image -= falloff[..., None]
    shadow = np.where(y >= 145, 65535, 0).astype(np.uint16)
    out = clean(image, np.zeros_like(shadow), {"shadow": shadow}, brush([(152, 123)], 70))
    delta = out[:, 152, 0].astype(int) - image[:, 152, 0]
    assert np.max(abs(np.diff(delta[139:147]))) < 75
    assert np.array_equal(out[shadow != 0], image[shadow != 0])


def test_background_draft_eraser_preserves_pixels_and_allows_later_repaint():
    image = gradient()
    image[43:54, 33:80] -= 7000
    subject = np.zeros(image.shape[:2], np.uint16)
    edit = brush([(30, 48), (80, 48)], 12, softness=0)
    edit["strokes"].append({"points": [(56, 48)], "radius": 9, "erase": True})
    out = clean(image, subject, {}, edit)
    assert out[48, 40, 0] > image[48, 40, 0]
    assert np.array_equal(out[48, 56], image[48, 56])
    edit["strokes"].append({"points": [(56, 48)], "radius": 6, "softness": 0})
    repainted = clean(image, subject, {}, edit)
    assert repainted[48, 56, 0] > image[48, 56, 0]


def test_overlapping_soft_strokes_feather_the_joint_outline_at_frame_edge():
    from StudioBackdrop.app.cleanup import _paint

    edit = brush([(170, 75), (399, 75)], 68, softness=70)
    edit["strokes"].append(
        {"points": [(290, 161), (399, 161)], "radius": 68, "softness": 70},
    )
    weight = _paint((250, 400), edit)
    assert weight[118, 399] > .96
    assert weight[118, 100] == 0


def test_soft_brush_grazing_frame_preserves_the_geometric_feather():
    from StudioBackdrop.app.cleanup import _paint

    edit = brush([(321, 110)], 85, softness=100)
    cropped = _paint((230, 400), edit)
    full = _paint((230, 460), edit)
    assert 0 < cropped[110, 399] < .04
    np.testing.assert_array_equal(cropped, full[:, :400])
