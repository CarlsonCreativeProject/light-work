import cv2 as cv
import numpy as np

from studio_backdrop.cleanup_fabric import extend


def _canvas():
    height, width = 360, 410
    y, x = np.indices((height, width), dtype="f")
    rng = np.random.default_rng(174)
    paint = cv.GaussianBlur(rng.standard_normal(y.shape).astype("f"), (0, 0), 5)
    paint *= 0.012 / paint.std()
    light = (0.088 + y * 0.00003 - x * 0.000035 + 0.046 * (y >= 284)).astype("f")
    photo = np.broadcast_to((light + paint)[..., None], (*y.shape, 3)).copy()
    outside = x >= 348 + y * 0.035
    valid = (x < 344 + y * 0.035) & ~outside
    photo[outside] = 0.58
    baseline = np.broadcast_to(light[..., None], photo.shape).copy()
    return photo, valid, outside, baseline


def test_canvas_continues_wall_and_floor_without_overwriting_source():
    photo, valid, outside, light = _canvas()
    result = extend(photo, valid, outside, light)
    np.testing.assert_array_equal(result[~outside], photo[~outside])
    seam = np.argmax(outside, axis=1)
    rows = np.arange(seam.size)
    jump = abs(result[rows, seam, 0] - photo[rows, seam - 1, 0])
    assert np.median(jump) < 0.012
    far_side = result[:, 371:405, 0].mean(axis=1)
    assert far_side[284] - far_side[283] > 0.034
    assert far_side[301:339].mean() - far_side[240:278].mean() > 0.035
    original_span = photo[288:330, 263:300, 0].std()
    assert (
        0.40 * original_span < result[288:330, 373:405, 0].std() < 1.65 * original_span
    )


def test_canvas_uses_displaced_texture_and_ignores_occlusions():
    photo, valid, outside, light = _canvas()
    photo[144:209, 290:343] = (0.76, 0.05, 0.76)
    valid[142:211, 288:345] = False
    result = extend(photo, valid, outside, light)
    patch = result[144:209, 372:, 0]
    assert 0.005 < patch.std() < 0.023
    assert patch.max() < 0.16
    original = photo[16:118, 273:305, 0]
    extended = result[16:118, 370:402, 0]
    assert abs(np.corrcoef(original.ravel(), extended.ravel())[0, 1]) < 0.65


def test_canvas_uses_light_when_no_donor_is_available():
    photo, valid, outside, light = _canvas()
    valid[:] = False
    result = extend(photo, valid, outside, light)
    np.testing.assert_array_equal(result[outside], light[outside])
    np.testing.assert_array_equal(result[~outside], photo[~outside])


def test_canvas_leaves_native_grain_to_the_render_stage():
    photo, valid, outside, light = _canvas()
    rng = np.random.default_rng(96)
    noise = rng.normal(0, 0.009, photo.shape[:2]).astype("f")
    noisy = photo + noise[..., None]
    clean_fill = extend(photo, valid, outside, light)
    noisy_fill = extend(noisy, valid, outside, light)
    grain_transfer = noisy_fill[70:180, 375:, 0] - clean_fill[70:180, 375:, 0]
    assert grain_transfer.std() < 0.48 * noise.std()


def test_canvas_softens_extruded_rows_and_supplies_material_inside_overlap():
    photo, valid, outside, light = _canvas()
    row_strip = 0.018 * np.sin(np.arange(photo.shape[0]) * 2 * np.pi / 6)
    y, x = np.indices(valid.shape)
    collar = valid & (x > 314)
    photo[collar] += row_strip[y[collar], None].astype("f")
    result = extend(photo, valid, outside, light, overlap=25)
    inset = cv.distanceTransform((~outside).astype("uint8"), cv.DIST_L2, 5)
    np.testing.assert_array_equal(result[inset > 25], photo[inset > 25])
    assert np.max(abs((result - photo)[(inset > 2) & (inset < 18)])) > 0.007
    spread = result[20:260, 370:, 0].mean(axis=1)
    streak_amplitude = abs(np.dot(spread - spread.mean(), row_strip[20:260]))
    assert streak_amplitude < 0.28 * np.dot(row_strip[20:260], row_strip[20:260])


def test_cast_contact_line_survives_extension_only_where_measured():
    photo, valid, outside, light = _canvas()
    photo[282:284, valid[283]] *= 0.09
    result = extend(photo, valid, outside, light, overlap=25)
    assert result[282:284, 372:, 0].mean() < 0.35 * result[276:280, 372:, 0].mean()
    assert result[285:290, 372:, 0].mean() > result[276:280, 372:, 0].mean()
    clean, valid, outside, light = _canvas()
    extended = extend(clean, valid, outside, light)
    assert extended[282:284, 372:, 0].mean() > 0.75 * extended[276:280, 372:, 0].mean()
