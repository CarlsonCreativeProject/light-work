import cv2 as cv
import numpy as np

from StudioBackdrop.app.composition import Frame


def test_short_expansion_does_not_amplify_grain_into_streaks():
    height, width = 950, 500
    y, x = np.mgrid[:height, :width]
    rng = np.random.default_rng(28)
    grain = cv.GaussianBlur(rng.standard_normal((height, width, 3), dtype=np.float32), (0, 0), 1)
    grain /= grain.std(axis=(0, 1))
    rgb = (np.array([10000, 7800, 6000]) + .4*y[..., None] + 1.2*x[..., None]
           + grain * [900, 324, 324]).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)

    def streaks(strip):
        profile = strip.astype(np.float32).mean(axis=1)[:, None, :]
        residual = profile - cv.GaussianBlur(profile, (1, 0), 1, sigmaY=15)
        return residual.std(axis=(0, 1))

    for photo in (rgb, rgb[:, ::-1]):
        frame = Frame.from_settings({"right": 45}, photo.shape)
        result = frame.render(photo, matte)
        np.testing.assert_array_equal(result[:, :width], photo)
        source, margin = photo[:, -45:], result[:, width:]
        assert np.all(streaks(margin) < 1.35 * streaks(source))
        assert .85 < margin[..., 0].std() / source[..., 0].std() < 1.20


def test_expansion_does_not_turn_small_edge_nicks_into_lines():
    y, x = np.indices((380, 340))
    rng = np.random.default_rng(77)
    nicks = (x >= 336) & (abs(y - 160) <= 1)
    pixels = 21000 + rng.normal(0, 300, nicks.shape) - 4200 * nicks
    rgb = np.repeat(pixels[..., None], 3, axis=2).astype(np.uint16)
    chromatic_mark = (x >= 336) & (abs(y - 250) <= 3)
    rgb[chromatic_mark, 0] -= 3600
    matte = np.zeros(rgb.shape[:2], np.uint16)

    frame = Frame.from_settings({"right": 55}, rgb.shape)
    result = frame.render(rgb, matte)
    np.testing.assert_array_equal(result[:, :340], rgb)
    margin = result[:, 348:, 0]
    assert abs(margin[159:162].mean() - margin[150:157].mean()) < 450
    assert abs(margin[247:254].mean() - margin[239:246].mean()) < 450


def test_expansion_continues_both_edges_of_a_floor_shadow():
    height, width = 380, 340
    y, x = np.mgrid[:height, :width]
    leading = 170 + .14*(x - width + 1)
    trailing = 211 + .075*(x - width + 1)
    shadow = 10000 * (y >= leading) - 12500 * (y >= trailing)
    grain = np.random.default_rng(73).normal(0, 300, y.shape)
    rgb = np.repeat((27000 + grain - shadow)[..., None], 3, axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)

    frame = Frame.from_settings({"right": 100}, rgb.shape)
    result = frame.render(rgb, matte)
    np.testing.assert_array_equal(result[:, :width], rgb)
    for distance in (15, 50, 90):
        column = result[:, width + distance - 1, 0].astype(np.float32)
        gradient = np.diff(cv.GaussianBlur(column[:, None], (1, 0), 1, sigmaY=1)[:, 0])
        assert abs(gradient.argmin() - (170 + .14*distance)) <= 2
        assert abs(gradient.argmax() - (211 + .075*distance)) <= 2


def test_dark_gradient_does_not_clip_to_a_flat_black_margin():
    height, width = 160, 320
    y, x = np.mgrid[:height, :width]
    rgb = np.stack([9900 - 29*x + 1.5*y + shift for shift in (0, 250, 480)], axis=2)
    rgb = rgb.astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"right": 600}, rgb.shape)

    result = frame.render(rgb, matte)
    np.testing.assert_array_equal(result[:, :width], rgb)
    margin = result[:, width:].astype(np.float32)
    assert np.all(margin[:, :10, 0].mean(axis=0)[:-1] > margin[:, :10, 0].mean(axis=0)[1:])
    assert 10 < margin[:, -120:, 0].mean() < margin[:, 70:100, 0].mean() < 500
    assert np.count_nonzero(margin == 0) == 0


def _directional_texture(height, width):
    rng = np.random.default_rng(875)
    # A fibrous texture whose strands cross the right frame edge obliquely.
    grain = rng.standard_normal((height, width), dtype=np.float32)
    grain = cv.GaussianBlur(grain, (0, 0), sigmaX=7, sigmaY=1)
    y, x = np.mgrid[:height, :width].astype(np.float32)
    grain = cv.remap(grain, x, y - .52*x, cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP)
    pixels = 23000 + 1750 * grain / grain.std()
    return np.repeat(pixels[..., None], 3, axis=2).astype(np.uint16)


def _direction_strength(patch):
    patch = patch.astype(np.float32)
    dt = cv.Sobel(patch, cv.CV_32F, 0, 1)
    dn = cv.Sobel(patch, cv.CV_32F, 1, 0)
    return np.mean(dt * dn) / np.sqrt(np.mean(dt**2) * np.mean(dn**2))


def test_directional_grain_does_not_reverse_in_wide_expansion():
    rgb = _directional_texture(540, 220)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"right": 570}, rgb.shape)

    result = frame.render(rgb, matte)
    np.testing.assert_array_equal(result[:, :220], rgb)
    source = rgb[105:425, 120:220, 0]
    margin = result[105:425, 270:, 0]
    assert _direction_strength(source) < -.65
    assert _direction_strength(margin) < -.55
    assert .72 < margin.std() / source.std() < 1.25
    correlation = np.corrcoef(margin[:, :-128].ravel(), margin[:, 128:].ravel())[0, 1]
    assert abs(correlation) < .25


def test_oblique_shadow_preserves_direction_past_the_edge():
    height, width = 340, 300
    y, x = np.mgrid[:height, :width]
    shadow = 6200 * np.exp(-.5 * ((y - 115 - .46*(x - width + 1)) / 15)**2)
    rgb = np.repeat((19800 + 1.8*y - shadow)[..., None], 3, axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"right": 220}, rgb.shape)

    output = frame.render(rgb, matte)
    np.testing.assert_array_equal(output[:, :width], rgb)
    for distance in (35, 80, 135):
        expected_row = 115 + .46 * distance
        profile = output[:, width + distance - 1, 0]
        assert abs(profile.argmin() - expected_row) < 9
        assert profile.min() < 17900


def test_mottled_paper_preserves_texture_beyond_the_first_strip():
    rng = np.random.default_rng(40)
    fine = rng.standard_normal((560, 350), dtype=np.float32)
    mottling = cv.GaussianBlur(fine, (0, 0), 6)
    rgb = np.repeat((30300 + 1300*mottling/mottling.std() + 100*fine)[..., None], 3, axis=2)
    rgb = rgb.astype(np.uint16)
    frame = Frame.from_settings({"right": 500}, rgb.shape)
    output = frame.render(rgb, np.zeros(rgb.shape[:2], dtype=np.uint16))

    def mottling_rms(patch):
        patch = patch.astype(np.float32)
        return (cv.GaussianBlur(patch, (0, 0), 1.5) - cv.GaussianBlur(patch, (0, 0), 15)).std()

    assert .72 < mottling_rms(output[60:-60, 450:, 0]) / mottling_rms(rgb[60:-60, -95:, 0]) < 1.30


def test_shadow_detection_ignores_pixels_under_a_cut_subject():
    height, width = 340, 300
    y, x = np.mgrid[:height, :width]
    shadow = 6500 * np.exp(-.5 * ((y - 115 - .46*(x - width + 1)) / 15)**2)
    rgb = np.repeat((19800 + 1.8*y - shadow)[..., None], 3, axis=2).astype(np.uint16)
    subject = (y - 99)**2 + (x - 301)**2 < 26**2
    matte = subject.astype(np.uint16) * 65535
    alternate = rgb.copy()
    alternate[subject] = (60000, 2500, 13000)
    frame = Frame.from_settings({"right": 160}, rgb.shape)
    first = frame.render(rgb, matte)
    second = frame.render(alternate, matte)
    np.testing.assert_array_equal(first[:, width:], second[:, width:])
    np.testing.assert_array_equal(second[:, :width], alternate)


def test_woven_expansion_keeps_thread_phase_and_broad_fold_modulation():
    height, width, margin = 224, 420, 300
    y, x = np.mgrid[:height, :width+margin]
    warp = 950 * np.cos(1.37 * (x + .18*y + .0006*(y-70)**2))
    weft = 390 * np.cos(1.94*y + .14*x)
    fold = 1670 * np.cos(.027*x - .006*y)
    truth = 26000 + warp + weft + fold
    rgb = np.repeat(truth[:, :width, None], 3, axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"right": margin}, rgb.shape)
    output = frame.render(rgb, matte)

    expected = truth[24:-24, width+30:]
    margin_pixels = output[24:-24, width+30:, 0]
    correlation = np.corrcoef(expected.ravel(), margin_pixels.ravel())[0, 1]
    assert correlation > .83
    assert .78 < margin_pixels.std() / expected.std() < 1.25


def test_dark_cast_shadow_does_not_leave_a_shelf_at_the_corner():
    height, width = 420, 555
    y, x = np.mgrid[:height, :width]
    ambient = 4500 + 11*(width-1-x) + 18*y
    shade = 4400 * np.exp(-.5*((y - 26 - .45*x)/19)**2)
    lighting = ambient - shade
    rgb = np.stack((lighting, .91*lighting, .82*lighting), axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"top": 150, "right": 200}, rgb.shape)
    output = frame.render(rgb, matte).astype(np.float32)

    upper_seam = output[150, :140] - output[149, :140]
    assert np.percentile(np.abs(upper_seam), 95) < 125
    # The footprint moves with the oblique shadow. It cannot leave a
    # second dark band at the original row as it passes into the margin.
    column = output[400:530, width+120, 0] - 18*np.arange(130)
    center = int(26 + .45*(width+120) + 150) - 400
    assert abs(column.argmin() - center) < 12
    assert column[20] - column[center] > 2000
    distance = 185
    center = int(26 + .45*(width+distance) + 150)
    far = output[:, width+distance, 0]
    far_ambient = (far[center-50] + far[center+50]) / 2
    assert far_ambient - far[center] > 3300


def test_corner_extension_has_no_dependency_on_blocked_pixels():
    source = _directional_texture(410, 340)
    yy, xx = np.ogrid[:source.shape[0], :source.shape[1]]
    coverage = (((yy-25)/45)**2 + ((xx-320)/50)**2 < 1)
    changed = source.copy()
    changed[coverage] = [65535, 3325, 8400]
    matte = coverage.astype(np.uint16) * 65535
    frame = Frame.from_settings({"top": 135, "right": 160, "angle": 8}, source.shape)

    first = frame.render(source, matte)
    second = frame.render(changed, matte)
    inside = frame._warp(np.full(source.shape[:2], 255, dtype=np.uint8)) > 0
    assert np.any(first[inside] != second[inside])
    np.testing.assert_array_equal(first[~inside], second[~inside])


def test_dark_corner_retains_near_black_tonal_detail_in_both_margins():
    height, width = 380, 465
    y, x = np.mgrid[:height, :width]
    ambient = 2350 + 14*(width-1-x) + 19*y
    rgb = np.stack((ambient, .92*ambient, .84*ambient), axis=2).astype(np.uint16)
    matte = np.zeros(rgb.shape[:2], np.uint16)
    frame = Frame.from_settings({"top": 165, "right": 310}, rgb.shape)

    output = frame.render(rgb, matte)
    np.testing.assert_array_equal(output[165:, :width], rgb)
    corner = output[:105, -220:]
    assert not np.any(corner == 0)
    assert corner[..., 0].std() > 12
    assert np.percentile(corner[..., 0], 75) < 420


def test_expand_keeps_a_floor_joint_across_multiple_texture_blocks():
    y, x = np.indices((380, 340))
    grain = np.random.default_rng(7).normal(0, 470, y.shape)
    for slope in (0, .145):
        distance = y - 170 - slope * (x - 339)
        value = 21000 + grain + 4400*(distance > 0) - 9500*((distance <= 0) & (distance > -3))
        rgb = np.repeat(value[..., None], 3, axis=2).astype(np.uint16)
        matte = np.zeros_like(y, dtype=np.uint16)
        for width in (32, 145):
            frame = Frame.from_settings({"right": width}, rgb.shape)
            rendered = frame.render(rgb, matte)
            np.testing.assert_array_equal(rendered[:, :340], rgb)
            for step in range(4, width, 12):
                bottom = 170 + slope*(step+1)
                darkest = rendered[:, 340+step, 1].argmin()
                assert abs(darkest - (bottom-1)) <= 2
    legacy = Frame.from_job({"frame_settings": {"right": 145}}, rgb.shape)
    assert legacy.extension_version == 1 and Frame.from_record(legacy.record) == legacy
    assert Frame.from_record(frame.record).extension_version == 4


def test_wide_expansion_retains_broad_matte_texture_and_a_continuous_join():
    height, width, margin = 720, 430, 540
    rng = np.random.default_rng(712)
    fine = rng.standard_normal((height, width), dtype=np.float32)
    broad = cv.GaussianBlur(fine, (0, 0), 20)
    y, x = np.ogrid[:height, :width]
    light = 17000 + .75*y - 1.5*x
    pixels = light + 420 * broad / broad.std() + 170 * fine
    photo = np.stack((pixels, .91*pixels, .82*pixels), axis=-1).astype(np.uint16)
    frame = Frame.from_settings({"right": margin}, photo.shape)
    rendered = frame.render(photo, np.zeros(photo.shape[:2], dtype=np.uint16))
    np.testing.assert_array_equal(rendered[:, :width], photo)

    smooth = cv.GaussianBlur(rendered[..., 0].astype(np.float32), (0, 0), 10)
    source = smooth[85:-85, width-190:width-35]
    fill = smooth[85:-85, width+95:width+margin-35]
    # Compare local horizontal changes to the original paper. A row profile
    # stretched into the margin loses almost all of its two-dimensional relief.
    contrast = lambda patch: np.diff(patch, n=2, axis=1).std()
    assert .65 < contrast(fill) / contrast(source) < 1.5
    far_left, far_right = fill[:, :145], fill[:, -145:]
    far_left = np.diff(far_left, n=2, axis=1)
    far_right = np.diff(far_right, n=2, axis=1)
    assert abs(np.corrcoef(far_left.ravel(), far_right.ravel())[0, 1]) < .35

    local = rendered[85:-85, width-24:width+24, 0].astype(np.float32)
    join = cv.GaussianBlur(local, (1, 0), 1, sigmaY=12)
    jumps = np.diff(join, axis=1).std(axis=0)
    assert jumps[23] < 2.0 * np.median(jumps[:20])


def test_wide_expansion_does_not_extend_a_local_edge_shadow_as_a_band():
    y, x = np.ogrid[:800, :420]
    along_edge = .25 * (1 + np.tanh((y-255)/15)) * (1 + np.tanh((535-y)/15))
    shadow = 6200 * along_edge * np.exp((x - 419) / 1.2)
    grain = np.random.default_rng(942).normal(0, 132, shadow.shape)
    photo = np.repeat((40000 + .55*y - shadow + grain)[..., None], 3, axis=2).astype(np.uint16)
    frame = Frame.from_settings({"right": 530}, photo.shape)
    rendered = frame.render(photo, np.zeros(photo.shape[:2], dtype=np.uint16))
    np.testing.assert_array_equal(rendered[:, :420], photo)

    fill = rendered[:, 420:, 0].astype(np.float32) - .55*y
    near = fill[310:455, :5].mean() - fill[135:235, :5].mean()
    far = fill[310:455, 200:].mean() - fill[135:235, 200:].mean()
    assert near < -1200
    assert abs(far) < 500
