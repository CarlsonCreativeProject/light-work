import cv2 as cv
import numpy as np

from StudioBackdrop.app.refine_studio import prepare_backdrop, solve


def _hand():
    y, x = np.mgrid[:104, :128]
    sweep = np.stack((124 + .15*x - .12*y, 129 + .15*x - .12*y, 133 + .15*x - .12*y), axis=-1)
    sweep += np.random.default_rng(17).normal(0, 1.1, sweep.shape)
    silhouette = (x >= 37) & (x <= 91) & (y >= 19) & (y <= 84)
    gap = ((x - 61) / 8)**2 + ((y - 40) / 13)**2 <= 1
    cap = (x >= 68) & (x <= 80) & (y >= 13) & (y <= 22)
    fold = (x >= 78) & (x <= 80) & (y >= 27) & (y <= 58)
    rgb = sweep.copy()
    rgb[silhouette & ~gap] = (65, 52, 45)
    rgb[cap] = (222, 214, 205)
    rgb[fold] = (28, 22, 21)
    matte = np.uint16(silhouette) * 65535
    matte[(y >= 19) & (y < 23) & cap] = 0
    return y, x, np.rint(rgb * 257).astype(np.uint16), matte, silhouette, gap, cap, fold


def test_closed_gap_with_no_outline_under_paint():
    y, x, rgb, before, _, gap, _, fold = _hand()
    paint = (x - 62)**2 + (y - 40)**2 <= 17**2
    assert (before[paint] == 65535).all()
    inside = cv.erode(gap.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0

    repaired = solve(before, rgb, paint, radius=17, shift=0)

    assert repaired.dtype == before.dtype
    assert repaired[inside].max() < 32768
    assert repaired[fold].min() >= 32768
    assert np.array_equal(repaired[~paint], before[~paint])


def test_bright_cap_and_dark_fold_with_an_erased_strip():
    y, x, rgb, before, _, _, cap, fold = _hand()
    paint = (x - 73)**2 + (y - 19)**2 <= 18**2
    paint[:, 73:75] = False

    repaired = solve(before, rgb, paint, radius=18, shift=0)

    assert repaired[cap & paint].min() >= 32768
    assert repaired[fold].min() >= 32768
    assert np.array_equal(repaired[~paint], before[~paint])


def test_ambiguous_soft_shadow_leaves_coverage_unchanged():
    y, x, _, _, silhouette, _, _, _ = _hand()
    sweep = 137 + .07*x + .04*y
    # A gradual patch matches the sweep without a photographic boundary.
    gray = sweep + silhouette * 37 * (1 - np.exp(-((x - 60) / 14)**2))
    rgb = np.repeat(np.rint(gray)[..., None], 3, axis=2).astype(np.uint8)
    before = np.uint16(silhouette) * 65535
    paint = (x - 60)**2 + (y - 51)**2 <= 18**2

    assert np.array_equal(solve(before, rgb, paint, radius=18, shift=0), before)


def test_broad_stroke_preserves_a_thin_interior_highlight():
    y, x = np.mgrid[:140, :160]
    silhouette = x >= 45
    before = np.uint16(silhouette) * 65535
    rgb = np.full((140, 160, 3), 140, np.uint8)
    rgb[silhouette] = (79, 66, 59)
    highlight = ((x - 66) / 3)**2 + ((y - 69) / 27)**2 <= 1
    rgb[highlight] = 140
    before[65, 64] = 62440
    paint = (x - 65)**2 + (y - 69)**2 <= 36**2

    for shift in (0, -4, 3):
        repaired = solve(before, rgb, paint, radius=36, shift=shift)
        np.testing.assert_array_equal(repaired[highlight], before[highlight])
        np.testing.assert_array_equal(repaired[~paint], before[~paint])
        if shift < 0:
            assert repaired[69, 45] < 32768
        if shift > 0:
            assert repaired[69, 44] >= 32768


def test_broad_stroke_leaves_a_soft_fold_connected_to_the_exterior_intact():
    y, x = np.mgrid[:150, :160]
    silhouette = x >= 45
    before = np.uint16(silhouette) * 65535
    # A sweep-colored highlight runs inward from the silhouette, then
    # transitions gradually across the body.
    residual = 3 * np.maximum(np.abs(y - 80) - 4, 0) + 4 * np.maximum(x - 70, 0)
    gray = np.where(silhouette, 140 - np.minimum(residual, 40), 140)
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)
    paint = (x - 53)**2 + (y - 80)**2 <= 38**2

    legacy = solve(before, rgb, paint, radius=38, shift=0, protect_interior=False)
    assert np.any(legacy[silhouette & paint] < 32768)
    repaired = solve(before, rgb, paint, radius=38, shift=0)
    np.testing.assert_array_equal(repaired, before)


def test_broad_stroke_can_contract_a_sharp_silhouette():
    y, x = np.mgrid[:150, :160]
    before = np.uint16(x >= 45) * 65535
    silhouette = x >= 55
    rgb = np.full((150, 160, 3), 140, np.uint8)
    rgb[silhouette] = (79, 66, 59)
    paint = (x - 53)**2 + (y - 80)**2 <= 38**2

    repaired = solve(before, rgb, paint, radius=38, shift=0)

    np.testing.assert_array_equal(repaired[80] >= 32768, silhouette[80])
    np.testing.assert_array_equal(solve(repaired, rgb, paint, radius=38, shift=0), repaired)


def test_sharp_open_channel_can_reopen_deep_into_the_existing_selection():
    y, x = np.mgrid[:150, :160]
    before = np.uint16(x >= 45) * 65535
    channel = (x < 76) & (np.abs(y - 80) < 6)
    rgb = np.full((150, 160, 3), 140, np.uint8)
    rgb[(x >= 45) & ~channel] = (79, 66, 59)
    paint = (x - 53)**2 + (y - 80)**2 <= 38**2

    repaired = solve(before, rgb, paint, radius=38, shift=0)

    assert np.all(repaired[80, 45:76] < 32768)
    assert repaired[73, 65] >= 32768
    assert repaired[87, 65] >= 32768
    np.testing.assert_array_equal(solve(repaired, rgb, paint, radius=38, shift=0), repaired)


def test_repeated_repair_preserves_a_narrow_antialiased_boundary():
    y, x, rgb, before, _, _, _, _ = _hand()
    paint = ((x - 62)**2 + (y - 40)**2 <= 17**2) | ((x - 73)**2 + (y - 19)**2 <= 18**2)

    first = solve(before, rgb, paint, radius=18, shift=0)
    second = solve(first, rgb, paint, radius=18, shift=0)

    assert np.any((first > 0) & (first < 65535) & paint)
    assert np.array_equal(first, second)


def test_shift_edge_moves_a_supported_contour_in_source_pixels():
    y, x = np.mgrid[:72, :94]
    before = np.uint16(x >= 45) * 65535
    rgb = np.full((72, 94, 3), 140, np.uint8)
    rgb[x >= 45] = (223, 185, 166)
    paint = (x - 45)**2 + (y - 36)**2 <= 12**2

    grow = solve(before, rgb, paint, radius=12, shift=1)
    shrink = solve(before, rgb, paint, radius=12, shift=-1)

    assert grow[36, 44] >= 32768
    assert shrink[36, 45] < 32768
    assert np.array_equal(grow[~paint], before[~paint])
    assert np.array_equal(shrink[~paint], before[~paint])


def test_clean_outline_does_not_grow_into_a_dark_rim_on_the_sweep():
    y, x = np.mgrid[:72, :94]
    before = np.uint16(x >= 45) * 65535
    rgb = np.full((72, 94, 3), 140, np.uint8)
    rgb[(x >= 42) & (x < 45)] = (119, 117, 115)
    rgb[x >= 45] = (224, 215, 205)
    paint = (x - 45)**2 + (y - 36)**2 <= 12**2

    assert np.array_equal(solve(before, rgb, paint, radius=12, shift=0), before)


def test_wide_filled_opening_can_be_cleared_with_a_center_dab():
    y, x = np.mgrid[:300, :300]
    distance2 = (x - 150)**2 + (y - 150)**2
    silhouette = distance2 <= 100**2
    opening = distance2 <= 32**2
    before = np.uint16(silhouette) * 65535
    rgb = np.full((300, 300, 3), 140, np.uint8)
    rgb[silhouette & ~opening] = (71, 56, 50)
    center = distance2 <= 12**2

    dab = solve(before, rgb, center, radius=12, shift=0)
    swipe = solve(before, rgb, distance2 <= 45**2, radius=45, shift=0)

    assert np.all(dab[center] == 0)
    assert np.array_equal(dab[~center], before[~center])
    assert np.all(swipe[distance2 <= 30**2] < 32768)
    assert np.all(swipe[distance2 <= 28**2] == 0)


def test_wide_missing_strip_rejoins_original_silhouette_without_a_double_edge():
    y, x = np.mgrid[:300, :300]
    before = np.uint16(x >= 178) * 65535
    rgb = np.full((300, 300, 3), 140, np.uint8)
    rgb[x >= 150] = (71, 56, 50)
    paint = (x - 165)**2 + (y - 150)**2 <= 45**2

    repaired = solve(before, rgb, paint, radius=45, shift=0)

    assert np.array_equal(repaired[150] >= 32768, x[150] >= 150)
    assert np.array_equal(solve(repaired, rgb, paint, radius=45, shift=0), repaired)


def test_deep_enclosed_opening_reopens_without_leaving_a_selected_island():
    y, x = np.mgrid[:450, :450]
    distance2 = (x - 225)**2 + (y - 225)**2
    before = np.uint16(distance2 <= 152**2) * 65535
    rgb = np.full((450, 450, 3), 140, np.uint8)
    rgb[(before != 0) & (distance2 > 80**2)] = (71, 56, 50)
    paint = distance2 <= 92**2

    repaired = solve(before, rgb, paint, radius=92, shift=0)

    assert np.all(repaired[distance2 <= 77**2] < 32768)
    assert np.all(repaired[distance2 <= 76**2] == 0)
    assert np.array_equal(solve(repaired, rgb, paint, radius=92, shift=0), repaired)

    # The center tile does not see the photographic rim, so it needs to
    # reach the same conclusion using the shared backdrop plan.
    center = np.s_[205:245, 205:245]
    plan = prepare_backdrop(before, rgb, paint, radius=92)
    tiled = solve(before[center], rgb[center], paint[center], radius=92, shift=0,
                  backdrop=plan, origin=(205, 205))
    assert np.array_equal(tiled, repaired[center])
