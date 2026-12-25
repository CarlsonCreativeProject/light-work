"""Source-driven spline behavior on controlled studio contours."""

from hashlib import sha256

import numpy as np
import pytest
from scipy.special import ndtr

from StudioBackdrop.app.refine import refine_regions
from StudioBackdrop.app.refine_edge import effective_coverage
from StudioBackdrop.app.refine_spline import _wide_click_safe, solve


def _u16(values):
    return np.rint(values * 65535).astype(np.uint16)


def _refine(matte, rgb, points, radius):
    edit = {"kind": "refine_mask", "refine_algorithm": 6,
            "strokes": [{"points": points, "radius": radius}]}
    return refine_regions(matte, rgb, edit)


def _rim_scene():
    y, x = np.indices((130, 155))
    edge = 76.25 + .09 * (y - 65) + .004 * (y - 65)**2
    feather = ndtr((edge - x) / .85)
    inner = ndtr((edge - 4.3 - x) / .85)
    prior = ndtr((edge - 6 * np.maximum(0, 1 - ((y-65)/16)**2) - x) / .85)
    backdrop = .58 + .00035 * (x - 76) - .0005 * (y - 65)
    rgb = (backdrop[..., None] + feather[..., None] * np.array([.032, .029, .024])
           - inner[..., None] * np.array([.24, .19, .13]))
    return x, y, feather, prior, rgb


def test_bright_rim_fits_outer_transition_and_removes_previous_edge():
    _, _, actual, prior, rgb = _rim_scene()
    (patch, local_paint), = effective_coverage(prior.shape, [{"points": [[76, 65]], "radius": 24}])
    paint = np.zeros(prior.shape, dtype=bool)
    paint[patch] = local_paint
    result = _refine(_u16(prior), _u16(rgb), [[76, 65]], 24)
    region = np.s_[53:77, 68:83]
    assert np.mean(abs(result[region] / 65535 - actual[region])) < .17 * np.mean(
        abs(prior[region] - actual[region])
    )
    assert np.all(np.diff(result[61:70, 65:84].astype(float), axis=1) <= 0)
    np.testing.assert_array_equal(result[~paint], _u16(prior)[~paint])


def test_small_nick_uses_the_local_repair():
    _, x = np.indices((130, 155))
    y = np.arange(130)[:, None]
    actual = ndtr((76.25 - x) / .85)
    depth = 1.8 * np.maximum(0, 1 - ((y - 65) / 9)**2)
    prior = ndtr((76.25 - depth - x) / .85)
    rgb = .61 - actual[..., None] * np.array([.18, .24, .28])
    matte = _u16(prior)
    source = _u16(rgb)
    strokes = [{"points": [[76, 65]], "radius": 24}]
    local = refine_regions(matte, source, {"kind": "refine_mask", "refine_algorithm": 5, "strokes": strokes})
    result = _refine(matte, source, [[76, 65]], 24)
    assert result[65, 76] > matte[65, 76]
    np.testing.assert_array_equal(result, local)


@pytest.mark.parametrize("reconnect", [False, True])
def test_rim_spline_bridges_a_short_invisible_section(reconnect):
    x, y, actual, prior, rgb = _rim_scene()
    paint = (x - 76)**2 + (y - 65)**2 <= 24**2
    # In this small span the light matching the sweep hides the rim. The
    # stronger inside edge is visible through it.
    fade = np.exp(-((y-65) / 2.5)**4)
    rgb = rgb - (actual * fade)[..., None] * np.array([.032, .029, .024])
    result = solve(_u16(prior), _u16(rgb), paint, 24, 0, guides=[], reconnect=reconnect)
    assert result[65, 75] > 50000
    assert np.all(result[62:69, 75] > 48000)


def _fingers():
    y, x = np.indices((132, 160))
    left_edge = 73.25 + .025 * (y - 65)
    right_edge = 86.25 + .05 * (y - 65)
    left = ndtr((left_edge - x) / .8)
    right = ndtr((x - right_edge) / .8)
    cut = 4.5 * np.maximum(0, 1 - ((y-65)/15)**2)
    prior = ndtr((left_edge - cut - x) / .8) + ndtr((x - right_edge - cut) / .8)
    rgb = .6 - (left + right)[..., None] * np.array([.18, .23, .25])
    return prior, rgb


def test_click_addresses_both_sides_of_a_gap_but_trace_selects_one_branch():
    prior, rgb = _fingers()
    matte = _u16(prior)
    clicked = _refine(matte, _u16(rgb), [[80, 65]], 24)
    traced = _refine(matte, _u16(rgb), [[73, 50], [73, 65], [74, 80]], 12)
    assert clicked[65, 72] > 55000 and clicked[65, 87] > 46000
    assert traced[65, 72] > 55000
    np.testing.assert_array_equal(traced[:, 80:], matte[:, 80:])
    assert clicked[65, 80] == 0


@pytest.mark.parametrize("reconnect", [False, True])
def test_erased_strip_rejects_the_joined_correction(reconnect):
    x, y, _, prior, rgb = _rim_scene()
    paint = ((x - 76)**2 + (y - 65)**2 <= 24**2) & ~((x == 73) & (abs(y-65) < 6))
    matte = _u16(prior)
    def unexpected_fallback(_):
        raise AssertionError("A local fallback must not bypass the swept paint check")

    result = solve(matte, _u16(rgb), paint, 24, 0, guides=[], fallback=unexpected_fallback,
                   reconnect=reconnect)
    np.testing.assert_array_equal(result, matte)


def test_local_fallback_for_overlapping_trace_only_repairs_the_selected_side():
    prior, rgb = _fingers()
    matte = _u16(prior)
    y, x = np.indices(prior.shape)
    paint = (abs(x - 73) < 22) & (abs(y - 65) < 23)
    route = np.column_stack((np.full(29, 73), np.arange(51, 80)))
    # Explicitly simulate a local candidate that touches every pixel it receives.
    def fill(local):
        return np.where(local, np.uint16(65535), matte)

    result = solve(matte, _u16(rgb), paint, 22, 0, guides=[(route, 22, 0, 22)], fallback=fill)
    assert result[65, 72] == 65535
    np.testing.assert_array_equal(result[:, 84:], matte[:, 84:])
    np.testing.assert_array_equal(result[~paint], matte[~paint])


def test_opacity_repair_requires_continuous_solid_color():
    y, x = np.indices((80, 125))
    fill = (x - 42)**2 + (y - 40)**2 <= 7**2
    real_opening = (x - 80)**2 + (y - 40)**2 <= 7**2
    opacity = np.ones(x.shape)
    opacity[fill] = .37
    opacity[real_opening] = 0
    rgb = np.broadcast_to((.35 + .0003*x + .0002*y)[..., None], (*x.shape, 3)).copy()
    rgb[real_opening] = .76
    paint = ((x - 42)**2 + (y - 40)**2 <= 14**2) | ((x - 80)**2 + (y - 40)**2 <= 14**2)
    result = solve(_u16(opacity), _u16(rgb), paint, 14, 0, guides=[])
    assert np.all(result[fill] == 65535)
    assert np.all(result[real_opening] == 0)


def test_shift_offsets_the_middle_with_unchanged_joins():
    x, y, _, prior, rgb = _rim_scene()
    paint = (x - 76)**2 + (y - 65)**2 <= 24**2
    matte = _u16(prior)
    unshifted = solve(matte, _u16(rgb), paint, 24, 0, guides=[])
    expanded = solve(matte, _u16(rgb), paint, 24, 2, guides=[])
    contracted = solve(matte, _u16(rgb), paint, 24, -2, guides=[])
    assert expanded[65, 76] > unshifted[65, 76] > contracted[65, 76]
    assert abs(int(expanded[42, 76]) - int(contracted[42, 76])) < .2 * 65535
    np.testing.assert_array_equal(expanded[~paint], matte[~paint])


@pytest.mark.parametrize("reconnect", [False, True])
def test_source_without_an_edge_leaves_the_displaced_matte_unchanged(reconnect):
    x, y, _, prior, _ = _rim_scene()
    plane = .58 + .00035 * (x - 76) - .0005 * (y - 65)
    rgb = np.repeat(plane[..., None], 3, axis=-1)
    matte = _u16(prior)
    paint = (x - 76)**2 + (y - 65)**2 <= 24**2
    result = solve(matte, _u16(rgb), paint, 24, 0, guides=[], reconnect=reconnect)
    np.testing.assert_array_equal(result, matte)


def test_wide_click_preserves_separate_banks_and_the_photographed_gap():
    y, x = np.indices((190, 220))
    paint = (x - 110)**2 + (y - 95)**2 <= 64**2
    left = x <= 100
    right = x >= 113
    actual = left | right
    source = np.broadcast_to(np.where(actual, .28, .74)[..., None], (*actual.shape, 3)).astype(np.float32)
    alpha = actual.astype(np.float32)
    bridged = alpha.copy()
    bridged[paint & (abs(y - 95) < 6) & ~actual] = 1
    assert not _wide_click_safe(bridged, alpha, source, paint)

    # The plane also rejects stopping inside the photographed sweep
    # while the two banks remain separate at half coverage.
    spilled = alpha.copy()
    spilled[paint & (abs(y - 95) < 6) & (x > 100) & (x < 108)] = 1
    assert not _wide_click_safe(spilled, alpha, source, paint)

    # A correction on actual material beside that opening is still eligible.
    missed = alpha.copy()
    missed[90:101, 96:101] = 0
    assert _wide_click_safe(alpha, missed, source, paint)

    joined = alpha.copy()
    joined[85:88, 100] = 0
    assert _wide_click_safe(joined, missed, source, paint)
    joined[78:88, 100] = 0
    assert not _wide_click_safe(joined, missed, source, paint)


def test_reconnect_repairs_small_separated_notches_and_preserves_good_edge():
    y, x = np.indices((130, 155))
    actual = ndtr((76.25 - x) / .85)
    missing = 1.7 * np.maximum(0, 1 - ((y-46) / 6)**2)
    excess = 1.45 * np.maximum(0, 1 - ((y-84) / 5)**2)
    matte = _u16(ndtr((76.25 - missing + excess - x) / .85))
    plane = .54 + .00045 * (x-76) + .00035 * (y-65)
    source = _u16(plane[..., None] + actual[..., None] * np.array([.097, .047, .019]))
    paint = (x - 76)**2 + np.maximum(abs(y-65) - 23, 0)**2 <= 20**2
    route = np.column_stack((np.full(47, 76), np.arange(42, 89)))
    result = solve(matte, source, paint, 20, 0, guides=[(route, 20, 0, 20)],
                   fallback=lambda _: matte, reconnect=True)
    for row in (46, 84):
        region = np.s_[row-3:row+4, 71:81]
        target = _u16(actual)[region].astype(float)
        error = np.mean(abs(result[region] - target))
        assert error < .35 * np.mean(abs(matte[region] - target))
    np.testing.assert_array_equal(result[54:77], matte[54:77])
    np.testing.assert_array_equal(result[~paint], matte[~paint])
    repeated = solve(result, source, paint, 20, 0, guides=[(route, 20, 0, 20)],
                     fallback=lambda _: result, reconnect=True)
    np.testing.assert_array_equal(result, repeated)


def test_reconnect_trace_leaves_opposite_branch_unchanged():
    prior, rgb = _fingers()
    matte = _u16(prior)
    y, x = np.indices(prior.shape)
    paint = (x - 73)**2 + np.maximum(abs(y-65) - 15, 0)**2 <= 19**2
    route = np.column_stack((np.full(31, 73), np.arange(50, 81)))
    result = solve(matte, _u16(rgb), paint, 19, 0, guides=[(route, 19, 0, 19)], reconnect=True)
    assert result[65, 72] > 55000
    np.testing.assert_array_equal(result[:, 80:], matte[:, 80:])


def test_reconnect_finds_a_deep_cut_on_one_41_pixel_trace():
    y, x = np.indices((168, 170))
    edge = 84.4 + .23 * (y-84) + .0008 * (y-84)**2
    actual = ndtr((edge-x) / .85)
    depth = np.interp(y[:, 0], [0, 48, 65, 100, 118, 167], [0, 0, 17.5, 17.5, 0, 0])[:, None]
    matte = _u16(ndtr((edge-x-depth) / .85))
    plane = .53 + .00035 * (x-84)
    source = _u16(plane[..., None] + actual[..., None] * (
        np.array([.11, .063, .033]) + ((y-84) * .001)[..., None]
    ))
    route = [[float(edge[row, 0]-8), row] for row in range(47, 120, 5)]
    strokes = [{"points": route, "radius": 20.5}]
    edit = {"kind": "refine_mask", "refine_algorithm": 7, "strokes": strokes}
    result = refine_regions(matte, source, edit)
    target = _u16(actual).astype(float)
    assert sha256(result.astype("<u2").tobytes()).hexdigest() == (
        "d729c957afc6f306bfce9e03b65e0ca6d0f80decac4cbf0d62be656534ec02a6"
    )
    initial_error = np.sum(abs(matte-target))
    assert np.sum(abs(result-target)) < .035 * initial_error
    (box, coverage), = effective_coverage(matte.shape, strokes)
    authorized = np.zeros_like(matte, dtype=bool)
    authorized[box] = coverage
    np.testing.assert_array_equal(result[~authorized], matte[~authorized])
