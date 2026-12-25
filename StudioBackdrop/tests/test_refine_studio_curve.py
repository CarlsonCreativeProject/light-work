"""Optical contour repairs through the public native brush entry point."""

import numpy as np
from scipy.special import ndtr

from StudioBackdrop.app.refine import refine_regions
from StudioBackdrop.app.refine_edge import effective_coverage


def _u16(value):
    return np.rint(np.clip(value, 0, 1) * 65535).astype(np.uint16)


def _edit(*strokes):
    return {"kind": "refine_mask", "refine_algorithm": 5, "edge_method": "studio_curve_only",
            "strokes": list(strokes)}


def test_click_repairs_shallow_arc_without_leaving_previous_transition():
    y, x = np.indices((132, 160))
    image_edge = 81.2 + .08 * (y - 65) + .005 * (y - 65)**2
    prior_edge = image_edge - 5 * np.maximum(0, 1 - ((y - 65) / 15)**2)
    actual = ndtr((image_edge - x) / 1.05)
    prior = _u16(ndtr((prior_edge - x) / 1.05))
    backdrop = .63 + .0004 * (x - 80) - .0007 * (y - 65)
    image = _u16(backdrop[..., None] - actual[..., None] * np.array([.06, .09, .15]))
    click = {"points": [[81, 65]], "radius": 24}
    result = refine_regions(prior, image, _edit(click))
    center = np.s_[52:79, 72:88]
    initial_error = np.mean(abs(prior[center] / 65535 - actual[center]))
    assert np.mean(abs(result[center] / 65535 - actual[center])) < initial_error * .25
    assert np.all(np.diff(result[62, 72:89].astype(float)) <= 0)
    (region, paint), = effective_coverage(prior.shape, [click])
    unchanged = np.ones_like(prior, bool)
    unchanged[region] = ~paint
    np.testing.assert_array_equal(result[unchanged], prior[unchanged])


def test_enclosed_solid_opacity_is_repaired_and_real_hole_is_preserved():
    y, x = np.indices((130, 160))
    fabric = .32 + .0004*x + .0003*y
    rgb = np.repeat(fabric[..., None], 3, axis=-1)
    prior = np.ones(x.shape)
    false_hole = (x - 48)**2 + (y - 60)**2 <= 7**2
    real_hole = (x - 107)**2 + (y - 58)**2 <= 7**2
    prior[false_hole] = .34
    prior[real_hole] = 0.
    rgb[real_hole] = .76
    first = {"points": [[48, 60]], "radius": 15}
    second = {"points": [[107, 58]], "radius": 15}
    repaired = refine_regions(_u16(prior), _u16(rgb), _edit(first, second))
    np.testing.assert_array_equal(repaired[false_hole], 65535)
    np.testing.assert_array_equal(repaired[real_hole], 0)


def test_click_clears_a_solid_fringe_even_when_the_half_coverage_edge_is_correct():
    y, x = np.indices((132, 160))
    distance = 80.25 + (y - 65) * .15 - x
    actual = ndtr(distance / 1.05)
    prior = actual.copy()
    fringe = (abs(y - 65) < 12) & (distance > 3.8) & (distance < 9)
    prior[fringe] = .72
    image = _u16(.66 - actual[..., None] * np.array([.14, .20, .24]))
    result = refine_regions(_u16(prior), image, _edit({"points": [[80, 65]], "radius": 24}))
    assert np.percentile(result[fringe] / 65535, 10) > .96
    np.testing.assert_allclose(result[65, 78:84] / 65535, actual[65, 78:84], atol=.06)


def test_first_drag_survives_reverse_direction_fill_and_an_erased_strip():
    y, x = np.indices((132, 160))
    edge = 81.4 + .12*(y-65)
    real = ndtr((edge-x)/.94)
    displacement = 5*np.maximum(0, 1-((y-65)/17)**2)
    prior = _u16(ndtr((edge-displacement-x)/.94))
    # A dark clothing seam runs parallel to and inside the real silhouette.
    source = _u16(.7 - real[..., None]*np.array([.1, .13, .17])
                  - .11 * (real * np.exp(-((x-edge+14)/2)**2))[..., None])
    guide = {"points": [[79, 48], [81, 65], [83, 83]], "radius": 9}
    filling = {"points": [[74, 57], [74, 72], [77, 83]], "radius": 11}
    erasing = {"points": [[81, 66]], "radius": 2, "erase": True}
    first = refine_regions(prior, source, _edit(guide, filling, erasing))
    second = refine_regions(prior, source, _edit({**guide, "points": guide["points"][::-1]}, filling, erasing))
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[66, 79:84], prior[66, 79:84])
    assert np.mean(abs(first[54:61, 73:86] / 65535 - real[54:61, 73:86])) < .04


def test_dark_inner_crease_stays_opaque_beside_a_real_sweep_colored_hole():
    y, x = np.indices((132, 160))
    foreground = x < 84
    prior = foreground.astype(float)
    backdrop = .68 + .0003*y
    source = np.repeat(np.where(foreground, .43, backdrop)[..., None], 3, axis=-1)
    crease = ((x-77)/4)**2 + ((y-60)/7)**2 < 1
    opening = ((x-75)/4)**2 + ((y-85)/6)**2 < 1
    source[crease] = [.31, .29, .30]
    backdrop_rgb = np.repeat(backdrop[..., None], 3, axis=-1)
    source[opening] = backdrop_rgb[opening]
    prior[crease] = .26
    prior[opening] = .04
    result = refine_regions(_u16(prior), _u16(source), _edit({"points": [[82, 73]], "radius": 26}))
    np.testing.assert_array_equal(result[crease], 65535)
    np.testing.assert_array_equal(result[opening], _u16(prior[opening]))


def test_missing_tip_with_distinct_colors_in_highlight_and_palm():
    y, x = np.indices((126, 150))
    palm = ((x-96)/36)**2 + ((y-61)/26)**2 < 1
    finger = (x>=43) & (x<=88) & (abs(y-57)<=8)
    subject = palm | finger
    omitted = finger & (x>=47) & (x<=73) & ~((x>=68) & palm)
    prior = subject & ~omitted
    source = np.full((126, 150, 3), .63)
    source[subject] = [.33, .23, .20]
    source[subject & (x>86)] = [.75, .57, .48]
    shadow = ~subject & (y>=75) & (y<=82) & (x>=42) & (x<=49)
    source[shadow] = .53
    result = refine_regions(_u16(prior), _u16(source), _edit({"points": [[60, 57]], "radius": 40}))
    assert np.mean(result[omitted] >= 32768) > .88
    np.testing.assert_array_equal(result[shadow], 0)


def test_extends_a_real_tapered_opening_without_cutting_either_bank():
    y, x = np.indices((144, 160))
    gap = np.maximum(0, 13 - .26*(y-35))
    opening = abs(x-80) < gap
    prior_opening = (y < 67) & opening
    coverage = np.float64(~prior_opening)
    backdrop = .64 + .0004*y
    source = np.where(opening[..., None], backdrop[..., None], np.array([.54, .35, .29]))
    result = refine_regions(_u16(coverage), _u16(source), _edit({"points": [[80, 76]], "radius": 20}))
    assert result[74, 80] < 5000
    assert result[78, 76] > 60000
    assert result[78, 84] > 60000


def test_lifts_a_short_skin_notch_on_the_inside_of_a_soft_outer_edge():
    y, x = np.indices((132, 160))
    truth = ndtr((81.2 + .045*(y-65) - x)/1.2)
    alpha = truth.copy()
    hole = np.exp(-(((y-66)/7)**2 + ((x-76)/2)**2))
    alpha *= 1 - .7 * hole
    rgb = .64 - truth[..., None] * np.array([.12, .24, .27])
    result = refine_regions(_u16(alpha), _u16(rgb), _edit({"points": [[80, 66]], "radius": 23}))
    assert result[66,76] > 61000
    np.testing.assert_allclose(result[66, 79:86] / 65535, truth[66, 79:86], atol=.09)


def test_pale_material_below_dark_fabric_raises_opacity_without_wrapping():
    y, x = np.indices((144, 168))
    edge = 86.1 + .13 * (y-65)
    truth = ndtr((edge-x) / 1.18)
    backdrop = np.array([.68, .69, .71])
    pale_skin = np.array([.75, .756, .767])
    black_fabric = np.array([.076, .085, .113])
    material = np.where((y < 63)[..., None], black_fabric, pale_skin)
    image = backdrop + truth[..., None] * (material-backdrop)
    deficit = np.exp(-(((y-67)/3.5)**2 + ((x-80.2)/2.5)**2))
    wide_dip = np.exp(-(((y-67)/7)**2 + ((x-81.7)/3.1)**2))
    alpha = truth * (1 - .48*deficit - .135*wide_dip)
    result = refine_regions(_u16(alpha), _u16(image), _edit({"points": [[83, 66]], "radius": 26}))
    assert result[67, 80] >= 54000
    assert result[67, 83] >= 63500
    assert result[67, 77] == 65535
    assert result[68, 86] < 47000
    assert abs(float(result[66, 88]) - float(_u16(truth[66, 88]))) < 4000


def test_smooth_long_contour_with_subpixel_registration_stays_exact():
    y, x = np.indices((170, 188))
    edge = 94.1 + .22 * (y-78)
    truth = ndtr((edge-x)/1.42)
    prior = ndtr((edge-x-.69)/1.42)
    backdrop = np.array([.39, .53, .65])
    cloth = np.array([.10, .18, .22])
    image = backdrop + truth[..., None] * (cloth-backdrop)
    result = refine_regions(_u16(prior), _u16(image), _edit({"points": [[94,78]], "radius": 45}))
    np.testing.assert_array_equal(result, _u16(prior))
