"""Continuity between photographed paper and its reconstructed extension."""

import numpy as np

from StudioBackdrop.app.surfaces import treat


def test_retained_floor_lighting_crosses_the_paper_boundary_smoothly():
    y, x = np.mgrid[:260, :320]
    paper = (x >= 56) & (x < 263) & (y < 229)
    lighting = .65 + .22 * np.exp(-((y - 214) / 16)**2) + .06 * np.exp(-((x - 86) / 23)**2)
    rgb = np.repeat(np.where(paper, lighting, .18)[..., None], 3, axis=2).astype("f")
    masks = {"paper": paper, "shadow": np.zeros_like(paper)}
    settings = {"sweep_position": .59, "floor_lighting": 0}

    result = treat(rgb, masks, settings)

    # Include the inset used to reject edge contamination when measuring paper.
    for boundary in (result[209:220, 52:62], result[209:220, 258:267]):
        assert np.max(np.abs(np.diff(boundary, axis=1))) < .006
    assert result[214, 53, 0] > .82
    assert result[214, 266, 0] > .82


def test_cast_shadow_continues_past_the_edge_without_revealing_the_studio():
    y, x = np.mgrid[:300, :370]
    paper = (x >= 68) & (x < 325)
    cast = .20 * np.exp(-((y - 224 + .16 * (153 - x)) / 7)**2)
    cast *= np.clip((165 - x) / 30, 0, 1)
    rgb = np.repeat(np.where(paper, .68 - cast, .12)[..., None], 3, axis=2).astype("f")
    subject = (x >= 125) & (x <= 138) & (y >= 176) & (y <= 219)
    rgb[subject] = [.16, .24, .35]

    result = treat(rgb, {"paper": paper, "subject": subject}, {"sweep_position": .54})

    assert np.max(np.abs(np.diff(result[205:215, 51:86], axis=1))) < .025
    assert result[208, 56, 0] < result[193, 56, 0] - .06
    assert result[218, 121, 0] < .55
    assert np.array_equal(result[subject], rgb[subject])


def test_remove_across_expanded_edge_keeps_a_continuing_shadow_and_repairs_a_mark():
    from StudioBackdrop.app.cleanup import clean_regions
    from StudioBackdrop.app.general_remove import SEAM_CLASSIC
    from StudioBackdrop.app.masks import remove_coverage

    y, x = np.indices((280, 350))
    distance = y - 141 + .23 * (x - 162)
    tone = 43000 + x * 5 - 12000 * np.exp(-(distance / 12)**2)
    reference = np.repeat(tone.round().astype(np.uint16)[..., None], 3, axis=2)
    rgb = reference.copy()
    rgb[(x-167)**2 + (y-139)**2 < 49] -= 11500
    strokes = [{"points": [[162, 143]], "radius": 76, "strength": 100, "softness": 0}]
    operation = {
        "kind": "remove_background", "remove_extension": True, "smart_remove": True,
        "protect_subject": False, "remove_engine": SEAM_CLASSIC, "strokes": strokes,
    }
    output = clean_regions(rgb, np.zeros_like(x), {"generated": x < 165}, operation)
    weight = remove_coverage(x.shape, strokes, explicit_closure=True)
    np.testing.assert_array_equal(output[weight == 0], rgb[weight == 0])
    within_shadow = (weight > 0) & (abs(distance) < 9)
    error = np.max(np.abs(output.astype(np.int32) - reference.astype(np.int32)), axis=2)
    assert np.quantile(error[within_shadow], .95) < 1000
    assert error[139, 167] < 750
