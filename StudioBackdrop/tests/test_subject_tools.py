import numpy as np
import pytest

from StudioBackdrop.app.refine import refine_regions
from StudioBackdrop.app.strokes import Stroke


def stroke(kind, points, **settings):
    values = {"radius": 15, "strength": 100, "softness": 50, "shift_edge": 0, **settings}
    record = Stroke(tuple(map(tuple, points)), **values).record()
    return {"kind": kind, "strokes": [record]}


@pytest.mark.parametrize("version", [3, 4])
def test_shift_selection_edge_moves_hard_edge_by_signed_source_pixels(version):
    matte = np.zeros((180, 240), np.uint16)
    matte[:, 120:] = 65535
    edit = {
        "kind": "soften_mask", "soften_algorithm": version,
        "strokes": [{
            "points": [[119.5, 60], [119.5, 120]], "radius": 24,
            "strength": 100, "softness": 0, "radial_falloff": True, "feather": 0,
            "shift_edge": -1.5,
        }],
    }
    inward = refine_regions(matte, None, edit)
    np.testing.assert_array_equal(inward[90, 119:124], [0, 0, 32768, 65535, 65535])
    np.testing.assert_array_equal(inward[:35], matte[:35])
    np.testing.assert_array_equal(inward[145:], matte[145:])

    edit["strokes"][0]["shift_edge"] = 1.5
    outward = refine_regions(matte, None, edit)
    np.testing.assert_array_equal(outward[90, 116:121], [0, 0, 32768, 65535, 65535])

    edit["strokes"][0]["shift_edge"] = 0
    np.testing.assert_array_equal(refine_regions(matte, None, edit), matte)


@pytest.mark.parametrize("shift", [-8, 8])
@pytest.mark.parametrize("ends", [(90, 90), (60, 120)])
def test_shift_selection_edge_tapers_motion_at_both_paint_joins(shift, ends):
    matte = np.zeros((180, 240), np.uint16)
    matte[:, 120:] = 65535
    edit = {"kind": "soften_mask", "soften_algorithm": 4, "strokes": [{
        "points": [[119.5, row] for row in sorted(set(ends))],
        "radius": 24, "shift_edge": shift, "feather": 0,
    }]}
    result = refine_regions(matte, None, edit)
    np.testing.assert_array_equal(result[90, 111:129], matte[90, 111+shift:129+shift])
    np.testing.assert_array_equal(result[:ends[0]-24], matte[:ends[0]-24])
    np.testing.assert_array_equal(result[ends[1]+25:], matte[ends[1]+25:])
    motion = (result.astype(float) - matte).sum(axis=1) / (65535 * shift)
    for join in (motion[ends[0]-24:ends[0]+1], motion[ends[1]:ends[1]+25][::-1]):
        assert join[0] == pytest.approx(0, abs=.01)
        assert 0 < join[4] < join[9] < join[14] <= join[-1]
        assert join[-1] == 1
        assert np.max(np.diff(join)) < .2

    # A partial opacity blend leaves a slab between the shifted and original outline.
    assert np.min(np.diff(result.astype(int), axis=1)) >= 0
    assert np.max(((result > 0) & (result < 65535)).sum(axis=1)) <= 1

    previous = refine_regions(matte, None, dict(edit, soften_algorithm=3))
    np.testing.assert_array_equal(previous[ends[0]-14], result[90])
    np.testing.assert_array_equal(previous[90], result[90])


@pytest.mark.parametrize("shift", [-24, 24])
def test_large_shift_joins_preserve_partial_alpha_as_travel_approaches_zero(shift):
    row = np.rint(np.clip(.5 + (np.arange(240) - 119.5) / 7, 0, 1) * 65535).astype(np.uint16)
    matte = np.broadcast_to(row, (180, 240)).copy()
    edit = {"kind": "soften_mask", "soften_algorithm": 4, "strokes": [{
        "points": [[119.5, 90]], "radius": 24, "shift_edge": shift,
    }]}
    result = refine_regions(matte, None, edit)
    np.testing.assert_array_equal(result[115], row)
    delta = np.abs(result[114].astype(int) - row)
    assert 0 < delta.max() < .025 * 65535


@pytest.mark.parametrize("version", [3, 4])
def test_shift_selection_edge_moves_overlapping_paint_once_per_draft(version):
    matte = np.zeros((180, 240), np.uint16)
    matte[:, 120:] = 65535
    first = {
        "points": [[119.5, 40], [119.5, 100]], "radius": 24,
        "strength": 100, "softness": 0, "radial_falloff": True,
        "shift_edge": -1.5, "feather": 0,
    }
    second = {**first, "points": [[119.5, 80], [119.5, 140]]}
    edit = {"kind": "soften_mask", "soften_algorithm": version, "strokes": [first, second]}
    joined = refine_regions(matte, None, edit)
    single = refine_regions(matte, None, {**edit, "strokes": [first]})
    np.testing.assert_array_equal(joined[90], single[90])
    np.testing.assert_array_equal(joined[125], single[90])

    committed = refine_regions(single, None, {**edit, "strokes": [second]})
    np.testing.assert_array_equal(committed[90, 121:125], [0, 16384, 49152, 65535])
    assert not np.array_equal(committed[90], joined[90])

    erased = refine_regions(matte, None, {**edit, "strokes": [
        first, second, {**first, "points": [[119.5, 90]], "erase": True,
                        "weighted_subtract": True},
    ]})
    np.testing.assert_array_equal(erased[90], matte[90])
    np.testing.assert_array_equal(erased[125], joined[125])


@pytest.mark.parametrize("version", [3, 4])
def test_shift_selection_edge_feather_is_inward_and_independent_of_diameter(version):
    matte = np.zeros((180, 240), np.uint16)
    matte[:, 120:] = 65535
    paint = {
        "points": [[119.5, 60], [119.5, 120]], "radius": 18,
        "strength": 100, "softness": 0, "radial_falloff": True,
        "shift_edge": 0, "feather": 3,
    }
    edit = {"kind": "soften_mask", "soften_algorithm": version, "strokes": [paint]}
    narrow = refine_regions(matte, None, edit)
    paint["radius"] = 65
    wide = refine_regions(matte, None, edit)
    np.testing.assert_allclose(wide[90], narrow[90], rtol=0, atol=version == 4)
    np.testing.assert_array_equal(wide >= 32768, matte >= 32768)
    inward = (65535 - wide[90, 120:]).sum()
    outward = wide[90, :120].sum()
    assert outward > 0
    assert inward / (inward + outward) == pytest.approx(.8, abs=.001)

    paint["shift_edge"] = -1.5
    paint["feather"] = 0
    hard = refine_regions(matte, None, edit)
    for width in (.5, 1, 3, 20):
        paint["feather"] = width
        softened = refine_regions(matte, None, edit)
        delta = softened[90].astype(int) - hard[90]
        inward = -delta[delta < 0].sum()
        outward = delta[delta > 0].sum()
        assert inward / (inward + outward) == pytest.approx(.8, abs=.01)
        assert softened[90, 121] == hard[90, 121] == 32768

    paint["shift_edge"] = -24
    paint["feather"] = 3
    shifted = refine_regions(matte, None, edit)
    assert 32768 < shifted[90, 144] < 65535
    assert 0 < shifted[90, 143] < 32768
    assert np.flatnonzero(shifted[90] >= 32768)[0] == 144


def legacy_feather(*strokes):
    return {"kind": "soften_mask", "soften_algorithm": 2, "strokes": [
        stroke.record(radial_falloff=True, weighted_subtract=True, blend_overlap=True)
        for stroke in strokes
    ]}


def test_legacy_feather_hardness_tapers_a_repaired_edge_across_the_brush():
    matte = np.zeros((170, 170), np.uint16)
    matte[:, :85] = 65535
    values = []
    for softness in (0, 7, 15, 100):
        edit = legacy_feather(Stroke(((84, 60), (84, 100)), 40, 100, softness, 0))
        values.append(refine_regions(matte, None, edit)[:, 84].astype(int))
    hard, near_hard, slightly_soft, soft = values
    assert hard[80] == soft[80] < 65535
    assert 65535 > soft[138] > slightly_soft[138] > near_hard[138] > hard[138]
    assert np.all(np.diff(soft[100:140]) > 0)
    assert all(value[141] == 65535 for value in values)


def test_legacy_feather_option_strokes_use_strength_and_hardness():
    matte = np.zeros((170, 170), np.uint16)
    matte[:, :85] = 65535
    paint = Stroke(((84, 55), (84, 115)), 24, 100, 0, 0)
    paint_edit = legacy_feather(paint)
    baseline = refine_regions(matte, None, paint_edit)
    subtract = Stroke(((84, 85),), 20, 50, 100, 0, erase=True)
    operation = legacy_feather(paint, subtract, subtract)
    one = refine_regions(matte, None, {**operation, "strokes": operation["strokes"][:-1]})
    two = refine_regions(matte, None, operation)
    delta = int(matte[85, 84]) - int(baseline[85, 84])
    assert int(matte[85, 84]) - int(one[85, 84]) == pytest.approx(delta / 2, abs=1)
    assert int(matte[85, 84]) - int(two[85, 84]) == pytest.approx(delta / 4, abs=1)
    assert baseline[99, 84] < one[99, 84] < one[85, 84]
    assert one[106, 84] == baseline[106, 84]
    legacy_erase = subtract.record(radial_falloff=True)
    legacy = refine_regions(matte, None, {**paint_edit, "strokes": [*paint_edit["strokes"], legacy_erase]})
    assert legacy[85, 84] == matte[85, 84]


def test_legacy_feather_replays_a_smooth_join_across_a_corner():
    y, x = np.mgrid[:200, :200]
    matte = np.where(x >= y + 5, 65535, 0).astype(np.uint16)
    path = Stroke(((20, 60), (135, 60), (135, 180)), 64, 100, 100, 0)
    edit = legacy_feather(path)
    blended = refine_regions(matte, None, edit)
    legacy = refine_regions(matte, None, {**edit, "strokes": [path.record(radial_falloff=True)]})
    assert blended[95, 100] < legacy[95, 100]
    samples = (np.arange(94, 97), np.arange(99, 102))
    legacy_curvature = np.diff(legacy[samples].astype(int), n=2)[0]
    blended_curvature = np.diff(blended[samples].astype(int), n=2)[0]
    assert abs(blended_curvature) < .08 * abs(legacy_curvature)


@pytest.mark.parametrize("version", [1, 2])
def test_smooth_tapers_at_stroke_end_and_preserves_gap(version):
    matte = np.zeros((100, 120), np.uint16)
    matte[16:85, 28:53] = 65535
    matte[16:85, 55:77] = 65535
    matte[37:52:2, 52] = 0
    matte[:, 27] = 10000
    matte[43, 52] = 0
    edit = stroke("smooth_mask", [[52, 36], [52, 52]])
    result = refine_regions(matte, None, dict(edit, smooth_algorithm=version))
    assert np.any(result[37:52, 52] != matte[37:52, 52])
    assert result[43, 52] > matte[43, 52]
    assert result[44, 53:55].max() < 32768
    assert np.array_equal(result[:20], matte[:20])
    assert np.array_equal(result[68:], matte[68:])
    assert np.array_equal(result[:, 27], matte[:, 27])


def test_refine_uses_color_evidence_to_recover_fine_hair_and_gap():
    matte = np.zeros((100, 100), np.uint16)
    matte[20:85, 20:47] = 65535
    matte[20:85, 53:80] = 65535
    matte[46:52, 47:53] = 65535
    rgb = np.full((100, 100, 3), 50000, np.uint16)
    rgb[20:85, 20:47] = rgb[20:85, 53:80] = [14000, 27000, 35000]
    rgb[35:65, 48] = [37400, 41950, 44750]
    result = refine_regions(matte, rgb, stroke("refine_mask", [[48, 42], [48, 54]]))
    assert 10000 < result[42, 48] < 32000
    assert result[48, 50] < matte[48, 50]
    assert np.array_equal(result[:25], matte[:25])


@pytest.mark.parametrize("version", [1, 2])
def test_smooth_mask_moves_a_hand_edge_bump_at_recorded_strength(version):
    matte = np.zeros((100, 140), np.uint16)
    matte[45:80, 15:125] = 65535
    matte[41:45, 65:74] = 65535
    matte[45:80, 95:98] = 0
    edit = stroke("smooth_mask", [[58, 43], [86, 43]], radius=17.5, strength=65)
    result = refine_regions(matte, None, dict(edit, smooth_algorithm=version))
    assert result[41:43, 67:72].max() < 32768
    assert result[44, 69] >= 32768
    assert result[48, 95:98].max() < 32768
    assert np.array_equal(result[:, :39], matte[:, :39])
    assert np.array_equal(result[62:], matte[62:])


def test_refine_unbridges_a_finger_gap_at_recorded_strength():
    matte = np.zeros((128, 144), np.uint16)
    matte[20:100, 20:57] = 65535
    matte[20:100, 65:100] = 65535
    matte[48:62, 57:65] = 65535
    rgb = np.full((*matte.shape, 3), 50000, np.uint16)
    rgb[20:100, 20:57] = rgb[20:100, 65:100] = [50000, 31000, 29000]
    edit = stroke("refine_mask", [[61, 48], [61, 61]], radius=24, strength=75)
    result = refine_regions(matte, rgb, edit)
    assert result[48:62, 60:62].max() < 32768
    assert np.array_equal(result[48:62, 54:57], matte[48:62, 54:57])
    assert np.array_equal(result[48:62, 65:68], matte[48:62, 65:68])
    assert np.array_equal(result[:, 89:], matte[:, 89:])


def test_refine_rescans_solid_mask_errors_at_default_strength():
    matte = np.zeros((192, 220), np.uint16)
    matte[10:180, 20:110] = 65535
    rgb = np.full((*matte.shape, 3), [39500, 40000, 41500], np.uint16)
    rgb[matte != 0] = [45500, 40200, 38000]
    expected = matte.copy()
    matte[74:110, 68:89] = 0
    matte[68:113, 110:143] = 65535
    matte[78:102, 148:152] = 65535
    edit = stroke("refine_mask", [[105, 90], [122, 90]], radius=64, strength=75, softness=15)
    result = refine_regions(matte, rgb, edit)
    assert np.array_equal(result[74:110, 68:89], expected[74:110, 68:89])
    assert np.array_equal(result[68:113, 113:143], expected[68:113, 113:143])
    assert np.array_equal(result[78:102, 148:152], expected[78:102, 148:152])
    assert np.array_equal(result[:25], matte[:25])
    assert np.array_equal(result[:, 187:], matte[:, 187:])


def test_refine_preserves_background_across_a_backdrop_boundary():
    matte = np.zeros((110, 140), np.uint16)
    matte[30:92, 16:113] = 65535
    matte[58:82, 72:113] = 0
    rgb = np.full((*matte.shape, 3), 9000, np.uint16)
    rgb[:, :80] = [37000, 37000, 39000]
    rgb[matte == 65535] = [56000, 42000, 36000]
    edit = stroke("refine_mask", [[76, 60], [76, 80]], radius=24, strength=75)
    result = refine_regions(matte, rgb, edit)
    assert np.array_equal(result[61:79, 74:80], matte[61:79, 74:80])
    assert np.array_equal(result[61:79, 69:71], matte[61:79, 69:71])


def test_erasing_a_brush_draft_spares_that_area_and_allows_repainting():
    matte = np.zeros((90, 110), np.uint16)
    matte[:, 50:] = 65535
    edit = stroke("smooth_mask", [[50, 20], [50, 70]], shift_edge=4)
    erase, = stroke("smooth_mask", [[50, 40]], radius=8)["strokes"]
    erased = {**edit, "strokes": [*edit["strokes"], {**erase, "erase": True}]}
    result = refine_regions(matte, None, erased)
    assert np.array_equal(result[40], matte[40])
    assert result[20, 47] > 32768 and result[70, 47] > 32768

    repainted = {**erased, "strokes": [*erased["strokes"], {**erase, "shift_edge": -4}]}
    result = refine_regions(matte, None, repainted)
    assert result[40, 51] < 32768 and result[40, 47] == 0
    erase_only = {**edit, "strokes": erased["strokes"][1:]}
    assert np.array_equal(refine_regions(matte, None, erase_only), matte)


@pytest.mark.parametrize("shift", (-3.5, 3.5))
@pytest.mark.parametrize("version", [1, 4])
def test_brush_shift_in_source_pixels_and_disconnected_strokes(shift, version):
    matte = np.zeros((110, 120), np.uint16)
    matte[:, 40:] = 65535
    edit = stroke("smooth_mask", [[40, 24]], shift_edge=shift)
    edit["smooth_algorithm"] = version
    edit["strokes"] += stroke("smooth_mask", [[40, 85]], shift_edge=-shift)["strokes"]
    result = refine_regions(matte, None, edit)
    first = np.flatnonzero(result[24] >= 32768)[0]
    second = np.flatnonzero(result[85] >= 32768)[0]
    assert abs(first - (40 - shift)) <= .5
    assert abs(second - (40 + shift)) <= .5
    assert np.array_equal(result[42:68], matte[42:68])


def test_lasso_subtract_feathers_and_leaves_other_anatomy_intact():
    matte = np.full((60, 95), 65535, np.uint16)
    result = refine_regions(matte, None, {
        "kind": "polygonal_lasso", "points": [[20.4, 15], [45, 15], [45, 40], [20.4, 40]],
        "combine": "subtract", "antialias": True, "feather": 3,
    })
    assert result[30, 31] == 0
    assert 0 < result[30, 21] < 65535
    assert np.array_equal(result[:, 48:], matte[:, 48:])


def test_lasso_antialias_is_optional():
    matte = np.zeros((60, 60), np.uint16)
    edit = {"kind": "lasso", "points": [[11.4, 12], [42, 26], [10, 44]], "combine": "add"}
    soft = refine_regions(matte, None, {**edit, "antialias": True})
    hard = refine_regions(matte, None, {**edit, "antialias": False})
    assert np.any((soft > 0) & (soft < 65535))
    assert set(np.unique(hard)) == {0, 65535}


@pytest.mark.parametrize("kind", ("lasso", "polygonal_lasso"))
def test_lasso_keeps_largest_outline_and_fills_nested_loops(kind):
    matte = np.full((112, 145), 65535, np.uint16)
    outline = [(12, 10), (95, 12), (88, 95), (11, 88), (12, 10)]
    inner = [(30, 24), (32, 67), (65, 70), (62, 27), (30, 24), (12, 10)]
    lobe = [(103, 12), (125, 14), (120, 36), (103, 12), (12, 10)]
    edit = {"kind": kind, "points": outline, "combine": "subtract", "feather": 4, "shift_edge": 2}
    expected = refine_regions(matte, None, edit)
    actual = refine_regions(matte, None, {**edit, "points": outline + inner + lobe})
    assert np.array_equal(actual, expected)
    assert actual[45, 45] == 0
    assert actual[21, 115] == 65535


@pytest.mark.parametrize("antialias", (True, False))
def test_crossed_lasso_keeps_the_same_outline_when_rendered_in_tiles(monkeypatch, antialias):
    from StudioBackdrop.app import quick_render

    matte = np.full((160, 1300), 65535, np.uint16)
    rgb = np.full((*matte.shape, 3), 35000, np.uint16)
    base = {"matte": matte, "original": rgb, "rgb": rgb, "plate": rgb}
    edit = {
        "kind": "lasso", "combine": "subtract", "feather": 4, "shift_edge": 2, "antialias": antialias,
        "points": [(61, 106), (1187, 111), (1210, 135), (617, 14), (61, 20)],
    }
    expected = refine_regions(matte, None, edit)
    assert expected[68, 320] == 0
    assert expected[121, 1202] == 65535
    monkeypatch.setattr(quick_render, "_WORK_PIXELS", 30_000)
    actual = matte.copy()
    for (x0, y0, x1, y1), (_, coverage) in quick_render.render_regions(base, edit, 2)["patches"].items():
        actual[y0:y1, x0:x1] = coverage
    np.testing.assert_array_equal(actual, expected)


def test_freehand_correction_is_one_undo_and_alt_shift_overrides_options(tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QPointF, Qt

    from StudioBackdrop.tests.test_window import open_review

    window = open_review(tmp_path, qtbot, monkeypatch)
    window.views["Retouch"].trigger()
    window.retouch.set_mode("refine")
    window.retouch.set_tool("lasso")
    window.retouch.set_option("operation", "add")
    canvas = window.canvas
    row = lambda: window.state["photos"]["B"]
    qtbot.waitUntil(lambda: canvas.input_enabled and not canvas.image.isNull())
    points = [canvas.source_transform.map(QPointF(x, y)).toPoint()
              for x, y in ((12, 14), (36, 14), (36, 35), (12, 35))]
    mods = Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ShiftModifier
    qtbot.mousePress(canvas, Qt.MouseButton.LeftButton, mods, points[0])
    for point in points[1:-1]:
        qtbot.mouseMove(canvas, pos=point)
    qtbot.mouseRelease(canvas, Qt.MouseButton.LeftButton, pos=points[-1])
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 2 and row()["result"] is not None)
    edit, = row()["job"]["repair_edits"]
    assert edit["kind"] == "lasso" and edit["combine"] == "intersect"
    assert window.retouch.tool_values()["operation"] == "add"
    assert edit["antialias"] is True and edit["feather"] == 0
    qtbot.keyClick(canvas, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
    qtbot.waitUntil(lambda: row()["job"]["revision"] == 3 and row()["result"] is not None)
    assert not row()["job"].get("repair_edits")


def test_refine_patches_recompose_only_edited_matte_pixels():
    from StudioBackdrop.app.quick_render import render_regions

    matte = np.full((60, 80), 65535, np.uint16)
    original = np.full((60, 80, 3), 35000, np.uint16)
    plate = np.full_like(original, 50000)
    base = {"matte": matte, "original": original, "rgb": original, "plate": plate}
    edit = {
        "kind": "polygonal_lasso", "points": [[15, 15], [50, 15], [50, 40], [15, 40]],
        "combine": "subtract", "antialias": False,
    }
    revision = render_regions(base, edit, 2)
    patches = revision["patches"]
    assert len(patches) == 1
    rgb, edited = next(iter(patches.values()))
    assert edited[20, 20] == 0
    assert np.array_equal(rgb[20, 20], plate[20, 20])
    assert np.array_equal(edited[:, :12], matte[:, :12])
    assert np.array_equal(rgb[:, :12], original[:, :12])


@pytest.mark.parametrize("shift, boundary", [(-3, 23), (3, 17)])
def test_lasso_shift_moves_the_correction_boundary_in_source_pixels(shift, boundary):
    matte = np.zeros((80, 100), np.uint16)
    result = refine_regions(matte, None, {
        "kind": "polygonal_lasso", "points": [[20, 20], [70, 20], [70, 60], [20, 60]],
        "combine": "add", "antialias": False, "shift_edge": shift,
    })
    assert np.flatnonzero(result[40])[0] == boundary


@pytest.mark.parametrize("framed", (False, True))
def test_subject_outline_keeps_native_finger_at_zoom(tmp_path, qtbot, framed):
    import cv2
    import tifffile
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage
    from studio_backdrop.color import srgb

    from StudioBackdrop.app.composition import Frame
    from StudioBackdrop.app.views import RetouchCanvas

    width, height = 5400, 120
    frame = Frame(31, 7, width - 31, height - 7, width, height) if framed else None
    output_width, output_height = (frame.width, frame.height) if frame else (width, height)
    master = tmp_path / "master.tif"
    tifffile.imwrite(master, np.full((output_height, output_width, 3), 32000, dtype=np.uint16),
                     photometric="rgb", iccprofile=srgb())
    finger_x = 2048 + (frame.x if frame else 0)
    matte = np.zeros((height, width), dtype=np.uint16)
    matte[50:90, finger_x - 20:finger_x + 20] = 65535
    matte[22:50, finger_x] = 65535
    alpha = tmp_path / ("alpha.tif" if framed else "alpha.png")
    if framed:
        tifffile.imwrite(alpha, matte, photometric="minisblack")
    else:
        assert cv2.imwrite(str(alpha), matte)

    canvas = RetouchCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(800, 420)
    canvas.show()
    proxy = QImage(1800, round(output_height * 1800 / output_width), QImage.Format.Format_RGB32)
    proxy.fill(0xff808080)
    canvas.set_source("photo", 1, str(master), proxy, QImage(), frame=frame)
    canvas.set_subject_outline(str(alpha))
    qtbot.waitUntil(canvas._ants_timer.isActive)
    detail, fit = canvas._subject_outlines
    assert detail.boundingRect().top() == 22.5
    assert fit.boundingRect().top() > 40

    point = canvas.framed_point(QPointF(finger_x + .5, 35.5))
    canvas.zoom_at(canvas.source_transform.map(point), 8)
    qtbot.waitUntil(lambda: bool(canvas._tiles) and canvas.displayed_revision == 1)
    location = canvas.source_transform.map(point).toPoint()
    marked = canvas.grab().toImage()
    canvas.hide_subject_outline()
    unmarked = canvas.grab().toImage()
    assert any(
        marked.pixelColor(location.x() + dx, location.y()) !=
        unmarked.pixelColor(location.x() + dx, location.y())
        for dx in (-1, 0, 1)
    )

    canvas.fit()
    canvas.set_subject_outline(str(alpha))
    assert canvas._ants_timer.isActive()
    assert canvas._subject_outlines == (detail, fit)
    canvas.shutdown()


def test_soften_is_local_symmetric_and_builds_with_separate_passes():
    matte = np.zeros((100, 120), np.uint16)
    matte[:, 60:] = 65535
    edit = stroke("soften_mask", [[59.5, 25], [59.5, 75]], radius=18, strength=65)
    first = refine_regions(matte, None, edit)
    second = refine_regions(first, None, edit)
    assert 0 < first[50, 58] < first[50, 59] < second[50, 59] < 32768
    assert np.all(first.astype(int) + first[:, ::-1] == 65535)
    assert np.array_equal(first >= 32768, matte >= 32768)
    assert np.array_equal(first[:, :48], matte[:, :48])
    assert np.array_equal(first[:7], matte[:7])
    erase = stroke("soften_mask", [[60, 50]], radius=10)["strokes"][0]
    edit["strokes"].append(dict(erase, erase=True))
    assert np.array_equal(refine_regions(matte, None, edit)[50], matte[50])


def test_new_smooth_rounds_teeth_without_leaving_a_second_edge():
    y, x = np.indices((120, 120))
    matte = ((x >= 60 + 2 * (-1)**(y // 3)) * 65535).astype(np.uint16)
    edit = stroke("smooth_mask", [[60, 15], [60, 105]], radius=18, strength=65)
    old = refine_regions(matte, None, edit)
    result = refine_regions(matte, None, dict(edit, smooth_algorithm=2))
    core = result[30:90]
    assert np.std(core.sum(axis=1)) < np.std(old[30:90].sum(axis=1))
    assert np.max(((core > 0) & (core < 65535)).sum(axis=1)) <= 1
    ramp = np.clip((x - 55) * 6553, 0, 65535).astype(np.uint16)
    assert np.array_equal(refine_regions(ramp, None, dict(edit, smooth_algorithm=2)), ramp)


@pytest.mark.parametrize("slope", [0, .33, 1])
@pytest.mark.parametrize("radius", [18, 38])
def test_smooth_averages_jagged_opacity_and_restores_a_crisp_edge(slope, radius):
    y, x = np.indices((200, 220))
    center = 106 + slope * (y - 100)
    tooth = 1.4 * (-1)**(y // 3)
    alpha = np.clip(.5 + (x - center - tooth) / (7 + 2 * np.sin(y / 4)), 0, 1)
    alpha = np.clip(alpha + .48 * np.sin(y / 2 + x / 3) * alpha * (1 - alpha), 0, 1)
    matte = np.rint(alpha * 65535).astype(np.uint16)
    points = [(106 + slope * (row - 100), row) for row in (55, 145)]
    edit = stroke("smooth_mask", points, radius=radius, strength=65, softness=0)
    before = refine_regions(matte, None, dict(edit, smooth_algorithm=3))[70:130] / 65535
    result = refine_regions(matte, None, dict(edit, smooth_algorithm=4))
    after = result[70:130] / 65535

    transparency_width = lambda a: np.mean(((a > .1) & (a < .9)).sum(axis=1))
    contour_error = lambda a: np.std(a.sum(axis=1) + center[70:130, 0])
    assert transparency_width(after) < .4 * transparency_width(before)
    assert contour_error(after) < .6 * contour_error(before)
    assert abs(after.sum() - before.sum()) < .2 * len(after)
    assert np.min(np.diff(after, axis=1)) > -.015
    assert np.any((after > 0) & (after < 1))
    np.testing.assert_array_equal(result[:12], matte[:12])
    np.testing.assert_array_equal(result[188:], matte[188:])


@pytest.mark.parametrize("width", [8, 24, 36])
def test_smooth_preserves_subpixel_position_and_does_not_leave_an_opacity_halo(width):
    row = np.clip(.5 + (np.arange(180) - 89.75) / width, 0, 1)
    matte = np.repeat(np.rint(row * 65535).astype(np.uint16)[None, :], 120, axis=0)
    edit = stroke("smooth_mask", [[90, 60]], radius=36)
    edit["strokes"][0]["radial_falloff"] = True
    np.testing.assert_array_equal(refine_regions(matte, None, dict(edit, smooth_algorithm=3)), matte)
    edit["smooth_algorithm"] = 4
    after = refine_regions(matte, None, edit)[60].astype(float) / 65535
    assert np.min(np.diff(after)) >= 0
    assert abs(after.sum() - row.sum()) < .02
    if width <= 24:
        assert np.count_nonzero((after > .01) & (after < .99)) == 1


@pytest.mark.parametrize("kind", ["soften_mask", "smooth_mask"])
def test_edge_brush_strength_shift_and_thin_details(kind):
    matte = np.zeros((100, 120), np.uint16)
    matte[:, 60:] = 65535
    edit = stroke(kind, [[60, 50]], radius=18, strength=0, shift_edge=3)
    if kind == "smooth_mask":
        edit["smooth_algorithm"] = 4
    np.testing.assert_array_equal(refine_regions(matte, None, edit), matte)
    edit["strokes"][0]["strength"] = 100
    moved = refine_regions(matte, None, edit)
    assert np.flatnonzero(moved[50] >= 32768)[0] == 57
    matte[:, 56] = 65535
    edit["strokes"][0].update(shift_edge=0, strength=65)
    np.testing.assert_array_equal(refine_regions(matte, None, edit) >= 32768, matte >= 32768)


@pytest.mark.parametrize("radius", [12, 24, 72])
def test_inward_soften_bias_and_fixed_outline(radius):
    matte = np.zeros((180, 240), np.uint16)
    matte[:, 120:] = 65535
    edit = stroke("soften_mask", [[119.5, 20], [119.5, 159]], radius=radius, strength=100)
    champion = refine_regions(matte, None, edit)
    edit["soften_algorithm"] = 2
    softened = refine_regions(matte, None, edit)
    delta = softened[90].astype(np.int32) - matte[90]
    inside = -delta[120:].sum()
    outside = delta[:120].sum()
    legacy_amount = np.abs(champion[90].astype(np.int32) - matte[90]).sum()
    assert outside > 0
    assert .79 < inside / (inside + outside) < .81
    assert .73 <= (inside + outside) / legacy_amount <= .86
    np.testing.assert_array_equal(softened >= 32768, matte >= 32768)
    edit["strokes"][0]["strength"] = 55
    repeated = matte
    for _ in range(16):
        repeated = refine_regions(repeated, None, edit)
    np.testing.assert_array_equal(repeated >= 32768, matte >= 32768)
    assert np.max(repeated[:, :120]) <= np.max(softened[:, :120])
    np.testing.assert_array_equal(repeated[:, :107], matte[:, :107])


def test_inward_soften_preserves_thin_strands_and_openings():
    matte = np.zeros((120, 170), np.uint16)
    matte[:, 80:] = 65535
    matte[:, 72:74] = 65535
    matte[:, 88:90] = 0
    edit = stroke("soften_mask", [[80, 55]], radius=50, strength=100)
    edit["soften_algorithm"] = 2
    for _ in range(8):
        softened = refine_regions(matte, None, edit)
        assert np.array_equal(softened >= 32768, matte >= 32768)
        matte = softened
    assert matte[55, 72:74].min() > .9 * 65535
    assert matte[55, 88:90].max() < .03 * 65535
