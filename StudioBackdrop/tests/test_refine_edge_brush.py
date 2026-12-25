"""Native repair geometry and safeguards for newly recorded Refine edits."""

import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import refine
from StudioBackdrop.app.refine_edge import (
    ALGORITHM, LEGACY_ALGORITHM, RECONNECT_ALGORITHM, effective_coverage, repairs,
)
from StudioBackdrop.app.strokes import DraftKey, PendingStrokes, Stroke


def _stroke(points, radius=17, **settings):
    return Stroke(tuple(points), radius, settings.get("strength", 0), settings.get("softness", 99),
                  settings.get("shift_edge", 0), erase=settings.get("erase", False))


def _edit(strokes, mode="graph"):
    return {"kind": "refine_mask", "refine_algorithm": LEGACY_ALGORITHM, "edge_method": mode,
            "strokes": [stroke.record() for stroke in strokes]}


def _coverage(shape, strokes, clip=None, *, algorithm=LEGACY_ALGORITHM):
    target = np.zeros(shape, bool)
    for region, paint in effective_coverage(shape, strokes, clip=clip, algorithm=algorithm):
        target[region] |= paint
    return target


def _line():
    y, x = np.indices((140, 180), dtype=np.float32)
    dist = 85 + .25 * (y - 65) - x
    true = np.clip(.5 + dist / 3, 0, 1)
    error = 7 * np.maximum(0, 1 - abs(y-65)/19)
    prior = np.clip(.5 + (dist - error) / 3, 0, 1)
    source = np.rint(np.array([51500, 50500, 49900])
                     + true[..., None] * np.array([-24500, -31400, -34500])).astype(np.uint16)
    return source, np.rint(prior * 65535).astype(np.uint16), true


@pytest.mark.parametrize("method", ["graph", "bridge"])
@pytest.mark.parametrize("reverse", [False, True])
def test_trace_snaps_to_source_ignores_old_sliders_and_preserves_untouched(method, reverse):
    source, prior, true = _line()
    points = ((84, 52), (85, 65), (86, 77))
    guide = _stroke(points[::-1] if reverse else points)
    actual = refine.refine_regions(prior, source, _edit((guide,), method))
    paint = _coverage(prior.shape, (guide,))
    old_error = np.mean(np.abs(prior[paint] / 65535 - true[paint]))
    assert np.mean(np.abs(actual[paint] / 65535 - true[paint])) < .42 * old_error
    np.testing.assert_array_equal(actual[~paint], prior[~paint])
    alternative = _stroke(guide.points, strength=20, softness=10)
    np.testing.assert_array_equal(actual, refine.refine_regions(prior, source, _edit((alternative,), method)))


def test_fill_joins_draft_without_replacing_a_first_guide_and_keeps_separate_areas():
    a = _stroke(((20, 30), (40, 30)), radius=6, shift_edge=1)
    b = _stroke(((85, 30), (105, 30)), radius=6, shift_edge=-1)
    bridge = _stroke(((40, 30), (85, 30)), radius=5)
    separate = repairs((80, 145), (a, b))
    assert len(separate) == 2
    joined, = repairs((80, 145), (a, b, bridge))
    assert [stroke["shift_edge"] for _, stroke in joined.guides] == [1, -1]
    areas = repairs((80, 145), (a, b, bridge), algorithm=RECONNECT_ALGORITHM)
    assert [area.shift for area in areas] == [1, -1]
    assert [len(area.guides) for area in areas] == [1, 1]
    expected = sum(_coverage((80, 145), (stroke,), algorithm=RECONNECT_ALGORITHM)
                   for stroke in (a, b, bridge)) > 0
    actual = np.zeros((80, 145), np.uint8)
    for area in areas:
        actual[area.region] += area.coverage
    np.testing.assert_array_equal(actual, expected)


def test_small_enclosed_omission_fills_but_an_erase_and_open_notch_survive():
    around = _stroke(((37, 37), (43, 37), (43, 43), (37, 43), (37, 37)), radius=2.2)
    centered_eraser = _stroke(((40, 40),), radius=.5, erase=True)
    open_path = _stroke(((37, 40), (37, 37), (43, 37), (43, 43)), radius=2.2)
    shape = (80, 80)
    assert _coverage(shape, (around,))[40, 40]
    assert not _coverage(shape, (around, centered_eraser))[40, 40]
    assert not _coverage(shape, (open_path,))[40, 40]
    assert not _coverage(shape, (around,), algorithm=ALGORITHM)[40, 40]
    drafts = PendingStrokes()
    key = DraftKey(("test", "photo"), 1, "refine", "refine_mask")
    assert drafts.add(key, around)
    assert not drafts.add(key, centered_eraser)
    assert drafts.take(key)["refine_algorithm"] == ALGORITHM


@pytest.mark.parametrize("algorithm,reconnect", [(6, False), (7, True)])
def test_spline_commit_only_changes_surviving_paint_and_honors_crop(monkeypatch, algorithm, reconnect):
    from StudioBackdrop.app import refine_spline
    from StudioBackdrop.app.quick_render import _read_working, render_regions

    shape = (80, 80)
    source = np.zeros((*shape, 3), np.uint16)
    matte = np.zeros(shape, np.uint16)
    trace = _stroke(((34, 30), (46, 30), (46, 42), (34, 42), (34, 30)), radius=3)
    fill = _stroke(((39, 30), (38, 32)), radius=5)
    erase = _stroke(((40, 30),), radius=2, erase=True)
    strokes = (trace, fill, erase)
    clip = (38, 29, 62, 56)
    edit = {**_edit(strokes), "refine_algorithm": algorithm, "edge_clip": clip}
    paint = _coverage(shape, strokes, clip, algorithm=algorithm)
    assert paint.any()
    assert not paint[38, 40] and not paint[30, 40] and not paint[30, 36]
    calls = []

    def solve(prior, *_args, **kwargs):
        calls.append(kwargs.get("reconnect", False))
        return np.full_like(prior, 32000)

    monkeypatch.setattr(refine_spline, "solve", solve)

    expected = np.where(paint, 32000, matte)
    np.testing.assert_array_equal(refine.refine_regions(matte, source, edit), expected)
    base = {"rgb": source, "matte": matte, "original": source, "plate": source}
    updates = render_regions(base, edit, 2)["patches"]
    _, actual = _read_working(base, updates, (0, 0, *shape))
    np.testing.assert_array_equal(actual, expected)
    assert calls == [reconnect, reconnect]


@pytest.mark.parametrize("shift,expected", [(2, (85, 88)), (-2, (81, 84))])
def test_shift_is_relative_to_the_photo_edge_even_after_another_return(shift, expected):
    source, prior, _ = _line()
    dab = _stroke(((85, 65),), radius=22, shift_edge=shift)
    first = refine.refine_regions(prior, source, _edit((dab,)))
    repeat = refine.refine_regions(first, source, _edit((dab,)))
    assert np.flatnonzero(first[65] >= 32768)[-1] == np.flatnonzero(repeat[65] >= 32768)[-1]
    assert expected[0] <= np.flatnonzero(repeat[65] >= 32768)[-1] <= expected[1]


def test_cropped_record_uses_exact_same_effective_coverage_for_commit():
    source, prior, _ = _line()
    stamp = _stroke(((85, 65),), radius=24)
    clip = (70, 41, 100, 94)
    candidate = refine.refine_regions(prior, source, {**_edit((stamp,)), "edge_clip": clip})
    paint = _coverage(prior.shape, (stamp,), clip)
    assert (candidate[paint] != prior[paint]).any()
    np.testing.assert_array_equal(candidate[~paint], prior[~paint])


def test_erased_guide_drops_but_surviving_fill_has_coverage():
    guide = _stroke(((30, 30), (53, 30)), radius=4, shift_edge=3)
    fill = _stroke(((38, 31), (40, 52)), radius=8)
    erase = _stroke(((30, 30), (53, 30)), radius=5, erase=True)
    group, = repairs((80, 90), (guide, fill, erase))
    assert group.coverage.any() and not group.guides and group.shift == 0


def test_partial_guide_erase_keeps_the_longest_surviving_subpath():
    guide = _stroke(((30, 30), (62, 30)), radius=5, shift_edge=3)
    erase = _stroke(((37, 30),), radius=3, erase=True)
    group, = repairs((90, 100), (guide, erase))
    (_, held), = group.guides
    assert min(point[0] for point in held["points"]) > 39
    assert held["shift_edge"] == 3


def test_closure_does_not_swallow_a_separate_repair_in_a_hole():
    ring = _stroke(((37, 37), (43, 37), (43, 43), (37, 43), (37, 37)), radius=1.6)
    nested = _stroke(((40, 40),), radius=.50)
    outer, inner = repairs((80, 80), (ring, nested))
    assert len(outer.guides) == len(inner.guides) == 1
    assert not outer.coverage[40 - outer.box[1], 40 - outer.box[0]]




@pytest.mark.parametrize("opaque", [False, True])
@pytest.mark.parametrize("same_material", [False, True])
def test_enclosed_wrong_opacity_requires_photographic_support(opaque, same_material):
    source = np.full((90, 95, 3), 33000, np.uint16)
    matte = np.full(source.shape[:2], 65535 if opaque else 0, np.uint16)
    defect = np.s_[42:48, 43:49]
    matte[defect] = 39321 if opaque else 19661
    if not same_material:
        source[defect] = (12000, 52000, 39000)
    actual = refine.refine_regions(matte, source, _edit((_stroke(((46, 45),), radius=18),)))
    expected = matte.copy()
    if same_material:
        expected[defect] = 65535 if opaque else 0
    np.testing.assert_array_equal(actual, expected)


def test_click_reopens_a_source_backed_gap_and_preserves_both_fingers():
    y,x = np.indices((100,145))
    fingers = ((x>=35)&(x<111)&(y>12)&(y<89)&((x<67)|(x>74)))
    rgb = np.where(fingers[...,None], [47600,27300,24700], [43500,43900,44200]).astype(np.uint16)
    prior = fingers.copy()
    prior[43:55,67:75] = True
    matte = prior.astype(np.uint16)*65535
    stroke = _stroke(((70,49),), radius=21)
    actual = refine.refine_regions(matte,rgb,_edit((stroke,)))
    authority = _coverage(matte.shape,(stroke,))
    assert actual[44:54,69:73].max()<4000
    assert actual[44:54,[65,76]].min()==65535
    np.testing.assert_array_equal(actual[~authority],matte[~authority])


def test_separate_repairs_keep_their_independent_shifts():
    x = np.indices((145,245),dtype=np.float32)[1]
    true = np.clip((np.minimum(x-56,181-x)+1.2)/2.4,0,1)
    source = np.rint(
        np.array([54000,53000,51800]) + true[...,None]*np.array([-35000,-28000,-28000])
    ).astype(np.uint16)
    matte = np.rint(true*65535).astype(np.uint16)
    expand = _stroke(((56,68),), radius=23, shift_edge=2)
    shrink = _stroke(((181,68),), radius=23, shift_edge=-3)
    both = refine.refine_regions(matte,source,_edit((expand,shrink)))
    first = refine.refine_regions(matte,source,_edit((expand,)))
    second = refine.refine_regions(first,source,_edit((shrink,)))
    np.testing.assert_array_equal(both,second)
    selected = np.flatnonzero(both[68]>=32768)
    assert 53<=selected[0]<=55
    assert 177<=selected[-1]<=179


@pytest.mark.parametrize("direction", [-1,1])
def test_off_center_dab_reconnects_one_continuous_arc_between_correct_anchors(direction):
    from scipy.special import ndtr

    y,x = np.indices((390,355),dtype=np.float32)
    baseline = 227-.103*y
    defect = np.maximum(0,np.sin(np.clip((y-120)/138,0,1)*np.pi))**1.25
    prior_edge = baseline + direction*42*defect
    true = ndtr((baseline-x)/1.12)
    matte = np.rint(ndtr((prior_edge-x)/1.12)*65535).astype(np.uint16)
    shade = .22*np.exp(-((y-180)**2+(x-135)**2)/1500)
    rail = .16*np.exp(-((y-233-.2*x)**2)/30)
    intensity = true*(.63-shade) + (1-true)*(.108+rail)
    rgb = np.rint(intensity[...,None]*np.array([1.,1.,1.035])*65535).astype(np.uint16)
    stroke = _stroke(((257,186),),radius=117)
    actual = refine.refine_regions(matte,rgb,_edit((stroke,)))
    covered = _coverage(matte.shape,(stroke,))
    np.testing.assert_array_equal(actual[~covered],matte[~covered])
    np.testing.assert_array_equal(actual[:116],matte[:116])
    np.testing.assert_array_equal(actual[264:],matte[264:])
    inside = actual[120:258]>=32768
    assert np.all(np.count_nonzero(np.diff(inside,axis=1),axis=1)==1)
    edge_x = inside.sum(axis=1)-1
    np.testing.assert_allclose(edge_x,baseline[120:258,0],atol=1.9,rtol=0)


@pytest.mark.parametrize("loss", [.80, .32])
def test_repairs_foreground_opacity_defect_next_to_soft_textured_edge(loss):
    y, x = np.indices((120, 148), dtype=np.float32)
    edge = np.clip((93-x)/5 + .5, 0, 1)
    texture = np.sin(.52*x + .2*y)*3300 + np.cos(.24*x - .34*y)*1600
    front = np.array([17200, 10100, 12200]) + texture[...,None]
    background = np.array([50800, 51200, 50700])
    source = np.rint(front*edge[...,None] + background*(1-edge[...,None])).astype(np.uint16)
    defect = np.exp(-((x-86)**2+(y-58)**2)/17)
    matte = np.rint(edge*(1-loss*defect)*65535).astype(np.uint16)
    dab = _stroke(((86,58),), radius=15)
    actual = refine.refine_regions(matte, source, _edit((dab,)))
    paint = _coverage(matte.shape, (dab,))
    assert actual[58,86] > 59000
    assert np.count_nonzero(actual[:,96:] != matte[:,96:]) == 0
    np.testing.assert_array_equal(actual[~paint], matte[~paint])


def test_material_recovery_preserves_established_banks_with_a_matching_reflection():
    from StudioBackdrop.app.refine_arc_opacity import recover

    alpha = np.zeros((110, 145), dtype=np.float32)
    alpha[:, 45:57] = 1
    alpha[:, 65:77] = 1
    source = np.full((110, 145, 3), .74, dtype=np.float32)
    material = np.array([.36, .64, .31], dtype=np.float32)
    source[alpha > .5] = material
    source[49:61, 57:65] = material
    first = _coverage(alpha.shape, (_stroke(((61, 54),), radius=22),))
    nearby = _coverage(alpha.shape, (_stroke(((63, 52),), radius=22),))
    corrected = alpha.copy()

    recover(corrected, alpha, source, first, 22)
    repeated = corrected.copy()
    recover(repeated, corrected, source, nearby, 22)

    np.testing.assert_array_equal(corrected, alpha)
    np.testing.assert_array_equal(repeated, alpha)


def test_displaced_contour_requires_consistent_material_inside_the_sweep():
    from StudioBackdrop.app.refine_arc import _supported_sweep

    y, x = np.indices((85, 95), dtype=np.float32)
    stations = np.column_stack((np.full(55, 45, np.float32), y[14:69, 0]))
    inward = np.array([1, 0], dtype=np.float32)
    old = np.zeros(len(stations), np.float32)
    movement = (7*np.sin(np.linspace(0, np.pi, len(stations)))**2).astype(np.float32)
    contour = np.interp(y, stations[:, 1], movement)
    rgb = np.broadcast_to(np.where(x[..., None] >= 45 + contour[..., None], .73, .28),
                          (85, 95, 3)).astype(np.float32).copy()
    paint = np.ones((85, 95), dtype=np.float32)

    assert _supported_sweep(rgb, paint, stations, inward, old, movement)

    # An equally strong parallel edge can have incompatible material on
    # the broad strip that the correction would erase.
    strip = (x >= 46) & (x < 45 + contour - 1)
    rgb[strip] = .72
    assert not _supported_sweep(rgb, paint, stations, inward, old, movement)

    rgb[strip] = .28
    paint[:, 46:50] = 0
    assert not _supported_sweep(rgb, paint, stations, inward, old, movement)


def test_flat_backdrop_recovery_reconnects_only_the_painted_missing_tip():
    from StudioBackdrop.app.refine_arc_flat import run

    y,x = np.indices((126,150))
    palm = ((x-96)/36)**2+((y-61)/26)**2 < 1
    finger = (x>=43)&(x<=88)&(abs(y-57)<=8)
    subject = palm | finger
    omitted = finger & (x>=47)&(x<=73) & ~((x>=68) & palm)
    matte = (subject & ~omitted).astype(np.float32)
    lab = np.full((126,150,3),[64,0,0],dtype=np.float32)
    lab[subject] = [33,20,25]
    lab[subject & (x>86),0] = 66
    lab[~subject & (y>=75) & (y<=82) & (x>=42) & (x<=49),0] = 54
    source = cv.cvtColor(lab,cv.COLOR_Lab2RGB)
    paint = _coverage(matte.shape,(_stroke(((60,57),),radius=40),))
    output = matte.copy()

    assert run(output,matte,source,paint,40)
    assert np.mean(output[omitted]>.50)>.88
    assert np.all(output[72:84,30:57]==0)
    np.testing.assert_array_equal(output[~paint],matte[~paint])


def test_flat_backdrop_recovery_leaves_gap_between_two_unpainted_banks():
    from StudioBackdrop.app.refine_arc_flat import run

    matte = np.zeros((126,150), dtype=np.float32)
    matte[:,43:56] = 1
    matte[:,64:77] = 1
    source = np.full((126,150,3),.63,dtype=np.float32)
    material = [.35,.61,.31]
    source[matte>.5] = material
    source[56:69,56:64] = material
    paint = _coverage(matte.shape,(_stroke(((60,62),),radius=31),))
    output = matte.copy()

    assert run(output,matte,source,paint,31)==0
    np.testing.assert_array_equal(output,matte)


def test_flat_backdrop_cleanup_only_reduces_new_fringe_on_matching_source():
    from StudioBackdrop.app.refine_arc_flat import trim_recovered_fringe

    alpha = np.zeros((104,128), dtype=np.float32)
    alpha[:,70:] = 1
    alpha[30:73,60] = .17
    rgb = np.full((104,128,3),43000,dtype=np.uint16)
    rgb[:,70:] = [34000,19000,14900]
    bounds = np.s_[30:73,65]
    out = alpha.copy()
    out[bounds] = .37
    paint = _coverage(alpha.shape,(_stroke(((66,51),),radius=32),))
    expected = out.copy()
    expected[bounds] = 0

    trim_recovered_fringe(out,alpha,rgb,paint)
    np.testing.assert_array_equal(out,expected)
