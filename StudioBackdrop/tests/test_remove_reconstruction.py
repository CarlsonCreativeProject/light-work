import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import general_remove
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage
from StudioBackdrop.app.remove_ripples import bridge, merge


def test_directional_refinement_leaves_a_long_cut_end_safe():
    y, x = np.indices((177, 489))
    wave = 2500 * np.sin((y + .12*x) * 1.2) + 950 * np.sin((y-.2*x)*.86)
    photo = np.repeat((26500 + 9*y + wave).astype('H')[..., None], 3, axis=2)
    area = (x > 11) & (x < 477) & (abs(y - 92 + .025*x) < 14)
    baseline = photo[area].astype('f') + 1000
    directional = bridge(photo, area, ~area)
    assert directional is not None
    assert bridge(photo, area, ~area, validate=True) is not None
    corrected = merge(area, directional, baseline)
    near_end = x[area] < 23
    np.testing.assert_array_equal(corrected[near_end], baseline[near_end])
    assert np.max(abs(corrected-baseline)) <= 937
    assert np.any(corrected != baseline)


def test_thin_hair_repairs_across_skin_edge_without_disabling_on_a_distant_dab():
    y, x = np.indices((176, 264))
    true = np.where(x[..., None] < 100, [49000, 51000, 52000], [41000, 30000, 25000])
    clean = np.broadcast_to(true, (176, 264, 3)).astype('H').copy()
    fake = clean.copy()
    cv.line(fake, (39, 52), (186, 87), (10000, 8500, 8100), 1)
    fake[145, 235] = 0
    marks = [
        dict(points=[[39, 52], [186, 87]], radius=7, strength=100, closed_loop=False),
        dict(points=[[235, 145]], radius=21, strength=100, closed_loop=False),
    ]
    edit = dict(kind="remove_background", smart_remove=True, protect_subject=False,
                remove_engine=general_remove.NEXT_CLASSIC, strokes=marks)
    painted = remove_coverage(y.shape, marks) > 0
    result = clean_regions(fake, np.zeros_like(y, dtype='H'), {}, edit)
    hair = (fake != clean).any(axis=2) & (y < 100)
    error = abs(result[hair].astype('f') - clean[hair]).mean()
    assert error < 2700
    np.testing.assert_array_equal(result[~painted], fake[~painted])
    np.testing.assert_array_equal(result[140, 145], fake[140, 145])
    assert np.count_nonzero((result != fake).any(axis=2) & (y < 100)) < 750


def _woven_fixture():
    y, x = np.indices((192, 240))
    fibers = 3250*np.sin(x*(2*np.pi/5)) + 2100*np.cos(y*(2*np.pi/6))
    lighting = 3900*np.cos(x/31) + 11*y
    rgb = np.rint((fibers+lighting)[..., None]+[24000, 32600, 42300]).astype('H')
    area = (x-124)**2 + (y-83)**2 < 34**2
    distance = cv.distanceTransform((~area).astype('B'), cv.DIST_L2, 5)
    return x, y, rgb, area, distance


def test_transparent_stain_correction_preserves_thread_phase():
    from StudioBackdrop.app.remove_stains import recover_stain

    x, y, clean, area, distance = _woven_fixture()
    streak = np.hypot((x-124)*1.13, (y-83)*.81)
    opacity = .63 / (1 + np.exp((streak-13)/1.95))
    damaged = np.rint(clean * (1-opacity[..., None]*[.27, .96, .82])).astype('H')
    guide = cv.GaussianBlur(clean.astype('f'), (0, 0), 2.5)
    repaired = recover_stain(damaged, area, ~area, distance, lambda: guide[area])
    assert repaired is not None
    focus = opacity[area] > .13
    original = clean[area][focus].astype('f')
    assert np.abs(repaired[focus] - original).mean() < 700
    assert np.corrcoef(repaired[focus, 1], original[:, 1])[0, 1] > .96


def test_opaque_lines_defer_without_loading_transmission_guide():
    from StudioBackdrop.app.remove_stains import recover_stain

    _, _, clean, area, distance = _woven_fixture()
    for color in [(31000, 39600, 49300), (46000, 21000, 9000)]:
        opaque = clean.copy()
        opaque[78:89, 101:148] = color

        def unexpected():
            raise AssertionError("Opaque marks should fail before the model guide")

        assert recover_stain(opaque, area, ~area, distance, unexpected) is None


def _edge_edit(points, radius, engine=general_remove.EDGE_CLASSIC):
    return dict(kind="remove_background", smart_remove=True, protect_subject=False,
                remove_engine=engine, strokes=[
                    dict(points=points, radius=radius, strength=100, closed_loop=False),
                ])


def _edge_replay(damaged, operation, surfaces=None):
    matte = np.zeros(damaged.shape[:2], np.uint16)
    result = clean_regions(damaged, matte, surfaces or {}, operation)
    paint = remove_coverage(matte.shape, operation["strokes"], explicit_closure=True)
    np.testing.assert_array_equal(result[paint == 0], damaged[paint == 0])
    return result, paint


def test_edge_dab_removes_flare_and_keeps_slanted_seam_and_shadow():
    y, x = np.indices((515, 650))
    grain = np.random.default_rng(148).normal(0, 250, y.shape)
    floor = 7300 / (1 + np.exp(-(y - 190 - .12*x) / 3.6))
    band = 9700 * np.exp(-((y - 315 - .125*x) / 13)**8)
    true = np.round((22300 + 6*x + floor - band + grain)[..., None]
                    + [0, 5100, 8100]).astype(np.uint16)
    affected = np.hypot(x, (y - 238) * .85) < 103
    flare = 8500 * np.maximum(0, 1 - np.hypot(x, (y - 238)*.85) / 103)**1.2
    damaged = true + flare[..., None].astype(np.uint16)

    result, paint = _edge_replay(damaged, _edge_edit([[8, 242]], 154))
    error = abs(result.astype(np.int32) - true)
    assert error[affected].mean() < 825
    assert error[affected].mean() < .42 * abs(damaged.astype(np.int32) - true)[affected].mean()
    shadow = (band > 8800) & (paint == 1)
    assert np.quantile(error[shadow], .95) < 1400
    seam = (abs(y - 190 - .12*x) < 16) & (paint == 1)
    assert np.quantile(error[seam], .95) < 1580


def test_edge_drag_removes_fold_on_a_continuous_noisy_sweep():
    y, x = np.indices((780, 780))
    smooth = 18000 + 19*x + 23*y + 2500*np.tanh((y - 390 + .16*x)/68)
    grain = np.random.default_rng(98).normal(0, 310, y.shape)
    clean = np.repeat(np.rint(smooth + grain)[..., None], 3, axis=2).astype(np.uint16)
    fold = 9900 * np.exp(-((x - 51 - .16*y) / 16)**2 - ((y - 395) / 120)**8)
    damaged = clean - fold[..., None].astype(np.uint16)
    points = [[159, 233], [112, 463], [0, 468]]
    result, paint = _edge_replay(damaged, _edge_edit(points, 135))
    error = abs(result.astype(np.int32) - clean)
    center = fold > 4600
    assert error[center].mean() < 1650
    assert np.quantile(error[(fold < 600) & (paint == 1)], .9) < 1600
    current = result[..., 0].astype(np.float32)
    high = current - cv.GaussianBlur(current, (0, 0), 1.)
    assert 200 < np.std(high[center]) < 390

    width = damaged.shape[1]
    reflected = [[width - 1 - x, y] for x, y in points]
    flipped, _ = _edge_replay(damaged[:, ::-1], _edge_edit(reflected, 135))
    assert np.quantile(abs(flipped[:, ::-1].astype(np.int32) - result)[paint == 1], .99) < 60


def test_saved_seam_edit_does_not_enter_frame_edge_repair(monkeypatch):
    from StudioBackdrop.app import remove_edge

    def unwanted(*args):
        raise AssertionError("A pinned older engine must not call frame-edge repair")

    monkeypatch.setattr(remove_edge, "reconstruct", unwanted)
    y, x = np.indices((410, 560))
    clean = np.repeat((25000 + 7*x + 19*y)[..., None], 3, axis=2).astype(np.uint16)
    damaged = clean.copy()
    damaged[216:231, :20] -= 4100
    _, _ = _edge_replay(damaged, _edge_edit([[4, 220]], 160, general_remove.SEAM_CLASSIC))


def test_frame_repair_defers_textured_and_small_selections():
    from StudioBackdrop.app.remove_edge import reconstruct

    y, x = np.indices((460, 600))
    fibers = 6000*np.sin(y*np.pi / 2) + 4900*np.cos(x*np.pi / 2)
    rgb = np.repeat(np.rint(25000 + fibers)[..., None], 3, axis=2).astype(np.uint16)
    broad = (x - 3)**2 + (y - 220)**2 <= 170**2
    assert reconstruct(rgb, broad, ~broad) is None
    small = (x - 3)**2 + (y - 220)**2 <= 20**2
    assert reconstruct(rgb, small, ~small) is None


def _paper_fixture():
    rng = np.random.default_rng(411)
    y, x = np.indices((310, 500), dtype=np.float32)
    shadow = 4600 * np.tanh((y - .18 * x - 142) / 21)
    light = 33000 + 9 * x + 7 * y + shadow
    grain = rng.normal(0, 245, y.shape)
    paper = np.rint((light + grain)[..., None] + [0, 1100, 1700]).astype('H')
    damaged = paper.copy()
    for column, row, amplitude, sigma in ((128, 157, 7300, 6), (267, 195, -5800, 9), (393, 62, -4400, 5)):
        defect = amplitude * np.exp(-((x - column)**2 + (y - row)**2) / (2 * sigma**2))
        damaged = np.rint(damaged + defect[..., None]).astype('H')
    return x, y, paper, damaged


def test_remove_paper_preserves_shadow_and_repairs_grouped_scuffs():
    x, y, paper, damaged = _paper_fixture()
    strokes = [
        dict(points=[[128, 157]], radius=31, strength=100, closed_loop=False),
        dict(points=[[228, 194], [299, 199]], radius=34, strength=100, closed_loop=False),
        dict(points=[[393, 65], [390, 2]], radius=34, strength=100, closed_loop=False),
    ]
    operation = _edge_edit([[0, 0]], 1, general_remove.PAPER_CLASSIC)
    operation["strokes"] = strokes
    matte = np.zeros(x.shape, 'H')
    shadow = (y < .18*x + 159).astype('H') * 65535
    result = clean_regions(damaged, matte, {"shadow": shadow}, operation)
    selected = remove_coverage(x.shape, strokes, explicit_closure=True) > 0
    defect = selected & (abs(damaged[..., 0].astype('f') - paper[..., 0]) > 1200)
    assert abs(result[defect].astype('f') - paper[defect]).mean() < 900
    np.testing.assert_array_equal(result[~selected], damaged[~selected])
    quiet = selected & (abs(damaged[..., 0].astype('f') - paper[..., 0]) < 90)
    assert abs(result[quiet].astype('f') - paper[quiet]).mean() < 85
    noise = result[..., 0].astype('f') - cv.GaussianBlur(result[..., 0].astype('f'), (0, 0), 1.1)
    assert 145 < noise[defect].std() < 390
    reversed_result = clean_regions(damaged, matte, {"shadow": shadow},
                                    {**operation, "strokes": strokes[::-1]})
    np.testing.assert_array_equal(result, reversed_result)
    for stroke in strokes:
        single_result = clean_regions(damaged, matte, {"shadow": shadow},
                                      {**operation, "strokes": [stroke]})
        support = remove_coverage(x.shape, [stroke], explicit_closure=True) > 0
        assert abs(result[support].astype('f') - single_result[support]).mean() < 90


def test_remove_paper_honors_protection_and_erase():
    x, y, _, damaged = _paper_fixture()
    strokes = [
        dict(points=[[128, 157], [267, 195], [393, 62]], radius=39, strength=100, closed_loop=False),
        dict(points=[[267, 195]], radius=15, strength=100, closed_loop=False, erase=True),
    ]
    operation = _edge_edit([[0, 0]], 1, general_remove.PAPER_CLASSIC)
    operation.update(strokes=strokes, protect_subject=True)
    matte = np.where((x > 377) & (y < 78), np.uint16(65535), np.uint16(0))
    result = clean_regions(damaged, matte, {}, operation)
    np.testing.assert_array_equal(result[190:200, 261:273], damaged[190:200, 261:273])
    np.testing.assert_array_equal(result[matte != 0], damaged[matte != 0])
    assert np.any(result[151:163, 122:134] != damaged[151:163, 122:134])


def test_remove_paper_defers_woven_detail():
    from StudioBackdrop.app.remove_backdrop_detail import repair

    _, _, rgb, area, distance = _woven_fixture()
    assert repair(rgb, area, ~area, np.ones_like(area), distance) is None


def test_remove_paper_still_removes_an_opaque_line():
    x, y, paper, _ = _paper_fixture()
    damaged = paper.copy()
    cv.line(damaged, (86, 145), (279, 177), (7600, 7700, 7800), 3)
    operation = _edge_edit([[82, 145], [282, 177]], 22, general_remove.PAPER_CLASSIC)
    result, _ = _edge_replay(damaged, operation)
    core = damaged[..., 0] < 8000
    assert abs(result[core].astype('f') - paper[core]).mean() < 1400



@pytest.mark.parametrize("radius", [18, 56])
def test_remove_paper_reconstructs_inside_an_opaque_mark(radius):
    _, _, paper, _ = _paper_fixture()
    damaged = paper.copy()
    cv.circle(damaged, (258, 180), radius, (8000, 9000, 10000), -1)
    operation = _edge_edit([[258, 180]], radius + 18, general_remove.PAPER_CLASSIC)
    result, _ = _edge_replay(damaged, operation)
    core = damaged[..., 0] < 9000
    assert abs(result[core].astype('f') - paper[core]).mean() < 800


def test_remove_paper_fallback_can_use_local_shadow_donors(monkeypatch):
    from StudioBackdrop.app import remove_backdrop_detail
    from StudioBackdrop.app.sampling import InvalidSample

    y, x = np.indices((320, 650), dtype=np.float32)
    luma = 35000 + 10 * x + 8 * y
    paper = np.broadcast_to(luma[..., None], (*luma.shape, 3)).astype('H').copy()
    damaged = paper.copy()
    cv.circle(damaged, (150, 142), 7, (15000, 15000, 15000), -1)
    cv.circle(damaged, (519, 162), 7, (10000, 10000, 10000), -1)
    operation = _edge_edit([[150, 142]], 24)
    operation["strokes"].append(dict(points=[[519, 162]], radius=24, strength=100, closed_loop=False))
    shadow = (x < 300).astype('H') * 65535
    matte = np.zeros(luma.shape, 'H')
    monkeypatch.setattr(remove_backdrop_detail, "repair", lambda *args: None)
    with pytest.raises(InvalidSample, match="same backdrop surface"):
        clean_regions(damaged, matte, {"shadow": shadow}, operation)
    operation["remove_engine"] = general_remove.PAPER_CLASSIC
    repaired = clean_regions(damaged, matte, {"shadow": shadow}, operation)
    marks = damaged[..., 0] < 16000
    assert abs(repaired[marks].astype('f') - paper[marks]).max() < 3


@pytest.mark.parametrize("orientation", ["top", "left", "bottom", "floor label"])
def test_remove_wide_backdrop_stroke_cleans_a_mark_without_replacing_the_ramp(orientation):
    rng = np.random.default_rng(6418)
    y, x = np.indices((670, 700), dtype=np.float32)
    ramp = 6000 * np.tanh((x - 302 - .17 * y) / 42)
    light = 27000 + 6*y + ramp + 2400*np.cos(x/270 + y/245)
    grain = rng.normal(0, 260, y.shape)
    clean = np.rint((light+grain)[..., None] + [0, 1800, 2600]).astype('H')
    mark = -6800 * np.exp(-((x-390)**2 + (y-257)**2) / (2 * 8**2))
    points = [[350, 450], [335, 9]]
    damaged = np.rint(clean + mark[..., None]).astype('H')
    if orientation == "left":
        clean, damaged, mark = clean.transpose(1, 0, 2), damaged.transpose(1, 0, 2), mark.T
        points = [p[::-1] for p in points]
    if orientation == "bottom":
        clean, damaged, mark = clean[::-1], damaged[::-1], mark[::-1]
        points = [[px, y.shape[0] - 1 - py] for px, py in points]
    operation = _edge_edit(points, 155, general_remove.PAPER_CLASSIC)
    surfaces = {"floor": np.where(y > 267 + .07*x, np.uint16(65535), np.uint16(0))}
    repaired, coverage = _edge_replay(damaged, operation, surfaces if orientation == "floor label" else None)
    error = abs(repaired.astype(np.float32) - clean)
    assert error[mark < -1300].mean() < 950
    assert error[(mark > -30) & (coverage > 0)].mean() < 90


def test_current_remove_preserves_floor_and_shadow_across_brush_widths():
    y, x = np.indices((500, 720))
    floor = y > 230 + .13*x
    depth = y - (267 + .15*x + .00033*(x-350)**2)
    grain = np.random.default_rng(41092).normal(0, 360, x.shape)
    paper = 25000 + 17*x + 8*y + grain + 6900*floor - 11500*np.exp(-(depth/16)**4)
    clean = (paper[..., None] + [0, 3800, 5800]).astype(np.uint16)
    intensity = np.maximum(0, 1 - np.hypot((x-354)/58, (y-300)/42))**.8
    damaged = (clean + intensity[..., None] * [18000, 24000, 26000]).clip(0, 65535).astype(np.uint16)
    surfaces = {"floor": 65535 * floor, "shadow": 65535 * (abs(depth) < 17)}
    target = intensity > 0
    previous = np.abs(damaged[target].astype(np.float32) - clean[target]).mean()
    errors = []
    for d, dx in ((266, 0), (270, -2), (274, 2), (278, 0)):
        op = _edge_edit([[354+dx, 300]], d/2, general_remove.STABLE_CLASSIC)
        result = clean_regions(damaged, np.zeros_like(x, dtype=np.uint16), surfaces, op)
        touched = remove_coverage(x.shape, op["strokes"], explicit_closure=True) > 0
        np.testing.assert_array_equal(result[~touched], damaged[~touched])
        errors.append(np.abs(result[target].astype(np.float32) - clean[target]).mean() / previous)
        assert np.max(np.abs(result[~target].astype(np.int32) - clean[~target])) < 800
    assert max(errors) < .25
    assert np.ptp(errors) < .10


def test_transparent_tint_preserves_thread_phase_and_rejects_opaque_paint():
    from StudioBackdrop.app.remove_stains import recover_soft_tint

    y, x = np.indices((166, 184))
    weave = 10*np.cos(1.3*x+.11*y) + 7*np.cos(1.9*y) + 3*np.sin(x*.19-y*.12)
    tone = 95 + .10*x - .04*y + weave
    source = tone[..., None] + [-18, 0, 32]
    tint = np.exp(-((x-95)**2/23**2 + (y-89)**2/17**2)) * np.array([1.])
    damaged = np.rint((source + tint[..., None] * [33, 22, -29]) * 257).astype(np.uint16)
    component = np.hypot(x-95, y-89) <= 49
    distance = cv.distanceTransform((~component).view(np.uint8), cv.DIST_L2, 5)
    repaired = recover_soft_tint(damaged, component, ~component, distance)
    assert repaired is not None
    error = abs(damaged[component] / 257 - source[component]).mean()
    assert abs(repaired / 257 - source[component]).mean() < .5 * error

    opaque = damaged.copy()
    opaque[tint > .5] = [39000, 30000, 10000]
    assert recover_soft_tint(opaque, component, ~component, distance) is None


@pytest.mark.parametrize("radius", [8, 42])
def test_current_remove_repairs_backdrop_line_beside_protected_subject(radius):
    y, x = np.indices((500, 720))
    silhouette = np.sqrt(((x-231)/106)**2 + ((y-235)/158)**2)
    matte = np.rint(np.clip((1.035 - silhouette)*15, 0, 1)*65535).astype(np.uint16)
    grain = np.random.default_rng(41092).normal(0, 360, x.shape)
    paper = 25000 + 17*x + 8*y + grain
    paper -= 18000 * matte / 65535
    clean = (paper[..., None] + [0, 3800, 5800]).astype(np.uint16)
    damaged = clean.copy()
    cv.line(damaged, (267, 240), (395, 267), (52000, 1850, 3200), 2)
    edit = _edge_edit([[267, 240], [395, 267]], radius, general_remove.STABLE_CLASSIC)
    edit["protect_subject"] = True
    output = clean_regions(damaged, matte, {}, edit)
    target = np.any(damaged != clean, axis=2) & (matte == 0)
    assert np.max(abs(output[target].astype(np.int32) - clean[target])) < 1800
    touched = (remove_coverage(x.shape, edit["strokes"], explicit_closure=True) > 0) & (matte == 0)
    np.testing.assert_array_equal(output[~touched], damaged[~touched])


@pytest.mark.parametrize("grazes_subject", [False, True])
def test_remove_restores_fine_photo_grain_on_a_long_frame_edge_stroke(monkeypatch, grazes_subject):
    height, width = 2420, 650
    y, x = np.ogrid[:height, :width]
    noise = np.random.default_rng(42).normal(0, 410, (height, width)).astype(np.float32)
    grain = cv.GaussianBlur(noise, (0, 0), .63)
    tone = 27500 + 7*x + 5*y + grain
    original = (tone[..., None] + [0, 300, 1000]).astype(np.uint16)
    damaged = original.copy()
    damaged[90:107, 2:9] += 7200

    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    operation = _edge_edit([[5, 28], [150, height - 90]], 162, general_remove.engine())
    if grazes_subject:
        subject = (y > height - 250) & (x > 225)
        matte = subject.astype(np.uint16) * 65535
        damaged[subject] -= 5000
        repaired = clean_regions(damaged, matte, {}, operation)
        paint = remove_coverage(damaged.shape[:2], operation["strokes"], explicit_closure=True)
        legacy = clean_regions(damaged, matte, {}, {**operation, "remove_engine": general_remove.RECONSTRUCT_CLASSIC})
        np.testing.assert_array_equal(repaired[subject], legacy[subject])
        np.testing.assert_array_equal(repaired[paint == 0], damaged[paint == 0])
    else:
        repaired, paint = _edge_replay(damaged, operation)
    interior = (paint == 1) & (y > 160) & (y < height - 180) & (x < 160)

    def fine(image):
        green = image[..., 1].astype(np.float32)
        return green - cv.GaussianBlur(green, (0, 0), 1.15)

    assert np.mean(abs(repaired[90:107, 2:9].astype(np.float32) - original[90:107, 2:9])) < 2100
    assert .80 < fine(repaired)[interior].std() / fine(original)[interior].std() < 1.20


def test_remove_restores_grain_when_a_sharp_feature_is_nearby(monkeypatch):
    height, width = 330, 340
    y, x = np.ogrid[:height, :width]
    noise = np.random.default_rng(42).normal(0, 410, (height, width)).astype(np.float32)
    grain = cv.GaussianBlur(noise, (0, 0), .63)
    tone = 27500 + 7*x + 5*y + grain
    original = (tone[..., None] + [0, 300, 1000]).astype(np.uint16)
    original[65:77, 151:162] += 13000
    damaged = original.copy()
    damaged[88:102, 100:105] += 6000

    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    operation = _edge_edit([[100, 40], [102, 282]], 34, general_remove.engine())
    repaired, paint = _edge_replay(damaged, operation)
    core = (paint == 1) & (x > 76) & (x < 124) & (y > 120) & (y < 295)
    for sigma in (.65, 1.4):
        strengths = []
        for image in (original, repaired):
            light = image[..., 1].astype(np.float32)
            fine = light - cv.GaussianBlur(light, (0, 0), sigma)
            strengths.append(fine[core].std())
        assert .8 < strengths[1] / strengths[0] < 1.2
    assert np.mean(abs(repaired[88:102, 100:105].astype(np.float32) - original[88:102, 100:105])) < 500


@pytest.mark.parametrize("right_edge", [False, True])
def test_wide_edge_remove_keeps_slanted_blue_sweep(right_edge, monkeypatch):
    y, x = np.indices((420, 740))
    if right_edge:
        x = x[:, ::-1]
    seam = 247 - .36 * x
    floor = .5 * (1 + np.tanh((y - seam) / 18))
    lighting = 6 * x + 3 * y
    grain = np.random.default_rng(939).normal(0, 290, y.shape)
    clean = np.rint(np.array([5000, 15000, 22000]) + (lighting + grain)[..., None]
                    + floor[..., None] * [21000, 19300, 18000]).astype(np.uint16)
    damaged = clean.copy()
    damaged[(215 <= y) & (y < 235) & (x < 42)] += 4600
    edge = 739 if right_edge else 0
    way_in = 621 if right_edge else 118
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    result, paint = _edge_replay(damaged, _edge_edit([[edge, 240], [way_in, 219]], 150,
                                                    general_remove.engine()))
    core = (x < 15) & (abs(y - seam) < 30) & (paint == 1)
    expected_tone = cv.GaussianBlur(clean[..., 1].astype(np.float32), (0, 0), 2)
    actual_tone = cv.GaussianBlur(result[..., 1].astype(np.float32), (0, 0), 2)
    mid_tone = 15000 + 3 * 247 + 19300 / 2
    observed_crossing = np.flatnonzero(actual_tone[170:300, edge] > mid_tone)[0] + 170
    assert abs(observed_crossing - 247) <= 4
    assert abs(actual_tone[core] - expected_tone[core]).mean() < 800
    detail = result[..., 1].astype(np.float32) - actual_tone
    assert 160 < detail[core].std() < 450

    old_result, _ = _edge_replay(damaged, _edge_edit([[edge, 240], [way_in, 219]], 150,
                                                     general_remove.GRAIN_CLASSIC))
    interior = [[360, 150], [415, 143]]
    old_interior, _ = _edge_replay(damaged, _edge_edit(interior, 60, general_remove.GRAIN_CLASSIC))
    new_interior, _ = _edge_replay(damaged, _edge_edit(interior, 60, general_remove.engine()))
    np.testing.assert_array_equal(new_interior, old_interior)

    from StudioBackdrop.app import remove_edge

    monkeypatch.setattr(remove_edge, "frame_profile", lambda *_: pytest.fail("Old replay used a new profile"))
    replay, _ = _edge_replay(damaged, _edge_edit([[edge, 240], [way_in, 219]], 150,
                                                 general_remove.GRAIN_CLASSIC))
    np.testing.assert_array_equal(replay, old_result)


@pytest.mark.parametrize("turn", [1, 3])
def test_small_remove_on_horizontal_frame_edge_keeps_sweep(turn):
    y, x = np.indices((490, 650))
    lighting = 4 * x + 5 * y + np.random.default_rng(17).normal(0, 180, y.shape)
    sweep = .5 + .5 * np.tanh((y - 240 + .11 * x) / 8)
    clean = np.rint(lighting[..., None] + [3000, 12000, 17000]
                    + sweep[..., None] * [19000, 13700, 12200]).astype(np.uint16)
    defect = (x < 12) & (abs(y - 238) < 11)
    damaged = clean.copy()
    damaged[defect] += 12000
    center = [240, 637] if turn == 1 else [249, 12]

    result, _ = _edge_replay(np.rot90(damaged, turn),
                             _edge_edit([center], 45, general_remove.FRAME_PROFILE_CLASSIC))
    corrected = np.rot90(result, -turn).astype(np.float32)
    assert abs(corrected[defect] - clean[defect]).mean() < 1500


def test_edge_profile_does_not_transfer_shadow_as_texture():
    y, x = np.indices((490, 650))
    seam = 240 + .06 * x
    lighting = 4 * x + 5 * y + np.random.default_rng(17).normal(0, 180, y.shape)
    sweep = .5 + .5 * np.tanh((y - seam) / 16)
    shadow = 8300 * np.exp(-((y - seam - 50) / 13)**4)
    clean = np.rint((lighting - shadow)[..., None] + [3000, 12000, 17000]
                    + sweep[..., None] * [19000, 13700, 12200]).astype(np.uint16)
    damaged = clean.copy()
    damaged[(x < 12) & (abs(y - 238) < 11)] += 12000

    edit = _edge_edit([[92, 215], [6, 263]], 135, general_remove.FRAME_PROFILE_CLASSIC)
    result, paint = _edge_replay(damaged, edit)
    measured = cv.GaussianBlur(result.astype(np.float32), (0, 0), 2)
    expected = cv.GaussianBlur(clean.astype(np.float32), (0, 0), 2)
    error = abs(measured - expected)
    plain = (x < 110) & (paint == 1) & (abs(y - seam) > 37) & (shadow < 30)
    dark = (x < 110) & (paint == 1) & (shadow > 4300)
    assert np.quantile(error[plain], .95) < 650
    assert np.quantile(error[dark], .95) < 1900


@pytest.mark.parametrize("offset", [0, 8, 16])
@pytest.mark.parametrize(
    ("center_x", "defect_x", "defect_radius", "rim_limit", "defect_limit"),
    [
        pytest.param(58, 28, 25, 450, 2050, id="crossing"),
        pytest.param(130.4, 42, 20, 1300, 2300, id="tangent"),
        pytest.param(147.4, 45, 16, 450, 1500, id="17px-gap"),
    ],
)
def test_edge_ramp_remove_stays_seamless_after_small_vertical_shift(
    offset, center_x, defect_x, defect_radius, rim_limit, defect_limit, monkeypatch,
):
    y, x = np.indices((650, 750))
    seam = 330 + .10 * x + 4 * np.exp(-x / 95)
    width = 12 + 12 * np.exp(-x / 100)
    ramp = .5 + .5 * np.tanh((y - seam) / width)
    lighting = 4 * x + 8 * y + 2200 * np.exp(-x / 110)
    grain = np.random.default_rng(98).normal(0, 170, x.shape)
    clean = np.rint((lighting + grain)[..., None] + [4000, 10000, 15000]
                    + ramp[..., None] * [20000, 23000, 23500]).astype(np.uint16)
    defect = ((x - defect_x) / defect_radius)**2 + ((y - 347) / 15)**2 < 1
    damaged = clean.copy()
    damaged[defect] += np.array([2000, 4500, 5200], dtype=np.uint16)
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    result, paint = _edge_replay(damaged, _edge_edit([[center_x, 312 + offset]], 130,
                                                     general_remove.engine()))
    delta = result[..., 1].astype(np.float32) - clean[..., 1]
    tone_error = cv.GaussianBlur(delta, (0, 0), 3)
    depth = cv.distanceTransform((paint > 0).view(np.uint8), cv.DIST_L2, 5)
    rim = (depth > 1) & (depth < 17)
    directional_error = (cv.GaussianBlur(tone_error, (0, 0), 12, sigmaY=1.5)
                         - cv.GaussianBlur(tone_error, (0, 0), 12))
    if center_x > 130:
        assert np.count_nonzero(paint[:, 0]) < 16
    if center_x > 145:
        assert np.flatnonzero(np.any(paint > 0, axis=0))[0] == 17
    assert np.quantile(abs(tone_error[rim]), .95) < rim_limit
    assert np.quantile(abs(directional_error[depth > 3]), .95) < 400
    assert np.quantile(abs(tone_error[defect]), .95) < defect_limit
