import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.general_remove import BACKGROUND_CLASSIC, SURFACE_CLASSIC
from StudioBackdrop.app.masks import remove_coverage
from StudioBackdrop.app.quick_render import _read_working, render_regions


def scene():
    y, x = np.mgrid[:920, :1120]
    rng = np.random.default_rng(103902)
    grain = cv.GaussianBlur(rng.standard_normal(x.shape, dtype=np.float32), (0, 0), .61)
    grain *= 1250 / grain.std()
    color = rng.normal(0, 250, (*x.shape, 3))
    expected = np.rint((33000 + 7*x + 4*y + grain)[..., None] + color +
                       [0, 400, 1100]).astype(np.uint16)
    return y, x, expected


def stroke(points, radius, *, erase=False, loop=False):
    return dict(points=points, radius=radius, strength=100, softness=0, erase=erase, closed_loop=loop)


def replay(image, matte, *strokes, protect=False, surfaces=None, engine=SURFACE_CLASSIC):
    surfaces = surfaces or {}
    edit = dict(kind="remove_background", smart_remove=True, strokes=strokes,
                remove_engine=engine, protect_subject=protect)
    result = clean_regions(image, matte, surfaces, edit)
    base = dict(rgb=image, matte=matte, surfaces=surfaces)
    patches = render_regions(base, edit, 2)["patches"]
    h, w = matte.shape
    preview, alpha = _read_working(base, patches, (0, 0, w, h))
    np.testing.assert_array_equal(preview, result)
    np.testing.assert_array_equal(alpha, matte)
    painted = remove_coverage(matte.shape, strokes, explicit_closure=True) > 0
    unchanged = ~painted | ((matte > 0) if protect else False)
    np.testing.assert_array_equal(result[unchanged], image[unchanged])
    return result


def test_broad_corner_corrects_shadow_without_replacing_grain():
    y, x, expected = scene()
    darkness = 13400 * np.exp(-((x-12)/220)**2 - ((y-18)/160)**2)
    image = np.rint(expected - darkness[..., None]).astype(np.uint16)
    matte = np.zeros_like(x, np.uint16)
    result = replay(image, matte, stroke([(0, 0), (114, 78)], 388))
    corner = np.s_[18:185, 18:234]
    before = np.abs(image[corner].astype(np.float32) - expected[corner]).mean()
    after = np.abs(result[corner].astype(np.float32) - expected[corner]).mean()
    assert after < before * .27

    first = result[corner][..., 1].astype(np.float32)
    reference = expected[corner][..., 1].astype(np.float32)
    first -= cv.GaussianBlur(first, (0, 0), 2.5)
    reference -= cv.GaussianBlur(reference, (0, 0), 2.5)
    assert np.corrcoef(first.ravel(), reference.ravel())[0, 1] > .995


def test_broad_outline_preserves_subject_and_eraser_with_sensor_noise():
    y, x, expected = scene()
    matte = (((x-343)/62)**2 + ((y-427)/133)**2 < 1).astype(np.uint16) * 65535
    darkness = 10500 * np.exp(-((x-671)/126)**2 - ((y-478)/95)**2)
    image = np.rint(expected - darkness[..., None]).astype(np.uint16)
    image[matte != 0] = [12500, 2900, 7400]
    angles = np.linspace(0, 2*np.pi, 140)
    outline = list(zip(536 + 378*np.cos(angles), 463 + 331*np.sin(angles)))
    result = replay(image, matte, stroke(outline, 2.5, loop=True),
                    stroke([(540, 514)], 25, erase=True), protect=True)
    np.testing.assert_array_equal(result[503:525, 529:551], image[503:525, 529:551])
    error = abs(result.astype(np.int32) - expected)
    assert error[417:550, 619:753].mean() < 1250


@pytest.mark.parametrize("radius", [5, 52])
def test_broad_stroke_still_removes_a_bright_opaque_mark(radius):
    y, x, expected = scene()
    hit = (x - 660)**2 + (y - 466)**2 < radius**2
    image = expected.copy()
    image[hit] += 14500
    matte = np.zeros_like(x, np.uint16)
    result = replay(image, matte, stroke([(325, 460), (870, 460)], 345))
    error = abs(result[hit].astype(np.int32) - expected[hit])
    assert error.mean() < 3200
    core = (x - 660)**2 + (y - 466)**2 < (radius - 2)**2
    def grain_pixels(image):
        green = image[..., 1].astype(np.float32)
        return (green - cv.GaussianBlur(green, (0, 0), 2.5))[core]

    assert .8 < grain_pixels(result).std() / grain_pixels(expected).std() < 1.25



@pytest.mark.parametrize("subject_xy, blur, tilt", [((457, 421), (130, 103), .09),
                                                  ((526, 519), (142, 122), -.16)])
def test_remove_reaches_shifted_protected_edge_and_keeps_thin_contact_shadow(subject_xy, blur, tilt):
    y, x, clean = scene()
    sx, sy = subject_xy
    subject = ((x-sx)/58)**2 + ((y-sy)/119)**2 <= 1
    matte = subject.astype(np.uint16) * 65535
    cast = 8200 * np.exp(-((y-(sy + 96 + tilt*(x-sx))) / 9)**2)
    cast *= np.clip((sx - x) / 95, 0, 1) * np.exp(-((x-sx)/300)**2)
    expected = np.rint(clean - cast[..., None]).astype(np.uint16)
    expected[subject] = (12800, 7100, 4800)
    defect = 10800 * np.exp(-((x-(sx+146))/blur[0])**2 - ((y-(sy+24))/blur[1])**2)
    source = np.rint(expected - (defect * ~subject)[..., None]).astype(np.uint16)
    stroke_record = stroke([(sx+135, sy-24), (sx+182, sy+46)], 325)
    old = replay(source, matte, stroke_record, protect=True, engine=BACKGROUND_CLASSIC)
    new = replay(source, matte, stroke_record, protect=True)

    separation = cv.distanceTransform((~subject).view(np.uint8), cv.DIST_L2, 5)
    boundary = (separation > 0) & (separation <= 45) & (x > sx + 45) & (defect > 2100)
    old_error = np.abs(old[boundary].astype(np.float32) - expected[boundary]).mean()
    new_error = np.abs(new[boundary].astype(np.float32) - expected[boundary]).mean()
    assert new_error < .44 * old_error
    contact = (cast > 1800) & (x < sx - 85) & ~subject
    assert np.abs(new[contact].astype(np.float32) - expected[contact]).mean() < 540


@pytest.mark.parametrize("erase_radius, offset", [(16, -35), (37, 42)])
def test_broad_outline_tightens_transition_next_to_unchanged_erasure(erase_radius, offset):
    y, x, expected = scene()
    darkness = 11200 * np.exp(-((x-650)/140)**2 - ((y-478)/92)**2)
    original = np.rint(expected - darkness[..., None]).astype(np.uint16)
    matte = np.zeros_like(x, np.uint16)
    angles = np.linspace(0, 2*np.pi, 140)
    outline = list(zip(568 + 384*np.cos(angles), 457 + 330*np.sin(angles)))
    strokes = (stroke(outline, 2.5, loop=True), stroke([(650 + offset, 503)], erase_radius, erase=True))
    result = replay(original, matte, *strokes)
    aperture = (x-650-offset)**2 + (y-503)**2 < (erase_radius - 1)**2
    np.testing.assert_array_equal(result[aperture], original[aperture])
    radius = np.hypot(x - 650 - offset, y - 503)
    annulus = (radius >= erase_radius+4) & (radius < erase_radius+22)
    error = np.abs(result[annulus].astype(np.float32) - expected[annulus]).mean()
    assert error < 850


def test_broad_remove_still_repairs_isolated_dust_beside_the_protected_edge():
    y, x, expected = scene()
    subject = ((x - 492) / 64)**2 + ((y - 472) / 155)**2 <= 1
    matte = subject.astype(np.uint16) * 65535
    expected[subject] = (12700, 6100, 8000)
    darkness = 10300 * np.exp(-((x - 647) / 145)**2 - ((y - 498) / 108)**2)
    source = np.rint(expected - (darkness * ~subject)[..., None]).astype(np.uint16)
    dust = np.s_[444:447, 579:582]
    source[dust] -= 15500
    result = replay(source, matte, stroke([(625, 486), (676, 522)], 345), protect=True)
    assert np.abs(result[dust].astype(np.float32) - expected[dust]).mean() < 3300


@pytest.mark.parametrize("points", [[(109, 465)], [(382, 470), (-22, 464)]])
def test_seam_repair_preserves_floor_break_and_continuing_cast_shadow(points):
    from StudioBackdrop.app.general_remove import SEAM_CLASSIC

    y, x = np.mgrid[:830, :1070]
    seam_height = 451 + .075 * x
    blend = np.clip((y - seam_height + 10) / 20, 0, 1)
    wall = np.array([9200, 14500, 19600])
    floor = np.array([22500, 32200, 37000])
    shade = 12500 * np.exp(-(((y - 626 - .14 * x) / 19) ** 4))
    expected = np.rint(wall + blend[..., None] * (floor - wall) - shade[..., None]).astype(np.uint16)
    mark = 12500 * np.exp(-(((x - 103) / 37) ** 2 + ((y - 455) / 53) ** 2))
    source = np.rint(expected + mark[..., None]).astype(np.uint16)
    matte = np.zeros_like(x, np.uint16)
    result = replay(source, matte, stroke(points, 193), engine=SEAM_CLASSIC)
    difference = np.abs(result.astype(np.int32) - expected)
    mark_core = (mark > 4900)
    assert difference[mark_core].mean() < .35 * mark[mark_core].mean()
    seam = (abs(y - seam_height) < 12) & (mark < 120)
    shadow = shade > 3600
    assert difference[seam].max() < 650
    assert difference[shadow].max() < 650


def test_seam_reconstruction_defers_textured_surfaces():
    from StudioBackdrop.app.remove_seam import reconstruct

    y, x = np.mgrid[:580, :700]
    tile = ((x // 8 + y // 8) % 2) * 8000
    rgb = np.repeat((13000 + tile + 17000 * (y > 290))[..., None], 3, axis=2).astype(np.uint16)
    painted = (x - 115) ** 2 + (y - 280) ** 2 < 178 ** 2
    assert reconstruct(rgb, painted, ~painted, np.ones_like(painted)) is None
