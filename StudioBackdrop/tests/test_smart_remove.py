import numpy as np
import pytest

from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.quick_render import render_regions


def backdrop(shape):
    y, x = np.indices(shape)
    values = 21000 + 16*x + 18*y + .028*(x - 220)**2 + .035*(y - 180)**2
    return np.rint(values[..., None] + [0, 140, 790]).astype(np.uint16)


def stroke(points, radius, *, erase=False):
    return {"points": points, "radius": radius, "erase": erase,
            "strength": 100, "softness": 0}


def edit(*strokes):
    return {"kind": "remove_background", "smart_remove": True, "strokes": list(strokes)}


@pytest.mark.parametrize("x,y", [(21, 29), (0, 0), (59, 27)])
def test_single_pixel_dab_replaces_entire_defect(x, y):
    expected = backdrop((56, 60))
    image = expected.copy()
    image[y, x] -= 8500
    matte = np.zeros(image.shape[:2], np.uint16)
    output = clean_regions(image, matte, {}, edit(stroke([(x, y)], .5)))
    assert np.max(abs(output[y, x].astype(int) - expected[y, x])) <= 10
    assert np.count_nonzero(np.any(output != image, axis=2)) == 1


def test_closed_remove_recovers_curvature_and_preserves_outside_and_subject():
    shape = (420, 470)
    y, x = np.indices(shape)
    expected = backdrop(shape)
    selected = ((x - 233) / 104)**2 + ((y - 207) / 87)**2 < 1
    image = expected.copy()
    image[selected] -= 7200
    subject = np.where((244 < x) & (x < 262) & (y > 230), 1000, 0).astype(np.uint16)
    image[subject > 0] = (13200, 10000, 15000)
    points = [(233 + 117*np.cos(a), 207 + 102*np.sin(a))
              for a in np.linspace(0, 2*np.pi, 81)]
    output = clean_regions(image, subject, {}, edit(stroke(points, 5)))
    error = abs(output.astype(np.int32) - expected)
    assert np.mean(error[selected & (subject == 0)]) < 55
    np.testing.assert_array_equal(output[subject > 0], image[subject > 0])
    np.testing.assert_array_equal(output[:, :105], image[:, :105])


def test_remove_preserves_a_measured_floor_edge():
    shape = (100, 130)
    y, x = np.indices(shape)
    floor = (y > 40 + x/9).astype(np.uint16) * 65535
    expected = backdrop(shape) + ((floor > 0) * 4100)[..., None]
    image = expected.astype(np.uint16)
    defect = np.hypot(x - 61, y - 47) < 8
    image[defect] -= 6100
    coverage = np.zeros(shape, np.uint16)
    output = clean_regions(image, coverage, {"floor": floor}, edit(stroke([(61, 47)], 11)))
    assert np.max(abs(output[defect].astype(int) - expected[defect])) <= 14


def test_erasure_and_contiguous_tiling_preserve_visible_repair():
    shape = (520, 920)
    y, x = np.indices(shape)
    expected = backdrop(shape)
    image = expected.copy()
    image[(abs(y - 256) < 3) & (x >= 35) & (x <= 858)] -= 10000
    matte = np.zeros(shape, np.uint16)
    operation = edit(stroke([(33, 256), (861, 256)], 7),
                     stroke([(515, 256)], 5, erase=True))
    whole = clean_regions(image, matte, {}, operation)
    rendered = render_regions({"rgb": image, "matte": matte, "surfaces": {}}, operation, 1)
    tiled = image.copy()
    for (x0, y0, x1, y1), (pixels, _) in rendered["patches"].items():
        tiled[y0:y1, x0:x1] = pixels
    np.testing.assert_array_equal(tiled, whole)
    np.testing.assert_array_equal(tiled[256, 513:518], image[256, 513:518])
    assert np.max(abs(tiled[256, 250:510].astype(int) - expected[256, 250:510])) < 26


def test_broad_stroke_preserves_existing_lighting_and_removes_a_mark_at_the_frame():
    shape = (940, 1100)
    y, x = np.indices(shape)
    # A soft reflected band curves across the floor and exits the frame.
    light = 30000 + 4*y + 8*x + 7300*np.exp(-((y - (575 - x/7))/175)**2)
    expected = np.rint(light[..., None] + [0, 145, 890]).astype(np.uint16)
    matte = np.zeros(shape, np.uint16)
    operation = edit(stroke([(776, 480), (930, 512)], 410))
    np.testing.assert_array_equal(clean_regions(expected, matte, {}, operation), expected)

    defect = ((x - 1075)/76)**2 + ((y - 515)/44)**2 < 1
    image = expected.copy()
    image[defect] -= 12000
    patched = clean_regions(image, matte, {}, operation)
    error = abs(patched.astype(np.int32) - expected)
    assert np.quantile(error[defect], .99) < 450
    np.testing.assert_array_equal(patched[:, :500], expected[:, :500])


def test_broad_loop_keeps_a_clean_gradient_and_handles_wide_and_one_pixel_marks():
    shape = (920, 980)
    y, x = np.indices(shape)
    light = 28000 + 12*x + 3200 * np.exp(-((y - 410 + x/9)/133)**2)
    expected = np.rint(light[..., None] + [0, 140, 790]).astype(np.uint16)
    matte = np.zeros(shape, np.uint16)
    outline = [(490 + 400*np.cos(a), 460 + 400*np.sin(a)) for a in np.linspace(0, 2*np.pi, 115)]
    operation = edit(stroke(outline, .5))
    np.testing.assert_array_equal(clean_regions(expected, matte, {}, operation), expected)

    defect = ((x - 490) / 300)**2 + ((y - 460) / 215)**2 < 1
    image = expected.copy()
    image[defect] -= 4500
    image[779, 560] = (image[779, 560].astype(int) + [7400, -7400, 0]).astype(np.uint16)
    patched = clean_regions(image, matte, {}, operation)
    error = abs(patched.astype(np.int32) - expected)
    assert np.mean(error[defect]) < 1200
    assert error[779, 560].max() < 30


@pytest.mark.parametrize("turns", range(4))
def test_wide_remove_restores_diffuse_shadow_at_each_frame_edge(turns):
    shape = (920, 1100)
    y, x = np.indices(shape)
    expected = np.rint((29000 + 9*x + 5*y)[..., None] + [0, 160, 870]).astype(np.uint16)
    shadow = 15500 * np.exp(-((y - 455 + .1*(x - 1099)) / 105)**2
                            - ((x - 1099) / 233)**2)
    image = expected - np.rint(shadow[..., None]).astype(np.uint16)
    image[612, 940] -= 11000
    coverage = np.zeros(shape, np.uint16)
    coverage[430:446, 818:830] = 65535
    image[coverage > 0] = (8400, 5400, 7300)

    def rotated(point):
        px, py = point
        height, width = shape
        for _ in range(turns):
            px, py = py, width - 1 - px
            height, width = width, height
        return px, py

    operation = edit(stroke([rotated((725, 455)), rotated((1099, 455))], 355))
    rotated_output = clean_regions(np.rot90(image, turns).copy(),
                                   np.rot90(coverage, turns).copy(), {}, operation)
    output = np.rot90(rotated_output, -turns)
    error = abs(output.astype(np.int32) - expected)
    assert np.quantile(error[393:523, -122:], .99) < 500
    # The gradient changes continuously across the reconstructed area,
    # including where the shadow approaches the painted outline.
    vertical_step = abs(np.diff(output[:, -100:, 0].astype(np.int32), axis=0))
    assert vertical_step.max() < 120
    assert error[612, 940].max() < 500
    np.testing.assert_array_equal(output[coverage > 0], image[coverage > 0])
    np.testing.assert_array_equal(output[:, :250], image[:, :250])


def test_wide_remove_restores_a_fully_painted_interior_shadow():
    height, width = 920, 1100
    y, x = np.indices((height, width))
    expected = np.rint((31200 + 8*x + 4*y)[..., None] + [0, 140, 670]).astype(np.uint16)
    shadow = 14500 * np.exp(-((x - 550) / 156)**2 - ((y - 466) / 98)**2)
    image = expected - np.rint(shadow[..., None]).astype(np.uint16)
    coverage = np.zeros((height, width), np.uint16)
    operation = edit(stroke([(440, 464), (660, 464)], 345))
    output = clean_regions(image, coverage, {}, operation)
    error = abs(output.astype(np.int32) - expected)
    assert np.quantile(error[381:551, 457:643], .99) < 500
    assert abs(np.diff(output[..., 0].astype(np.int32), axis=0)).max() < 120
    np.testing.assert_array_equal(output[:110], image[:110])
