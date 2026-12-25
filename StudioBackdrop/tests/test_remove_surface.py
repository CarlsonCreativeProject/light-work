"""Regression checks through the full native Remove replay path."""
import cv2 as cv
import numpy as np
import pytest

from StudioBackdrop.app import general_remove
from StudioBackdrop.app.cleanup import clean_regions
from StudioBackdrop.app.masks import remove_coverage


def _replay(rgb, points, radius, *, closed=False, subject=None, protect=False, engine=None):
    strokes = [dict(points=points, radius=radius, strength=100, closed_loop=closed)]
    edit = dict(kind="remove_background", smart_remove=True, protect_subject=protect,
                remove_engine=engine or general_remove.engine(), strokes=strokes)
    matte = np.zeros(rgb.shape[:2], np.uint16) if subject is None else subject
    paint = remove_coverage(matte.shape, strokes, explicit_closure=True)
    result = clean_regions(rgb, matte, {}, edit)
    untouched = (paint == 0) | (protect & (matte != 0))
    np.testing.assert_array_equal(result[untouched], rgb[untouched])
    return result, paint


@pytest.mark.parametrize("width", [1080, 1400])
def test_large_top_stroke_preserves_clean_gradient_and_color(width, monkeypatch):
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    y, x = np.ogrid[:930, :width]
    x = x / width
    luminance = 20000 + 2000*x + 2.1*y + 850*x*x + .001*y*y + x*y
    clean = np.rint(luminance[..., None] * [1., 1.04, 1.09] + [0, 1300, 3000]).astype("H")
    scuff = (abs(x - .52) < .041) & (abs(y - 119) < 19)
    damaged = clean.copy()
    damaged[scuff] += np.array([4800, 9200, 6800], np.uint16)
    result, paint = _replay(damaged, [[40, 37], [width-38, 41]], 404)
    error = result.astype(np.float32) - clean
    assert abs(error[scuff]).mean() < 550
    control = (paint == 1) & ~scuff
    assert np.quantile(abs(error[control]), .95) < 650
    assert abs(np.median((error[..., 1] - error[..., 0])[control])) < 160


def test_bottom_edge_removes_strip_without_a_grain_gap(monkeypatch):
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    shape = (720, 1660)
    y, x = np.ogrid[:shape[0], :shape[1]]
    noise = np.random.default_rng(22).normal(0, 360, shape).astype(np.float32)
    grain = cv.GaussianBlur(noise, (0, 0), .6)
    light = 31700 + 1.4*x - 2.5*y + 950*np.cos(x/650)
    clean = np.rint((light + grain)[..., None] + [0, 350, 1000]).astype("H")
    damaged = clean.copy()
    damaged[525:] //= 3
    result, paint = _replay(damaged, [[0, 685], [1659, 685]], 198)
    core = (paint == 1) & (y > 530)
    assert np.quantile(abs(result.astype(np.float32) - clean)[core], .95) < 1100

    def fine(image):
        channel = image[..., 1].astype(np.float32)
        return (channel - cv.GaussianBlur(channel, (0, 0), 1.2))[core]

    assert .78 < fine(result).std() / fine(clean).std() < 1.22


@pytest.mark.parametrize("diameter", [740, 760, 1080])
def test_curved_gradient_repairs_through_the_old_crop_size_cutoff(diameter, monkeypatch):
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    width, height = 1500, 1440
    y, x = np.ogrid[:height, :width]
    grain = np.random.default_rng(9927).standard_normal((height, width), dtype=np.float32) * 155
    u, v = (x - width / 2) / width, (y - height / 2) / height
    tone = (26800 + 4100*u - 2700*v + 4100*(v + .38*u)**2
            + 1900*np.tanh((v - .17 + .28*u) / .21) + grain)
    clean = np.stack((tone - 1700 + 850*u*v, tone + 4800 + 3500*u - 2000*v,
                      tone + 9600 - 1500*v), axis=2).round().astype(np.uint16)
    radius = np.hypot((x - 750)*1.21, (y - 700 + .15*(x - 750))*.84)
    stain = np.maximum(0, 1 - radius / (diameter * .32))**1.8
    damaged = np.rint(clean + stain[..., None]*[4700, 950, -900]).astype(np.uint16)
    result, paint = _replay(damaged, [[750, 700]], diameter / 2)
    error = result.astype(np.float32) - clean
    assert abs(error[stain > .15]).mean() < 340
    assert np.quantile(abs(error[(stain == 0) & (paint == 1)]), .95) < 650


def test_interior_loop_near_protected_subject_replays_with_local_grain(monkeypatch):
    monkeypatch.setattr(general_remove, "_model_available", lambda: False)
    height, width = 520, 670
    y, x = np.ogrid[:height, :width]
    grain = np.random.default_rng(15).normal(0, 420, (height, width)).astype(np.float32)
    grain = cv.GaussianBlur(grain, (0, 0), 1.6) + cv.GaussianBlur(grain, (0, 0), .65)
    subject = ((x - 472)/95)**2 + ((y - 233)/165)**2 < 1
    matte = subject.astype(np.uint16) * 65535
    lighting = 13500 + 1.9*x + 28*np.sqrt(y+1) + 950*np.tanh((x + .4*y - 405)/100)
    clean = np.rint((lighting + grain)[..., None] + [0, 350, 1530]).astype(np.uint16)
    clean[subject] = [42000, 36500, 26000]
    stain = ((x - 300)/26)**2 + ((y - 277)/14)**2 < 1
    damaged = clean.copy()
    damaged[stain] //= 2
    points = [[224, 200], [373, 190], [402, 292], [307, 354], [228, 318], [224, 200]]
    result, coverage = _replay(damaged, points, 24, closed=True, subject=matte, protect=True)
    assert np.all(coverage[stain] == 1)
    assert np.mean(abs(result[stain].astype(np.float32) - clean[stain])) < 500
    control = (x > 260) & (x < 360) & (y > 213) & (y < 310)

    def detail(rgb):
        light = rgb[..., 1].astype(np.float32)
        band = cv.GaussianBlur(light, (0, 0), 1.2) - cv.GaussianBlur(light, (0, 0), 9)
        return band[control].std()

    assert .76 < detail(result) / detail(clean) < 1.24


def test_saved_seam_match_replay_skips_new_surface_solver(monkeypatch):
    from StudioBackdrop.app import remove_surface

    y, x = np.ogrid[:290, :340]
    clean = np.rint((26000 + 2*x + 7*y)[..., None] + [0, 2100, 3400]).astype(np.uint16)
    damaged = clean.copy()
    damaged[92:108, 136:164] //= 2
    engine = general_remove.SEAM_MATCH_CLASSIC
    original, _ = _replay(damaged, [[150, 100]], 48, engine=engine)

    def unexpected(*args):
        pytest.fail("A saved seam-match edit used the scaled surface solver")

    monkeypatch.setattr(remove_surface, "reconstruct", unexpected)
    replayed, _ = _replay(damaged, [[150, 100]], 48, engine=engine)
    np.testing.assert_array_equal(replayed, original)
