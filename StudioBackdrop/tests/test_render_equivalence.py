"""Exact comparisons for the parallel desktop path."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import cv2 as cv
import imagecodecs
import numpy as np
import pytest

from studio_backdrop import backdrop, color, grain, matting
from studio_backdrop.utils import tiles
from StudioBackdrop.app import selection_queue


@pytest.mark.parametrize("shape", [(320,320), (191,141), (35,43)])
def test_wall_closing_matches_full_ellipse(shape):
    image = np.random.default_rng(11).normal(size=(*shape, 3)).astype("f")
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (145, 77))
    np.testing.assert_array_equal(backdrop._ellipse_close(image,kernel),
                                  cv.morphologyEx(image, cv.MORPH_CLOSE, kernel))


def test_band_color_conversion_matches_one_pass():
    profile = imagecodecs.cms_profile("adobergb")
    rgb = np.random.default_rng(11).random((1025, 999, 3), dtype=np.float32)
    x = color.convert(rgb, profile)
    np.testing.assert_array_equal(color.convert_bands(rgb,profile), x)
    encoded = color.convert(x,profile,True)
    with ThreadPoolExecutor(4) as pool:
        pixels, clipped = color.encode_master(x,profile,pool)
    np.testing.assert_array_equal(pixels, np.rint(encoded.clip(0,1)*65535).astype(np.uint16))
    assert clipped == ((encoded < 0) | (encoded > 1)).mean()


def test_async_grain_retains_poisson_sequence():
    args = SimpleNamespace(grain_mode="auto", grain_intensity=.85)
    estimate = np.eye(3)*.0001, .37, .00001, .00002
    before = np.random.default_rng(42).random((521, 244, 3), dtype=np.float32)
    after = before.copy()
    grain.add(before,estimate,args,42,{})
    with ThreadPoolExecutor(1) as pool:
        grain.add(after,estimate,args,42,{},samples_future=pool.submit(grain.samples,after.shape,42))
    np.testing.assert_array_equal(before,after)


def test_soft_edge_tile_matches_dense_color_recovery():
    rng = np.random.default_rng(7)
    image, bg = rng.random((2, 363, 427, 3), dtype=np.float32)
    alpha = np.clip((rng.random(image.shape[:2], dtype=np.float32)-.48)*25,0,1)
    expected = np.empty_like(image)
    for dst,roi,mid in tiles(alpha.shape,128,64):
        x,m = image[roi],alpha[roi]
        def nearest(sure):
            _, labels = cv.distanceTransformWithLabels((~sure).astype("uint8"),cv.DIST_L2,5,
                                                        labelType=cv.DIST_LABEL_PIXEL)
            return x[sure][labels-1]
        old, prior = nearest(m<=.01), nearest(m>=.99)
        t = m[...,None]
        mix = x*t + bg[roi]*(1-t)
        lam = .003+.04*(1-t)**2
        f = (t*(x-(1-t)*old)+lam*prior)/(t*t+lam)
        f = np.clip(f,np.minimum(x,prior)-.06,np.maximum(x,prior)+.06)
        mix += .8*t*(f-x)
        mix[m==1] = x[m==1]
        expected[dst] = mix[mid]
    with ThreadPoolExecutor(4) as pool:
        args = SimpleNamespace(tile_size=128,decontaminate=True,decontamination_strength=.8,
                               _analysis=SimpleNamespace(pool=pool))
        np.testing.assert_array_equal(matting.composite(image,bg,alpha,args),expected)
