"""Float RGB transforms using the LittleCMS bundled with imagecodecs."""

import io
from functools import lru_cache
from pathlib import Path

import imagecodecs
import numpy as np
from PIL import ImageCms


def srgb():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def profile(name, default):
    if not name or name == "source":
        return default
    return srgb() if name == "srgb" else Path(name).read_bytes()


def is_srgb(p):
    return (
        "srgb"
        in ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(p))).lower()
    )


def decode(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def encode(x):
    return np.where(
        x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0) ** (1 / 2.4) - 0.055
    )


@lru_cache(maxsize=1)
def linear_srgb():
    return imagecodecs.cms_profile("linearrgb")


def convert(rgb, p, inverse=False):
    if is_srgb(p):
        return encode(rgb) if inverse else decode(rgb)
    linear = linear_srgb()
    source, target = (linear, p) if inverse else (p, linear)
    return imagecodecs.cms_transform(
        np.ascontiguousarray(rgb, dtype=np.float32),
        source,
        target,
        colorspace="rgb",
        outcolorspace="rgb",
        intent=1,  # Relative colorimetric.
    )


def convert_bands(rgb, profile, inverse=False):
    """Apply the same pointwise ICC transform in independent, bounded row bands."""
    if rgb.shape[0] * rgb.shape[1] < 1_000_000 or is_srgb(profile):
        return convert(rgb, profile, inverse)
    from concurrent.futures import ThreadPoolExecutor

    result = np.empty_like(rgb, dtype=np.float32)
    def apply(y):
        rows = slice(y, y + 256)
        result[rows] = convert(rgb[rows], profile, inverse)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(apply, range(0, len(rgb), 256)))
    return result


def render_inputs(rgb, profile):
    normalized = rgb.astype("f") / np.iinfo(rgb.dtype).max
    linear = convert_bands(normalized, profile)
    if is_srgb(profile):
        return linear, normalized
    del normalized
    return linear, encode(linear.clip(0, 1))


def encode_master(linear, profile, pool):
    """Quantize ICC-transformed bands without another frame-sized float copy."""
    output = np.empty(linear.shape, np.uint16)

    def write_band(y):
        rows = slice(y, y + 192)
        encoded = convert(linear[rows], profile, True)
        if not np.isfinite(encoded).all():
            raise ValueError("Nonfinite output")
        clipped = np.count_nonzero((encoded < 0) | (encoded > 1))
        output[rows] = np.rint(encoded.clip(0, 1) * 65535)
        return clipped

    count = sum(pool.map(write_band, range(0, len(linear), 192)))
    return output, count / linear.size
