import os
import struct
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile as tif
from PIL import Image

from . import color


@dataclass
class Photo:
    rgb: np.ndarray
    icc: bytes
    tags: dict
    dpi: tuple
    embedded: bool


def orient(x, k):
    if k >= 5:
        x = x.swapaxes(0, 1)
    if k in (2, 3, 6, 7):
        x = x[:, ::-1]
    if k in (3, 4, 7, 8):
        x = x[::-1]
    return np.ascontiguousarray(x)


def read(path, input_profile=None):
    with Image.open(path) as im:
        if im.mode not in ("RGB", "L", "I;16"):
            raise ValueError(
                "Supply flattened RGB or grayscale. Convert CMYK and flatten transparency first."
            )
        ex = im.getexif()
        k = ex.get(274, 1)
        tags = {
            i: str(ex[i])
            for i in (271, 272, 305, 306, 315, 33432)
            if i in ex and i != 305
        }
        p = im.info.get("icc_profile")
        dpi = im.info.get("dpi", (300, 300))
        if im.format == "TIFF":
            with tif.TiffFile(path) as tf:
                page = tf.pages[0]
                if len(tf.pages) != 1:
                    raise ValueError("Flatten multi-page TIFF before processing")
                x = page.asarray()
                if page.planarconfig == 2:
                    x = x.transpose(1, 2, 0)
                if 34675 in page.tags:
                    p = page.tags[34675].value
        elif im.format == "PNG":
            x = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
            if x.ndim == 3:
                x = x[..., ::-1]
        elif im.format == "JPEG":
            x = np.array(im)
        else:
            raise ValueError("Expected JPEG, TIFF or PNG")
    if x.ndim == 2:
        x = np.repeat(x[..., None], 3, axis=2)
    if x.dtype not in (np.uint8, np.uint16) or x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("Expected uint8/uint16 RGB")
    return Photo(
        orient(x, k),
        color.profile(input_profile, p or color.srgb()),
        tags,
        dpi,
        bool(p),
    )


def mask(path, shape):
    a = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_UNCHANGED)
    if (
        a is None
        or a.ndim != 2
        or a.shape != shape
        or a.dtype not in (np.uint8, np.uint16)
    ):
        raise ValueError(f"{path}: expected grayscale mask of shape {shape}")
    return a.astype(np.float32) / np.iinfo(a.dtype).max


def chunk(key, data):
    return (
        struct.pack(">I", len(data))
        + key
        + data
        + struct.pack(">I", zlib.crc32(key + data))
    )


def write(path, rgb, icc, photo, compression="deflate", metadata="safe"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tags = {
        i: v
        for i, v in photo.tags.items()
        if metadata == "preserve-compatible"
        or (metadata == "safe" and i in [306, 315, 33432])
    }
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        if path.suffix.lower() == ".png":
            if compression == "lzw":
                raise ValueError("PNG supports deflate or none")
            data = cv.imencode(
                ".png",
                rgb[..., ::-1],
                [cv.IMWRITE_PNG_COMPRESSION, 0 if compression == "none" else 4],
            )[1].tobytes()
            extra = chunk(b"iCCP", b"RGB\0\0" + zlib.compress(icc))
            if metadata != "none":
                extra += chunk(
                    b"pHYs",
                    struct.pack(">IIB", *(round(v / 0.0254) for v in photo.dpi), 1),
                )
            for i, v in tags.items():
                extra += chunk(
                    b"tEXt", str(i).encode() + b"\0" + v.encode("latin1", "replace")
                )
            tmp.write_bytes(data[:33] + extra + data[33:])
        else:
            tif.imwrite(
                tmp,
                rgb,
                photometric="rgb",
                iccprofile=icc,
                compression=None if compression == "none" else compression,
                metadata=None,
                software=False,
                resolution=photo.dpi if metadata != "none" else None,
                extratags=[
                    (i, "s", 0, v.encode("ascii", "replace"), False)
                    for i, v in tags.items()
                ],
            )
        check = read(tmp)
        if (
            not check.embedded
            or check.icc != icc
            or check.rgb.dtype != np.uint16
            or not np.array_equal(rgb, check.rgb)
        ):
            raise OSError("Output verification failed")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
