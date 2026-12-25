"""Encode and verify deliveries from the full-resolution working TIFF."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
from struct import pack
from tempfile import NamedTemporaryFile
import zlib

import cv2
import imagecodecs
import numpy as np
import tifffile
from PIL import Image, TiffTags, features
from PIL.TiffImagePlugin import ImageFileDirectory_v2
from studio_backdrop import image_io

from . import apple_imageio

CODECS = {
    "tiff": ("TIFF", ".tif"),
    "jpeg": ("JPEG", ".jpg"),
    "png": ("PNG", ".png"),
    "heic": ("HEIC", ".heic"),
    "avif": ("AVIF", ".avif"),
    "jxl": ("JPEG XL", ".jxl"),
}
HOST_EXTENSIONS = {CODECS[key][1] for key in ("tiff", "jpeg", "png", "heic")}
DEFAULT_JPEG_QUALITY = 80
COLOR_SPACES = {
    "source": "Source ICC profile",
    "adobe_rgb": "Adobe RGB",
    "srgb": "sRGB",
}
TIFF_TEXT_TAGS = (271, 272, 315, 33432)
EXIF_IFD = 34665
# Reserve a neighboring slot because tifffile filters EXIF pointers in extratags.
_EXIF_SLOT = EXIF_IFD - 1
EXIF_CAPTURE_TYPES = {
    33434: TiffTags.RATIONAL,         # ExposureTime
    33437: TiffTags.RATIONAL,         # FNumber
    34855: TiffTags.SHORT,            # PhotographicSensitivity
    36867: TiffTags.ASCII,            # DateTimeOriginal
    36868: TiffTags.ASCII,            # DateTimeDigitized
    37377: TiffTags.SIGNED_RATIONAL,  # ShutterSpeedValue
    37378: TiffTags.RATIONAL,         # ApertureValue
    37380: TiffTags.SIGNED_RATIONAL,  # ExposureBiasValue
    37383: TiffTags.SHORT,            # MeteringMode
    37385: TiffTags.SHORT,            # Flash
    37386: TiffTags.RATIONAL,         # FocalLength
    41989: TiffTags.SHORT,            # FocalLengthIn35mmFilm
    42035: TiffTags.ASCII,            # LensMake
    42036: TiffTags.ASCII,            # LensModel
}
CAPTURE_TAGS = (*TIFF_TEXT_TAGS, *EXIF_CAPTURE_TYPES)


def _has_avif():
    return imagecodecs.AVIF.available and features.check("avif")


def host_reason(codec):
    if codec not in CODECS:
        return "Choose an available export format."
    if CODECS[codec][1] in HOST_EXTENSIONS:
        return None
    return f"{CODECS[codec][0]} import is not enabled without a verified Lightroom host configuration."


def unavailable_reason(codec, *, compression="none", lightroom=False):
    if codec not in CODECS:
        return "Choose an available export format."
    if codec == "jxl":
        return "JPEG XL requires a verified encoder that embeds and reads back the ICC profile."
    if codec == "heic" and (reason := apple_imageio.reason()):
        return reason
    if codec == "avif" and not _has_avif():
        return "AVIF requires both an AVIF encoder and an independent reader."
    if codec == "jpeg" and not features.check("jpg"):
        return "JPEG support is missing from Pillow."
    if codec == "tiff" and compression == "lzw" and not imagecodecs.LZW.available:
        return "TIFF LZW support is missing from imagecodecs."
    return host_reason(codec) if lightroom else None


def normalize(settings):
    codec = settings.get("codec", "tiff")
    if codec not in CODECS:
        raise ValueError(f"Unknown delivery format {codec!r}. Choose an available export format.")
    depths = (8, 16) if codec in ("tiff", "png") else (8,)
    bits = settings.get("bits", depths[-1])
    compression = settings.get("compression", "none")
    quality = settings.get("quality", DEFAULT_JPEG_QUALITY if codec == "jpeg" else 90)
    if type(bits) is not int or bits not in depths:
        raise ValueError(f"{CODECS[codec][0]} does not support this delivery bit depth.")
    if codec == "tiff" and compression not in ("none", "zip", "lzw"):
        raise ValueError("Unknown TIFF compression.")
    if type(quality) is not int or not 1 <= quality <= 100:
        raise ValueError("JPEG quality must be a whole number from 1 to 100.")
    normalized = dict(codec=codec, bits=bits, compression=compression if codec == "tiff" else "none",
                      quality=quality if codec == "jpeg" else 90)
    if "color_space" in settings:
        color_space = settings["color_space"]
        if not isinstance(color_space, str) or color_space not in COLOR_SPACES:
            raise ValueError(f"Unknown delivery color space {color_space!r}.")
        normalized["color_space"] = color_space
    return normalized


def _color_space(settings):
    default = "source" if settings["codec"] == "tiff" and settings["bits"] == 16 else "srgb"
    return settings.get("color_space", default)


def profile_label(settings):
    return COLOR_SPACES[_color_space(normalize(settings))]


def profile_reason(settings):
    if _color_space(normalize(settings)) == "adobe_rgb":
        try:
            imagecodecs.cms_profile_validate(_adobe_rgb())
        except (OSError, RuntimeError, ValueError):
            return "Adobe RGB requires a valid RGB ICC profile from Little CMS."
    return None


def summary(settings):
    codec, bits, compression, quality = (settings[key] for key in ("codec", "bits", "compression", "quality"))
    if codec == "tiff":
        format_label = f"{bits}-bit TIFF"
        if compression == "none":
            format_label = f"uncompressed {format_label}"
        else:
            format_label = f"{format_label} · {compression.upper()}"
        return f"{format_label} · {profile_label(settings)}"
    if codec == "jpeg":
        return f"JPEG · Quality {quality} · {profile_label(settings)}"
    return f"{bits}-bit {CODECS[codec][0]} · {profile_label(settings)}"


@lru_cache(maxsize=1)
def _srgb():
    return imagecodecs.cms_profile("srgb")


_SYSTEM_SRGB = Path("/System/Library/ColorSync/Profiles/sRGB Profile.icc")


@lru_cache(maxsize=1)
def _equivalent_system_srgb(profile):
    """Check the system profile in both directions at HEIC's 8-bit precision."""
    imagecodecs.cms_profile_validate(profile)
    info = imagecodecs.cms_info(profile)
    if info["colorspace"] != "rgb" or not info["ismatrixshaper"]:
        return False
    levels = np.linspace(0, 65535, 17, dtype=np.uint16)
    samples = np.stack(np.meshgrid(levels, levels, levels), axis=-1).reshape(1, -1, 3)
    for source, target in ((_srgb(), profile), (profile, _srgb())):
        converted = imagecodecs.cms_transform(
            samples, source, target, colorspace="rgb", intent=1, outdtype=np.uint16,
        )
        if np.abs(converted.astype(np.int32) - samples).max() > 128:
            return False
    return True


def profile_matches(codec, expected, observed):
    if observed == expected:
        return True
    # ImageIO on macOS 15 can substitute ColorSync's sRGB for Little CMS sRGB.
    if codec != "heic" or expected != _srgb() or not observed:
        return False
    try:
        return observed == _SYSTEM_SRGB.read_bytes() and _equivalent_system_srgb(observed)
    except (OSError, RuntimeError, ValueError):
        return False


@lru_cache(maxsize=1)
def _adobe_rgb():
    return imagecodecs.cms_profile("adobergb")


def _capture(path):
    with Image.open(path) as photo:
        exif = photo.getexif()
        nested = exif.get_ifd(EXIF_IFD)
        tags = {key: nested[key] for key in CAPTURE_TAGS if key in nested}
        tags.update({key: exif[key] for key in CAPTURE_TAGS if key in exif})
    return tags


def _exif(tags):
    exif = Image.Exif()
    for key in TIFF_TEXT_TAGS:
        if key in tags:
            exif[key] = tags[key]
    nested = {key: tags[key] for key in EXIF_CAPTURE_TYPES if key in tags}
    if nested:
        exif[EXIF_IFD] = nested
    return exif.tobytes()


def _attach_tiff_exif(path, tags):
    """Use Pillow's nested IFD serializer with absolute offsets in the TIFF."""
    directory = ImageFileDirectory_v2(group=EXIF_IFD)
    for key, dtype in EXIF_CAPTURE_TYPES.items():
        if key in tags:
            directory.tagtype[key] = dtype
            directory[key] = tags[key]

    if isinstance(path, BytesIO):
        path.seek(0)
    with tifffile.TiffFile(path, mode="r+") as tiff:
        slot = tiff.pages[0].tags[_EXIF_SLOT]
        stream = tiff.filehandle
        stream.seek(0, 2)
        if stream.tell() % 2:
            stream.write(b"\0")
        offset = stream.tell()
        stream.write(directory.tobytes(offset))
        stream.seek(slot.offset)
        stream.write(pack("<HHII", EXIF_IFD, TiffTags.LONG, 1, offset))


def inspect(path, codec):
    """Reopen a single delivery and report native samples and embedded metadata."""
    if codec not in CODECS:
        raise ValueError(f"Unknown delivery format {codec!r}. Choose an available export format.")
    if codec == "heic":
        path = BytesIO(apple_imageio.decode(path.read_bytes()))
    with Image.open(path) as im:
        expected_format = "TIFF" if codec == "heic" else CODECS[codec][0]
        if im.format != expected_format:
            raise ValueError(f"Output is not {CODECS[codec][0]}.")
        if getattr(im, "n_frames", 1) != 1:
            raise ValueError("Expected a single delivery image.")
        exif = im.getexif()
        orientation = exif.get(274, 1)
        profile = im.info.get("icc_profile")
        tags = {**exif, **exif.get_ifd(34665)}
        if "xmp" in im.info:
            tags["xmp"] = im.info["xmp"]
        if codec == "heic":
            if im.mode != "RGB" or im.tag_v2.get(258) != (8, 8, 8):
                raise ValueError("Expected an 8-bit RGB HEIC image.")
            pixels = np.asarray(im)
        elif codec == "tiff":
            pixels = tifffile.imread(path)
        elif codec == "png":
            raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.ndim != 3 or raw.shape[-1] != 3:
                raise ValueError("Could not reopen the RGB PNG.")
            pixels = raw[..., ::-1]
        else:
            pixels = np.asarray(im)
        return pixels, profile, orientation, tags


def _write(path, pixels, profile, tags, settings):
    codec = settings["codec"]
    if codec == "tiff":
        text_tags = [(key, "s", 0, str(tags[key]).encode("ascii", "replace"), False)
                     for key in TIFF_TEXT_TAGS if key in tags]
        has_exif = any(key in tags for key in EXIF_CAPTURE_TYPES)
        if has_exif:
            text_tags.append((_EXIF_SLOT, "I", 1, 0, False))
        tifffile.imwrite(
            path, pixels, photometric="rgb", metadata=None, iccprofile=profile,
            software=False, byteorder="<", bigtiff=False,
            compression={"none": None, "zip": "adobe_deflate", "lzw": "lzw"}[settings["compression"]],
            extratags=text_tags,
        )
        if has_exif:
            _attach_tiff_exif(path, tags)
    elif codec == "png":
        ok, data = cv2.imencode(".png", pixels[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4])
        if not ok:
            raise OSError("Could not encode the PNG.")
        data = data.tobytes()
        icc_name = COLOR_SPACES[_color_space(settings)].encode("ascii")
        icc = image_io.chunk(b"iCCP", icc_name + b"\0\0" + zlib.compress(profile))
        exif = image_io.chunk(b"eXIf", _exif(tags)[6:]) if tags else b""
        path.write_bytes(data[:33] + icc + exif + data[33:])
    elif codec == "heic":
        # Supply only the oriented pixels, selected ICC and allowed capture tags.
        with BytesIO() as tiff:
            _write(tiff, pixels, profile, tags, {**settings, "codec": "tiff", "compression": "none"})
            path.write_bytes(apple_imageio.encode(tiff.getvalue()))
    elif codec == "avif":
        # The identity matrix keeps RGB samples exact. This API exposes ICC but no EXIF.
        path.write_bytes(imagecodecs.avif_encode(
            pixels, level=100, pixelformat="yuv444", matrix="identity", iccprofile=profile,
        ))
    elif codec == "jpeg":
        with Image.fromarray(pixels) as image:
            image.save(path, "JPEG", quality=settings["quality"], subsampling=0,
                       icc_profile=profile, exif=_exif(tags))
    else:
        raise ValueError(f"Unknown delivery format {codec!r}. Choose an available export format.")


def encode(master: Path, settings: dict, temp: Path) -> Path:
    """Encode a 16-bit RGB TIFF into a verified, uniquely named private file."""
    return _encode(master, settings, temp)


def jpeg_proxy_sizes(master: Path, settings: dict) -> tuple[tuple[int, int], ...]:
    """Measure a reduced-resolution proxy at representative slider positions."""
    settings, pixels, profile, tags, scale = _prepare(master, settings, proxy_edge=768)
    if settings["codec"] != "jpeg":
        raise ValueError("Expected JPEG settings for the size proxy.")
    # Profile and capture blocks have the same length at either resolution.
    fixed_bytes = len(profile) + len(_exif(tags))
    sizes = []
    for quality in (1, 20, 40, 60, 80, 90, 95, 100):
        with BytesIO() as proxy:
            _write(proxy, pixels, profile, tags, {**settings, "quality": quality})
            size = fixed_bytes + round((proxy.tell() - fixed_bytes) * scale)
            sizes.append((quality, size))
    return tuple(sizes)


def _sample_strips(rgb):
    """Sample native detail across the frame on JPEG's eight-pixel block grid."""
    height, width = rgb.shape[:2]
    if height * width <= 1_000_000:
        return rgb, 1
    axis = 0 if height >= width else 1
    length = max(height, width)
    thickness = 16
    count = 16
    starts = [round(((index + 0.5) * length / count - thickness / 2) / 8) * 8
              for index in range(count)]
    strips = [rgb[start:start + thickness] if axis == 0 else rgb[:, start:start + thickness]
              for start in starts]
    sample = np.concatenate(strips, axis=axis)
    return sample, length / sample.shape[axis]


class _PreviewBuffer(BytesIO):
    def write_bytes(self, data):
        return self.write(data)


def _payload_size(buffer, codec):
    """Count encoded pixels separately from the profile, tags and container."""
    buffer.seek(0)
    if codec == "tiff":
        with tifffile.TiffFile(buffer) as tif:
            return sum(tif.pages[0].databytecounts)
    if codec == "jpeg":
        buffer.seek(2)
        while True:
            marker = buffer.read(2)
            length = int.from_bytes(buffer.read(2), "big")
            if length < 2:
                raise ValueError("Invalid JPEG header.")
            buffer.seek(length - 2, 1)
            if marker == b"\xff\xda":
                return len(buffer.getbuffer()) - buffer.tell() - 2
    if codec == "png":
        buffer.seek(8)
    payload = 0
    while header := buffer.read(8):
        length = int.from_bytes(header[:4], "big")
        if codec == "png":
            if header[4:] == b"IDAT":
                payload += length + 12
            buffer.seek(length + 4, 1)
        else:
            # ImageIO can use a 64-bit size even for a small HEIC sample.
            header_size = 8
            if length == 1:
                extended = buffer.read(8)
                if len(extended) != 8:
                    raise ValueError("Invalid image container.")
                length = int.from_bytes(extended, "big")
                header_size = 16
            remaining = len(buffer.getbuffer()) - buffer.tell()
            if length == 0 and header_size == 8:
                length = remaining + header_size
            data_size = length - header_size
            if not 0 <= data_size <= remaining:
                raise ValueError("Invalid image container.")
            if header[4:] == b"mdat":
                payload += data_size
            buffer.seek(data_size, 1)
    if not payload:
        raise ValueError("Missing compressed image data.")
    return payload


def preview_sizes(master, settings, *, dragging=False):
    """Measure a working photo in memory, returning quality/size pairs and approximation status."""
    settings, pixels, profile, tags, scale = _prepare(master, settings, preview=True)
    codec = settings["codec"]
    raw = codec == "tiff" and settings["compression"] == "none"
    qualities = (1, 20, 40, 60, 80, 90, 95, 100) if dragging and codec == "jpeg" else (settings["quality"],)
    sizes = []
    for quality in qualities:
        with _PreviewBuffer() as buffer:
            _write(buffer, pixels, profile, tags, {**settings, "quality": quality})
            size = len(buffer.getbuffer())
            if scale != 1:
                payload = _payload_size(buffer, codec)
                size += round(payload * (scale - 1))
            sizes.append((quality, size))
    return tuple(sizes), scale != 1 and not raw


def _prepare(master, settings, *, proxy_edge=None, preview=False):
    capture = settings.get("capture_source", master)
    settings = normalize(settings)
    codec = settings["codec"]
    if reason := unavailable_reason(codec, compression=settings["compression"]) or profile_reason(settings):
        raise ValueError(reason)
    with tifffile.TiffFile(master) as tif:
        if len(tif.pages) != 1:
            raise ValueError("Expected a full-resolution, single-page working TIFF.")
        page = tif.pages[0]
        if (page.photometric != tifffile.PHOTOMETRIC.RGB or page.samplesperpixel != 3
                or page.dtype != np.uint16 or page.bitspersample != 16 or page.imagedepth != 1
                or page.subifds):
            raise ValueError("Expected a full-resolution 16-bit RGB working TIFF.")
        profile_tag = page.tags.get(34675)
        orientation_tag = page.tags.get(274)
        orientation = orientation_tag.value if orientation_tag else 1
        if not profile_tag or not profile_tag.value or orientation not in range(1, 9):
            raise ValueError("Working TIFF requires an embedded ICC profile and valid orientation.")
        source_icc = profile_tag.value
        scale = 1
        if preview and any(offset + count > tif.filehandle.size
                           for offset, count in zip(page.dataoffsets, page.databytecounts)):
            raise ValueError("Incomplete working TIFF.")
        if preview and codec == "tiff" and settings["compression"] == "none":
            # A single uncompressed strip has the same header size at every dimension.
            # Match the pixel count parity so an appended EXIF IFD has the same padding.
            area = page.imagelength * page.imagewidth
            width = 1 if area % 2 else 2
            rgb = np.zeros((1, width, 3), dtype=np.uint16)
            scale = area // width
        else:
            mapped = (preview or proxy_edge is not None) and page.is_memmappable
            rgb = page.asarray(out="memmap") if mapped else page.asarray()
            if page.planarconfig == 2:
                rgb = rgb.transpose(1, 2, 0)
            if preview:
                rgb, scale = _sample_strips(rgb)
    if proxy_edge is not None:
        height, width = rgb.shape[:2]
        if max(height, width) > proxy_edge:
            ratio = proxy_edge / max(height, width)
            dimensions = (max(1, round(width * ratio)), max(1, round(height * ratio)))
            rgb = cv2.resize(rgb, dimensions, interpolation=cv2.INTER_AREA)
            scale = (width * height) / (dimensions[0] * dimensions[1])
    rgb = image_io.orient(rgb, orientation)
    dtype = np.uint16 if settings["bits"] == 16 else np.uint8
    color_space = _color_space(settings)
    if color_space == "source":
        imagecodecs.cms_profile_validate(source_icc)
        if imagecodecs.cms_info(source_icc)["colorspace"] != "rgb":
            raise ValueError("Working TIFF requires an embedded RGB ICC profile.")
        target_icc = source_icc
        pixels = rgb if dtype == np.uint16 else cv2.convertScaleAbs(rgb, alpha=1 / 257)
    else:
        target_icc = _adobe_rgb() if color_space == "adobe_rgb" else _srgb()
        pixels = imagecodecs.cms_transform(
            rgb, source_icc, target_icc, outdtype=dtype, colorspace="rgb", outcolorspace="rgb", intent=1,
        )
    del rgb
    return settings, pixels, target_icc, _capture(capture), scale


def _encode(master, settings, temp):
    settings, pixels, target_icc, tags, _ = _prepare(master, settings)
    codec = settings["codec"]
    temp.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=temp, prefix="encoded-", suffix=CODECS[codec][1], delete=False) as staged:
        path = Path(staged.name)
    try:
        _write(path, pixels, target_icc, tags, settings)
        actual, profile, orientation, reopened_tags = inspect(path, codec)
        if (
            actual.shape != pixels.shape or actual.dtype != pixels.dtype
            or not profile_matches(codec, target_icc, profile)
            or orientation != 1 or 700 in reopened_tags or "xmp" in reopened_tags
            or (codec == "tiff" and any(reopened_tags.get(key) != tags[key]
                                        for key in EXIF_CAPTURE_TYPES if key in tags))
            or (codec in ("tiff", "png", "avif") and not np.array_equal(actual, pixels))
        ):
            raise OSError(f"Reopened {CODECS[codec][0]} did not match delivery settings.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
