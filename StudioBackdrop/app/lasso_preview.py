"""Bounded native feedback for a just-committed lasso."""

import cv2 as cv
import tifffile

from .canvas import mask_image
from .composition import Frame
from .display import tile_image, to_display
from .quick_render import _boxes, _region, _render_source_region
from .refine_preview import _changed_path
from .views import _mask_outline


def prepare_lasso(result, edit, profile, target):
    files = result.get("local_base")
    if not files or len(edit["points"]) > 512:
        return None
    frame = Frame.from_record(result["frame"]) if result.get("frame") else None
    if frame and frame.angle:
        return None
    master = result.get("source_master", result["master"])
    rgb = tifffile.memmap(master, mode="r")
    boxes = _boxes(edit, rgb.shape)
    if not boxes:
        return None
    left, top, right, bottom = box = boxes[0]
    # The complete worker support includes a margin for feather and shift.
    # Never run a large or complex lasso on the GUI thread.
    if (right - left) * (bottom - top) > 150_000:
        return None
    masks = result.get("source_native_masks", result["native_masks"])
    base = {
        "rgb": rgb,
        "matte": tifffile.memmap(masks["subject"], mode="r"),
        "original": tifffile.memmap(files["original"], mode="r"),
        "plate": tifffile.memmap(files["plate"], mode="r"),
        "original_only": bool(result.get("original_only")),
        "profile": profile,
    }
    _, matte, pixels, alpha = _render_source_region(base, {}, edit, box, None, None, None)
    changed = cv.compare(alpha, matte, cv.CMP_NE)
    x, y, width, height = cv.boundingRect(changed)
    if not width or not height:
        return None
    clip = _changed_path(changed[y:y + height, x:x + width], left + x, top + y)
    # Trace a halo so cut edges of this patch never become visible contours.
    x0, y0 = max(0, x - 16), max(0, y - 16)
    region = _region((x0, y0, min(alpha.shape[1], x + width + 16),
                      min(alpha.shape[0], y + height + 16)))
    pixels, alpha = pixels[region], alpha[region]
    return (
        (left + x, top + y, width, height),
        (left + x0, top + y0),
        tile_image(pixels, profile, target),
        to_display(mask_image(alpha, "subject"), target),
        _mask_outline(alpha, alpha.shape[1], alpha.shape[0]),
        clip,
    )
