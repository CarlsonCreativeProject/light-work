"""Prepare display patches for the interval between Enter and the saved revision."""

from collections import OrderedDict
from hashlib import sha256

import cv2 as cv
import numpy as np
import tifffile
from PySide6.QtGui import QPainterPath

from . import refine
from .canvas import mask_image
from .display import tile_image, to_display
from .quick_render import _boxes, _read_working, render_regions
from .views import _mask_outline


class ScanCache:
    """Reuse unchanged local solves while a group grows on the single preview worker."""

    def __init__(self):
        self.entries = OrderedDict()
        self.size = 0

    def __call__(self, alpha, source, weight, local, radius, shift):
        args = alpha, source, weight, local, radius, shift
        # Limit retained targets and confidence arrays to 32 MiB per editor.
        if alpha.size > 65536:
            return refine._scan_progressive(*args, recover_strands=True)
        # Geometry alone would miss changes in neighboring edits or an eraser.
        digest = sha256()
        for array in (alpha, source, weight):
            digest.update(np.ascontiguousarray(array))
        key = (
            alpha.shape,
            source.dtype,
            weight.shape,
            tuple(s.start for s in local),
            radius,
            shift,
            digest.digest(),
        )
        if key in self.entries:
            self.entries.move_to_end(key)
        else:
            reply = refine._scan_progressive(*args, recover_strands=True)
            size = sum(array.nbytes for array in reply if isinstance(array, np.ndarray))
            self.entries[key] = reply, size
            self.size += size
            while self.size > 32 * 1024**2 or len(self.entries) > 64:
                _, (_, removed) = self.entries.popitem(last=False)
                self.size -= removed
            return reply
        return self.entries[key][0]


    def edge(self, matte, source, group, *, origin, method):
        from .refine_edge import solve_repair

        if matte.size > 450_000:
            return solve_repair(matte, source, group, origin=origin, method=method)
        digest = sha256()
        for array in (matte, source, group.coverage):
            digest.update(np.ascontiguousarray(array))
        key = ("edge", matte.shape, digest.digest(), group.box, origin, group.radius, group.shift,
               tuple((tuple(map(tuple, stroke["points"])), stroke["radius"], stroke.get("shift_edge", 0))
                     for _, stroke in group.guides), method)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key][0]
        answer = solve_repair(matte, source, group, origin=origin, method=method)
        self.entries[key] = answer, answer.nbytes
        self.size += answer.nbytes
        while self.size > 32 * 1024**2 or len(self.entries) > 64:
            _, (_, removed) = self.entries.popitem(last=False)
            self.size -= removed
        return answer


def _changed_path(changed, x, y):
    """Clip to changed pixel runs so the display never replaces rectangular areas of intact skin."""
    path = QPainterPath()
    rows, edges = np.nonzero(np.diff(changed, axis=1, prepend=0, append=0))
    for row, left, right in zip(rows[::2], edges[::2], edges[1::2]):
        path.addRect(x + int(left), y + int(row), int(right - left), 1)
    return path


def prepare_refine(result, strokes, profile, target, *, scan=None, clip=None, algorithm=None):
    # Bound speculative work. Large edits still use the tiled commit path.
    files = result["local_base"]
    masks = result.get("source_native_masks") or result["native_masks"]
    rgb = tifffile.memmap(result.get("source_master") or result["master"], mode="r")
    algorithm = refine.EDGE_ALGORITHM if algorithm is None else algorithm
    edit = {
        "kind": "refine_mask",
        "refine_algorithm": algorithm,
        "strokes": [s.record() for s in strokes],
        "shift_edge": next(s.shift_edge for s in reversed(strokes) if not s.erase),
    }
    if refine.edge_edit(edit) and clip is not None:
        edit["edge_clip"] = list(clip)
    boxes = _boxes(edit, rgb.shape)
    if sum((r - l) * (b - t) for l, t, r, b in boxes) > 2_000_000 or len(strokes) > 64:
        return None
    base = {
        "rgb": rgb,
        "profile": profile,
        "matte": tifffile.memmap(masks["subject"], mode="r"),
        "original": tifffile.memmap(files["original"], mode="r"),
        "plate": tifffile.memmap(files["plate"], mode="r"),
        "original_only": bool(result.get("original_only")),
    }
    if refine.progressive_edit(edit) and result.get("refine_reference"):
        base["refine_reference"] = (tifffile.memmap(result["refine_reference"], mode="r"), {})
    updates = render_regions(base, edit, result["revision"] + 1, scan=scan)["patches"]
    patches = []
    for (x, y, right, bottom), (_, alpha) in updates.items():
        changed = cv.compare(alpha, base["matte"][y:bottom, x:right], cv.CMP_NE)
        dx, dy, w, h = cv.boundingRect(changed)
        if not w or not h:
            continue
        # Contours close at the crop boundary. Trace with a halo, then clip
        # the artificial closing segments away when drawing the patch.
        clip = _changed_path(changed, x, y)
        x, y = x + dx, y + dy
        left, top = max(0, x - 16), max(0, y - 16)
        box = left, top, min(rgb.shape[1], x + w + 16), min(rgb.shape[0], y + h + 16)
        pixels, matte = _read_working(base, updates, box)
        outline = _mask_outline(matte, matte.shape[1], matte.shape[0])
        patches.append(
            (
                (x, y, w, h),
                (left, top),
                tile_image(pixels, profile, target),
                to_display(mask_image(matte, "subject"), target),
                outline,
                clip,
            )
        )
    return patches
