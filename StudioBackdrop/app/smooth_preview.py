"""Speculative display patches. These never enter the edit stack or the master."""

from concurrent.futures import ThreadPoolExecutor
from math import sqrt
from threading import Event

import cv2 as cv
import numpy as np
import tifffile
from PySide6.QtCore import QObject, Qt, Signal, Slot
from PySide6.QtGui import QImage

from .cleanup import clean_regions
from .composition import Frame
from .display import tile_image
from .quick_render import (
    _background_areas, _boxes, _region, _relative, _smooth_frame, _smooth_frame_regions,
    _smooth_passes, _smooth_scene, _translated,
)
from .repairs import ERASER, paint_original
from .soften_background import ALGORITHM


def prepare(result, strokes, profile, target, *, cancel=None):
    """Use the same native pixels and filter support as the committed edit."""
    if cancel and cancel.is_set():
        return []
    rgb = tifffile.memmap(result.get("source_master") or result["master"], mode="r")
    masks = result.get("source_native_masks") or result["native_masks"]
    layers = {k: tifffile.memmap(masks[k], mode="r")
              for k in ("subject", "floor", "shadow") if k in masks}
    edit = {"kind": "smooth_background", "adaptive_smooth": True, "smooth_algorithm": ALGORITHM,
            "strokes": [s.record(radial_falloff=True, weighted_subtract=True, blend_overlap=True)
                        for s in strokes]}
    if next(_smooth_passes(edit), None) is not None:
        # The native renderer streams this large edit in several passes.
        # Avoid a second, unbounded in-memory solve on the display thread.
        return []
    frame = Frame.from_record(result["frame"]) if result.get("frame") else None
    patches = []
    if frame and frame.extends_source:
        subject = layers.pop("subject")
        scene = _smooth_scene(result, frame, rgb, subject)
        work_frame = _smooth_frame(frame)
        for box, _, output in _smooth_frame_regions(
                scene, work_frame, edit, lambda box: subject[_region(box)], layers, cancel=cancel):
            changed = np.any(output != scene[_region(box)], axis=2)
            if not changed.any():
                continue
            left, top, right, bottom = box
            width, height = right - left, bottom - top
            image = _patch(output, changed, profile, target)
            patches.append(((work_frame.x + left, work_frame.y + top, width, height), image))
        return patches
    subject = layers.pop("subject")
    for box in _boxes(edit, rgb.shape):
        for support, interior in _background_areas(edit, box):
            if cancel and cancel.is_set():
                return []
            region = _region(support)
            surfaces = {key: value[region] for key, value in layers.items()}
            output = clean_regions(rgb[region], subject[region], surfaces,
                                   _translated(edit, *support[:2]))
            pixels = output[_region(_relative(interior, support))]
            changed = np.any(pixels != rgb[_region(interior)], axis=2)
            if changed.any():
                left, top, right, bottom = interior
                patches.append(((left, top, right - left, bottom - top),
                                _patch(pixels, changed, profile, target)))
    return patches


def _patch(output, changed, profile, target):
    image = tile_image(output, profile, target).convertToFormat(QImage.Format.Format_RGBA8888)
    rgba = np.frombuffer(image.bits(), dtype=np.uint8).reshape(*changed.shape, 4)
    rgba[:, :, 3] = changed * 255
    return image


def _broad_smooth(strokes):
    """Avoid a second full-resolution solve for wide or densely sampled paths."""
    work = 0
    for stroke in strokes:
        radius = getattr(stroke, "radius", 0)
        if radius >= 300:
            return True
        if radius:
            work += len(stroke.points) * (2 * radius) ** 2
    return work >= 12_000_000


def prepare_fit(result, strokes, profile, target, *, cancel=None):
    """Temporary Fit feedback only. The native worker owns the actual edit."""
    if cancel and cancel.is_set():
        return []
    rgb = tifffile.memmap(result.get("source_master") or result["master"], mode="r")
    masks = result.get("source_native_masks") or result["native_masks"]
    matte = tifffile.memmap(masks["subject"], mode="r")
    frame = Frame.from_record(result["frame"]) if result.get("frame") else None
    ox = oy = 0
    if frame and frame.extends_source:
        if frame.angle and not result.get("extension_scene"):
            # Building a rotated extension from scratch would compete with commit.
            return []
        rgb = _smooth_scene(result, frame, rgb, matte)
        work = _smooth_frame(frame)
        ox, oy = work.x, work.y
    h, w = rgb.shape[:2]
    scale = min(1., 1024 / max(h, w))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    size = width, height
    pixels = cv.resize(rgb, size, interpolation=cv.INTER_AREA)
    if cancel and cancel.is_set():
        return []
    # Exclude any reduced pixel touching even fractional subject coverage.
    if ox or oy or matte.shape != (h, w):
        subject = np.zeros((h, w), np.uint8)
        x, y = max(0, ox), max(0, oy)
        right, bottom = min(matte.shape[1], ox+w), min(matte.shape[0], oy+h)
        if x < right and y < bottom:
            subject[y-oy:bottom-oy, x-ox:right-ox] = matte[y:bottom, x:right] != 0
    else:
        subject = matte != 0
    blocked = cv.resize(subject.astype(np.float32), size, interpolation=cv.INTER_AREA) > 0
    blocked = cv.dilate(blocked.view(np.uint8), np.ones((3, 3), np.uint8))
    records = []
    for stroke in strokes:
        rec = stroke.record(radial_falloff=True, weighted_subtract=True, blend_overlap=True)
        rec["points"] = [[(x - ox + .5) * width / w - .5, (y - oy + .5) * height / h - .5]
                         for x, y in stroke.points]
        rec["radius"] = stroke.radius * scale
        records.append(rec)
    if cancel and cancel.is_set():
        return []
    edit = dict(kind="smooth_background", adaptive_smooth=True,
                smooth_algorithm=ALGORITHM, strokes=records)
    output = clean_regions(pixels, blocked, {}, edit)
    if cancel and cancel.is_set():
        return []
    changed = np.any(output != pixels, axis=2)
    if not changed.any():
        return []
    return [((ox, oy, w, h), _patch(output, changed, profile, target))]


def prepare_eraser(result, strokes, profile, target):
    frame = Frame.from_record(result["frame"]) if result.get("frame") else None
    rgb = tifffile.memmap(result.get("source_master") or result["master"], mode="r")
    original = tifffile.memmap(result["local_base"]["original"], mode="r")
    coverage_path = result["local_base"].get("original_coverage")
    coverage = tifffile.memmap(coverage_path, mode="r") if coverage_path else None
    edit = {"kind": ERASER, "weighted_erase": True,
            "strokes": [stroke.record(radial_falloff=True, blend_overlap=True) for stroke in strokes]}
    patches = []
    for left, top, right, bottom in _boxes(edit, rgb.shape):
        width, height = right - left, bottom - top
        region = np.s_[top:bottom, left:right]
        local = _translated(edit, left, top)
        pixels, source = rgb[region], original[region]
        scale = min(1., sqrt(500_000 / (width * height)))
        size = max(1, round(width * scale)), max(1, round(height * scale))
        if scale < 1:
            pixels = cv.resize(pixels, size, interpolation=cv.INTER_AREA)
            source = cv.resize(source, size, interpolation=cv.INTER_AREA)
            for stroke in local["strokes"]:
                stroke["radius"] *= scale
                stroke["points"] = [[(x+.5)*size[0]/width-.5, (y+.5)*size[1]/height-.5]
                                    for x, y in stroke["points"]]
        output = paint_original(pixels, source, local)
        changed = np.any(output != pixels, axis=2)
        if coverage is not None:
            valid = coverage[region]
            if scale < 1:
                valid = cv.resize(valid, size, interpolation=cv.INTER_AREA)
            changed &= valid == 65535
        if frame:
            y, x = np.ogrid[:size[1], :size[0]]
            changed &= frame.contains_centers(left + (x+.5)*width/size[0] - .5,
                                              top + (y+.5)*height/size[1] - .5)
        if changed.any():
            image = tile_image(output, profile, target).convertToFormat(QImage.Format.Format_RGBA8888)
            rgba = np.frombuffer(image.bits(), dtype=np.uint8).reshape(size[1], size[0], 4)
            rgba[:, :, 3] = changed * 255
            patches.append(((left, top, width, height), image))
    return patches


class SmoothPreview(QObject):
    """Prepare the latest draft in the background and reveal it only on submission."""
    ready = Signal(object)

    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="brush-preview")
        self.token = self.future = self.patches = None
        self.submitted = False
        self._smooth_cancel = None
        self._eraser_request = self._eraser_running = None
        self._scan_cache = None
        self.ready.connect(self._finished, Qt.ConnectionType.QueuedConnection)

    def stage(self, key, strokes, result):
        source = self.canvas._source
        if not source:
            return
        if key.tool == ERASER:
            if not (result.get("local_base") or {}).get("original"):
                return
        elif not result.get("native_masks"):
            return
        target = self.canvas._display
        token = key, strokes, result["master"], target
        if self.token == token:
            return
        if key.tool == ERASER:
            if not self.token or self.token[0] != key or self.token[2:] != token[2:]:
                self.clear()
            self.token = token
            self._eraser_request = token, result, source.profile
            if not self.future:
                self._start_eraser()
            return
        self.clear()
        render = prepare
        options = {}
        if key.tool == "refine_mask":
            if not result.get("local_base"):
                return
            from .refine_preview import ScanCache, prepare_refine
            if self._scan_cache is None or self._scan_cache[0] != key:
                self._scan_cache = key, ScanCache()
            options["scan"] = self._scan_cache[1]
            options["clip"] = self.canvas.brush_bounds
            render = prepare_refine
        else:
            if _broad_smooth(strokes):
                if not self.canvas.is_fit:
                    # At inspection zoom show only the real worker pixels.
                    return
                render = prepare_fit
            self._smooth_cancel = Event()
            options["cancel"] = self._smooth_cancel
        self.token = token
        self.future = self.worker.submit(render, result, strokes, source.profile, target, **options)
        self.future.add_done_callback(self.ready.emit)

    def _start_eraser(self):
        token, result, profile = self._eraser_request
        self._eraser_request = None
        self._eraser_running = token
        self.future = self.worker.submit(prepare_eraser, result, token[1], profile, token[3])
        self.future.add_done_callback(self.ready.emit)

    def submit(self, key, strokes, result):
        self.stage(key, strokes, result)
        self.submitted = True
        self._show()

    def clear(self):
        if self._smooth_cancel:
            self._smooth_cancel.set()
            self._smooth_cancel = None
        if self.future:
            self.future.cancel()
        self.token = self.future = self.patches = None
        self.submitted = False
        self._eraser_request = self._eraser_running = None
        if self.canvas.smooth_patches or self.canvas.refine_patches:
            self.canvas.refine_patches = None
            self.canvas.smooth_patches = None
            self.canvas._redraw()

    @Slot(object)
    def _finished(self, future):
        if future is not self.future:
            return
        if self._eraser_running is not None:
            rendered = self._eraser_running
            self.future = self._eraser_running = None
            if not future.cancelled() and future.exception() is None:
                self.patches = future.result()
                self.canvas.smooth_patches = (rendered, self.patches) if self.patches else None
                self.canvas._redraw()
            if self._eraser_request:
                self._start_eraser()
            return
        if future.cancelled() or future.exception():
            # The normal worker owns errors, rollback and draft restoration.
            return
        self.patches = future.result()
        self._show()

    def _show(self):
        if not self.submitted or not self.token or not self.patches or self.token[0].tool == ERASER:
            return
        if self.token[0].tool == "refine_mask":
            self.canvas.refine_patches = self.token, self.patches
        else:
            self.canvas.smooth_patches = self.token, self.patches
        self.canvas._redraw()

    def close(self):
        self.clear()
        self.worker.shutdown(wait=True, cancel_futures=True)
