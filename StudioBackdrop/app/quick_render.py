"""Render photo revisions from verified source and working canvas masters."""

import ctypes
import hashlib
import json
import os
import shutil
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path
from math import ceil, gcd
from time import monotonic

import cv2 as cv
import numpy as np
import tifffile
from studio_backdrop import color, image_io

from . import refine, worker, studio_select
from .analysis import configuration
from .composition import Frame, replay
from .display import preview_in_transfer_folder, preview_pixels
from .history import edits_for, update_job
from .masks import lasso_coverage
from .repairs import BACKGROUND_TOOLS, ERASER, SELECTION_TOOLS, paint_original, repair
from .sampling import InvalidSample


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _signature(job, prefix):
    # Edits to the masks, background, lighting or original invalidate the base.
    values = {
        k: v
        for k, v in job.items()
        if k not in {"revision", "edit_stack", "repair_edits", "mask_edits"}
    }
    if not job.get("foreground_mask"):
        try:
            values["selector"] = studio_select.identity()
        except (OSError, RuntimeError, ValueError):
            if not job.get("original_only"):
                raise
            values["selector"] = None
    values["mask_edits"] = job.get("mask_edits", [])
    values["repair_edits"] = prefix
    background = job.get("background_settings", {})
    if background.get("kind") == "image" and background.get("image"):
        values["replacement_hash"] = _digest(background["image"])
    for key in ("foreground_mask", "shadow_mask"):
        if job.get(key):
            values[key] = _digest(job[key])
    for i, edit in enumerate(values["mask_edits"]):
        if edit.get("kind") == "refine" and edit.get("target"):
            values[f"refine_{i}"] = _digest(edit["target"])
    return hashlib.sha256(
        json.dumps(values, sort_keys=True, default=str).encode()
    ).hexdigest()


SUBJECT_TOOLS = frozenset({"smooth_mask", "soften_mask", "refine_mask", "lasso", "polygonal_lasso"})
LOCAL_TOOLS = SUBJECT_TOOLS | BACKGROUND_TOOLS | {ERASER}


def render_revision(job, attempt, stage_callback, previous=None, *, preview_callback=None):
    job = replay(job, {})
    if job.get("committed_frames"):
        result = _render_committed(job, attempt, stage_callback, previous, preview_callback)
    else:
        result = _render_original(job, attempt, stage_callback, previous, preview_callback)
    return {**result, "committed_frames": job.get("committed_frames", []),
            "render_input_signature": _render_input_signature(job)}


def _render_input_signature(job):
    normalized = {**job, "frame_settings": job.get("frame_settings") or {}}
    if not job.get("committed_frames"):
        normalized.pop("committed_frames", None)
    return _signature(normalized, edits_for(job))


def _render_original(job, attempt, stage_callback, previous=None, preview_callback=None):
    operations = [op for op in job.get("repair_edits", ()) if op.get("visible", True)]
    local = [op for op in operations if op["kind"] in LOCAL_TOOLS]
    prior = (previous or {}).get("local_base")
    # Framing is downstream of scene analysis. Validate the old scene with
    # its own framing settings, then replay any local strokes at the new bounds.
    if (prior and len(local) == len(operations) and _can_reframe(job, prior)):
        directory = attempt.with_name("analysis") if local else attempt
        result = _reframe(job, directory, stage_callback, prior)
        if result is not None:
            base = _local_base(result, _signature(job, []), job, cache_dir=directory)
            if local:
                return _render_local(job, attempt, stage_callback, preview_callback, base, local, previous)
            result["local_base"] = base
            return result
    if local or (prior and previous.get("local_operations")):
        legacy = [op for op in operations if op["kind"] not in LOCAL_TOOLS]
        signature = _signature(job, legacy)
        if prior and prior["signature"] == signature and _base_available(prior):
            worker.validated_source(job)
            return _render_local(job, attempt, stage_callback, preview_callback, prior, local, previous)
        if local:
            initial = update_job(job, [op for op in edits_for(job) if op["kind"] not in LOCAL_TOOLS or "mask" in op])
            plate_attempt = attempt.with_name("analysis")
            result = worker.render(initial, plate_attempt, stage_callback=stage_callback, cache_plate=True)
            base = _local_base(result, signature, job, cache_dir=plate_attempt)
            return _render_local(job, attempt, stage_callback, preview_callback, base, local, previous)
    # Framed work needs the original expansion inputs.
    eligible = not job.get("frame_settings")
    base = (previous or {}).get("repair_base")
    offset = base["count"] if base else 0
    suffix = operations[offset:]
    signature = None
    if eligible:
        try:
            signature = _signature(job, operations[:offset] if base else operations)
        except OSError:
            eligible = False
    if (
        eligible
        and base
        and offset <= len(operations)
        and all(op["kind"] in SELECTION_TOOLS for op in suffix)
        and base["signature"] == signature
    ):
        worker.validated_source(job)
        try:
            metadata = json.loads(
                Path(previous["diagnostics"]).read_text(encoding="utf-8")
            )
            valid = (
                isinstance(metadata, dict)
                and _digest(base["master"]) == base["digest"]
                and _digest(previous["alpha"]) == base["alpha_digest"]
            )
        except (OSError, ValueError):
            valid = False
        if valid:
            return _replay(
                job, attempt, stage_callback, previous, base, suffix, metadata
            )
    result = worker.render(job, attempt, stage_callback=stage_callback, cache_plate=True)
    result["local_base"] = _local_base(result, _signature(job, operations), job, cache_dir=attempt)
    if eligible and result.get("exportable"):
        result["repair_base"] = {
            "signature": _signature(job, operations),
            "count": len(operations),
            "master": result["master"],
            "digest": result["approved_master_sha256"],
            "alpha_digest": _digest(result["alpha"]),
            "warnings": result["warnings"],
        }
    return result


def _replay(job, attempt, notify, previous, base, operations, metadata):
    timings = {}
    warnings = list(base["warnings"])
    started = monotonic()
    if notify:
        notify("repair", None)
    photo = image_io.read(base["master"])
    subject = image_io.mask(previous["alpha"], photo.rgb.shape[:2])
    for i, operation in enumerate(operations, start=base["count"] + 1):
        try:
            repair(photo.rgb, {"subject": subject}, operation, _in_place=True)
        except InvalidSample as error:
            warnings.append(
                f"{SELECTION_TOOLS[operation['kind']]} {i} needs review. {error}"
            )
    timings["repair"] = monotonic() - started
    if notify:
        notify("repair", timings["repair"])
        notify("write_verify", None)
    started = monotonic()
    attempt.mkdir(mode=0o700, parents=True)
    try:
        master = attempt / "master.tif"
        image_io.write(
            master,
            photo.rgb,
            photo.icc,
            photo,
            compression="none",
            metadata="preserve-compatible",
        )
        if worker._tiff_format(master) != (photo.rgb.shape, photo.icc, 1, 1):
            raise ValueError("Quick repair master failed TIFF verification")
        digest = _digest(master)
        timings["write_verify"] = monotonic() - started
        diagnostics = attempt / "metrics.json"
        metadata.update(
            warnings=warnings, timings=timings, elapsed=sum(timings.values())
        )
        diagnostics.write_text(json.dumps(metadata), encoding="utf-8")
        if notify:
            notify("write_verify", timings["write_verify"])
        return {
            **previous,
            "revision": job["revision"],
            "master": str(master),
            "diagnostics": str(diagnostics),
            "approved_master_sha256": digest,
            "warnings": warnings,
            "timings": timings,
        }
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise


_FRAMING_ARTIFACTS = {
    "frame", "fixed_extension", "source_master", "source_alpha", "source_masks",
    "source_native_masks", "extension_scene", "extension_basis",
}


def _render_committed(job, attempt, stage, previous, publish):
    """Replay each edit segment in the dimensions in which it was recorded."""
    worker.validated_source(job)
    frames = job["committed_frames"]
    edits = edits_for(job)
    cached = (previous or {}).get("committed_base") or (previous or {}).get("local_base")
    boundaries = [record["edit_count"] for record in frames]
    if any(type(count) is not int for count in boundaries) or boundaries != sorted(boundaries) or (
        boundaries[0] < 0 or boundaries[-1] > len(edits)
    ):
        raise ValueError("Invalid committed frame edit history")
    checkpoint_jobs = [
        update_job({**job, "committed_frames": frames[:index + 1], "frame_settings": {}}, edits[:bound])
        for index, bound in enumerate(boundaries)
    ]
    base, offset, start = None, 0, 0
    if cached and "original_coverage" in cached and _base_available(cached):
        for index in range(len(frames) - 1, -1, -1):
            if cached["signature"] == _render_input_signature(checkpoint_jobs[index]):
                base, offset, start = cached, boundaries[index], index + 1
                break

    try:
        for index in range(start, len(frames)):
            record = frames[index]
            end = boundaries[index]
            recipe = record["settings"]
            existing = recipe if record.get("use_rendered_frame") else record.get("source_settings", {})
            source_job = update_job({**job, "frame_settings": existing}, edits[:end])
            if index:
                source_job["committed_frames"] = frames[:index]
            else:
                source_job.pop("committed_frames")
            directory = attempt / f"canvas-{index}"
            if _matching_render(previous, source_job):
                scene = previous
            elif base is None:
                scene = _render_original(source_job, directory / "scene", stage, previous)
            else:
                scene = _render_on_canvas(source_job, directory / "scene", stage, base, edits[offset:end])
            if not scene.get("exportable"):
                raise ValueError("The preceding revision must render before its frame can be committed")
            if not record.get("use_rendered_frame") or not scene.get("frame"):
                files = scene["local_base"]
                scene = _reframe({**job, "frame_settings": recipe}, directory / "frame", stage,
                                 {**files, "result": scene}, use_working_shape=True)
                if scene is None:
                    raise ValueError("Could not commit this frame")
            base = _bake_frame(scene, directory / "baked", checkpoint_jobs[index], stage)
            offset = end
        result = _render_on_canvas(job, attempt / "current", stage, base, edits[offset:], previous, publish)
        return {**result, "committed_base": base} if result["local_base"] is not base else result
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise


def _matching_render(previous, job):
    if not previous or not (base := previous.get("local_base")):
        return False
    saved_signature = previous.get("render_input_signature")
    if saved_signature:
        if saved_signature != _render_input_signature(job):
            return False
    elif not _matches_legacy_canvas(previous, job, base):
        return False
    try:
        return (_base_available(base)
                and _digest(previous["master"]) == previous["approved_master_sha256"]
                and all(Path(path).is_file() for path in previous["native_masks"].values()))
    except OSError:
        return False


def _matches_legacy_canvas(previous, job, base):
    """Recognize exact cached revisions saved before input signatures were recorded."""
    if job.get("committed_frames"):
        return False
    operations = [op for op in job.get("repair_edits", ()) if op.get("visible", True)]
    local = [op for op in operations if op["kind"] in LOCAL_TOOLS]
    if local:
        if local != previous.get("local_operations"):
            return False
        operations = [op for op in operations if op["kind"] not in LOCAL_TOOLS]
    elif base["result"]["master"] != previous["master"]:
        return False
    candidate = dict(job)
    if not candidate.get("frame_settings") and "frame_settings" not in base:
        candidate.pop("frame_settings", None)
    return base["signature"] == _signature(candidate, operations)


def _render_on_canvas(job, attempt, stage, base, edits, previous=None, publish=None):
    operations = [op for op in edits if op.get("visible", True)]
    if job.get("frame_settings"):
        framed_signature = _signature({**job, "canvas_signature": base["signature"]}, [])
        prior = (previous or {}).get("local_base")
        if prior and prior["signature"] == framed_signature and _base_available(prior):
            base = prior
        else:
            directory = attempt.with_name("framed-base")
            framed = _reframe(job, directory, stage, base, use_working_shape=True)
            if framed is None:
                raise ValueError("Could not apply framing to the committed canvas")
            base = _local_base(framed, framed_signature, job, cache_dir=directory)
    return _render_local(job, attempt, stage, publish, base, operations, previous)


def _bake_frame(scene, attempt, job, stage):
    """Keep the framed master and masks, and align tools' original and plate to them."""
    cache = scene.get("local_files") or scene["local_base"]
    frame = Frame.from_record(scene["frame"]) if scene.get("frame") else None
    result = {key: value for key, value in scene.items() if key not in _FRAMING_ARTIFACTS | {
        "local_base", "local_files", "repair_base", "local_operations", "local_preview",
        "refine_reference", "unchanged_refine", "render_input_signature", "committed_base",
    }}
    if worker.FRAME_CLIP_WARNING in result["warnings"]:
        result["committed_anatomy_clip"] = True
    attempt.mkdir(mode=0o700, parents=True)
    started = monotonic()
    if stage:
        stage("write_verify", None)
    master = tifffile.memmap(result["master"], mode="r")
    profile = worker._tiff_format(Path(result["master"]))[1]
    original_coverage = cache.get("original_coverage")
    source_shape = tifffile.memmap(cache["original"], mode="r").shape[:2]
    valid = (tifffile.memmap(original_coverage, mode="r") if original_coverage else
             np.broadcast_to(np.uint16(65535), source_shape))
    files = {}
    for role in ("original", "plate"):
        path = attempt / f"{role}.tif"
        pixels = _empty_master(path, result["master"], master.shape, profile)
        if frame is None:
            pixels[:] = tifffile.memmap(cache[role], mode="r")
        else:
            for row in range(0, len(master), _TILE):
                pixels[row:row + _TILE] = master[row:row + _TILE]
            frame.update_scene(pixels, tifffile.memmap(cache[role], mode="r"))
        pixels.flush()
        files[role] = str(path)
    validity = attempt / "original-coverage.tif"
    field = _empty_matte(validity, master.shape[:2])
    field[:] = frame.matte(valid) if frame else valid
    for row in range(0, len(field), _TILE):
        band = field[row:row + _TILE]
        band[band < 65535] = 0
    field.flush()
    files["original_coverage"] = str(validity)
    diagnostics = attempt / "metrics.json"
    evidence = json.loads(Path(result["diagnostics"]).read_text(encoding="utf-8"))
    timings = {"write_verify": monotonic() - started}
    evidence.update(frame=None, timings=timings, elapsed=sum(timings.values()))
    diagnostics.write_text(json.dumps(evidence), encoding="utf-8")
    result.update(local_files=files, diagnostics=str(diagnostics), timings=timings)
    base = _local_base(result, _render_input_signature(job), job, cache_dir=attempt)
    if stage:
        stage("write_verify", timings["write_verify"])
    return base


def _can_reframe(job, base):
    # The original signature includes the old framing, external file hashes
    # and any baked-in repairs. Only a clean base can match an empty prefix.
    settings = base.get("frame_settings")
    if settings == job.get("frame_settings") or not base["result"].get("exportable"):
        return False
    original = dict(job)
    if settings is None:
        original.pop("frame_settings", None)
    else:
        original["frame_settings"] = settings
    return base["signature"] == _signature(original, []) and _base_available(base)


def _reframe(job, attempt, stage, base, *, use_working_shape=False):
    initial = base["result"]
    master = Path(initial.get("source_master", initial["master"]))
    if use_working_shape:
        shape, profile, _, _ = worker._tiff_format(master)
    else:
        _, shape, profile = worker.validated_source(job)
    alpha = initial.get("source_alpha", initial["alpha"])
    native = initial.get("source_native_masks", initial["native_masks"]).copy()
    masks = initial.get("source_masks", initial["masks"]).copy()
    started = monotonic()
    try:
        frame = Frame.from_job(job, shape)
        evidence = json.loads(Path(initial["diagnostics"]).read_text(encoding="utf-8"))
        coverage = tifffile.memmap(alpha, mode="r")
        changes = None
        if "changes" in masks:
            changes = cv.imread(masks["changes"], cv.IMREAD_UNCHANGED)
            if changes is None:
                return None
        if not frame.identity:
            output = image_io.read(master)
            pixels = frame.render(output.rgb, coverage)
    except (ValueError, TypeError, OverflowError, OSError):
        # Let the regular worker produce its normal review/error result.
        if use_working_shape:
            raise
        return None
    warning = worker.FRAME_CLIP_WARNING
    warnings = [w for w in initial["warnings"] if w != warning or initial.get("committed_anatomy_clip")]
    attempt.mkdir(mode=0o700, parents=True)
    try:
        if stage:
            stage("write_verify", None)
        result = {k: v for k, v in initial.items() if k not in _FRAMING_ARTIFACTS}
        if frame.identity:
            # A reset must never rewrite the older revision's preview files.
            target = attempt / "master.tif"
            shutil.copyfile(master, target)
            result.update(master=str(target), alpha=alpha, native_masks=native, masks=masks)
        else:
            if warning not in warnings and frame.clips_anatomy(coverage):
                warnings.append(warning)
            _, config = configuration(job)
            result.update(worker.write_frame(
                attempt, attempt, frame, pixels, profile, output, config.metadata, master,
                alpha, coverage, masks, native, changes,
            ))
        digest = _digest(result["master"])
        timings = {"write_verify": monotonic() - started}
        evidence.update(frame=result.get("frame"), warnings=warnings, timings=timings,
                        elapsed=sum(timings.values()), exportable=True)
        diagnostics = attempt / "metrics.json"
        diagnostics.write_text(json.dumps(evidence), encoding="utf-8")
        if stage:
            stage("write_verify", timings["write_verify"])
        return {**result, "revision": job["revision"], "diagnostics": str(diagnostics),
                "warnings": warnings, "timings": timings, "approved_master_sha256": digest,
                "local_files": {k: base[k] for k in ("plate", "original", "original_coverage") if k in base}}
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise


def _local_base(result, signature, job=None, *, cache_dir):
    # An unedited result can reference the Lightroom input directly.
    # Preview artifacts always belong to the current render attempt.
    profile = worker._tiff_format(Path(result["master"]))[1]
    rgb = tifffile.memmap(result["master"], mode="r")
    matte = tifffile.memmap(result["native_masks"]["subject"], mode="r")
    pyramid = {}
    for edge in (384, 1024):
        preview = cache_dir / f"preview-{edge}.tif"
        mask = cache_dir / f"preview-mask-{edge}.png"
        tifffile.imwrite(preview, preview_pixels(rgb, edge), photometric="rgb", iccprofile=profile)
        _write_mask_proxy(mask, preview_pixels(matte, edge))
        pyramid[str(edge)] = {"preview": str(preview), "preview_mask": str(mask)}
    base = {
        **result["local_files"], "signature": signature, "pyramid": pyramid,
        "result": {key: value for key, value in result.items()
                   if key not in {"local_files", "local_base", "committed_base"}},
    }
    if job and "frame_settings" in job:
        base["frame_settings"] = job["frame_settings"]
    base["file_state"] = {role: _file_state(Path(path)) for role, path in _base_paths(base).items()}
    return base


def _file_state(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def _local_preview_base(base):
    preview = base["pyramid"]["1024"]
    rendition = base["result"].get("input")
    if any(preview_in_transfer_folder(path, rendition) for path in preview.values()):
        return None
    return preview


def _base_paths(base):
    result = base["result"]
    return {
        "original": base["original"], "plate": base["plate"],
        "master": result["master"], "diagnostics": result["diagnostics"],
        "source_master": result.get("source_master", result["master"]),
        **({"original_coverage": base["original_coverage"]} if "original_coverage" in base else {}),
        **{f"mask:{label}": path for label, path in
           result.get("source_native_masks", result["native_masks"]).items()},
        **(_local_preview_base(base) or {}),
    }


def _base_available(base):
    try:
        fingerprints = base["file_state"]
        if "master" not in fingerprints:
            # Earlier checkpoints used absolute paths, whose attempt-relative
            # suffix survives a scratch volume mount-name change.
            legacy = {Path(path).parts[-3:]: stamp for path, stamp in fingerprints.items()}
            return all(_file_state(Path(path)) == legacy[Path(path).parts[-3:]]
                       for path in _base_paths(base).values())
        return all(_file_state(Path(path)) == fingerprints[role]
                   for role, path in _base_paths(base).items())
    except (OSError, KeyError):
        return False


def _background_halo(edit):
    if edit["kind"] != "smooth_background" or edit.get("smooth_algorithm") not in (2, 3):
        return None
    from .soften_background import ALGORITHM, support

    radius = max((stroke["radius"] for stroke in edit["strokes"] if not stroke.get("erase")), default=0)
    if not np.isfinite(radius) or radius < 0:
        raise InvalidSample("Choose a valid brush radius")
    if edit["smooth_algorithm"] == ALGORITHM:
        from itertools import groupby

        # Each brush-size group reads the preceding group's result.
        return sum(support(size) for size, group in groupby(edit["strokes"], key=lambda s: s["radius"])
                   if any(not stroke.get("erase") for stroke in group))
    return support(radius)


def _smooth_passes(edit):
    """Bound the cumulative halo of long mixed-size scrubs.

    Each group sees previous native pixels, while later Option strokes
    still subtract from every earlier group. Only split when necessary.
    """
    if (edit["kind"] != "smooth_background" or edit.get("smooth_algorithm") != 3
            or _background_halo(edit) <= 1024):
        return
    from itertools import groupby

    strokes = edit["strokes"]
    groups = []
    offset = 0
    for _, block in groupby(strokes, key=lambda s: s["radius"]):
        group = list(block)
        offset += len(group)
        if any(not s.get("erase") for s in group):
            group.extend(s for s in strokes[offset:] if s.get("erase"))
            groups.append(dict(edit, strokes=group))
    if len(groups) > 1:
        yield from groups


def _boxes(edit, shape):
    h, w = shape[:2]
    shifting = refine.shift_selection_edit(edit)
    grouped = edit.get("strokes", [{"points": edit.get("points"), "radius": 0}])
    pad = max(96, ceil(abs(edit.get("shift_edge", 0))) + 8, ceil(edit.get("feather", 0)) + 8)
    if edit["kind"] == "remove_background" and "protect_subject" in edit:
        pad = max(pad, 192)
    halo = _background_halo(edit)
    if edit["kind"] == "smooth_background" and halo is None:
        from . import smooth

        radius = max((stroke["radius"] for stroke in grouped if not stroke.get("erase")), default=0)
        if radius >= smooth.MIN_BROAD_RADIUS:
            pad = max(pad, smooth.support(radius))
    boxes = []
    for stroke in grouped:
        points = np.asarray(stroke["points"], dtype=np.float64)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or not len(points) or not np.isfinite(points).all():
            raise InvalidSample("Choose valid source coordinates")
        points = points[:, :2]
        if halo is not None:
            stroke_pad = 2 + (0 if stroke.get("erase") else halo)
        elif edit["kind"] == ERASER:
            stroke_pad = 2
        else:
            stroke_pad = max(pad, ceil(abs(stroke.get("shift_edge", 0))) + 20)
        if edit["kind"] == "refine_mask":
            stroke_pad = max(stroke_pad, refine.brush_context(stroke["radius"])
                             + ceil(abs(stroke.get("shift_edge", edit.get("shift_edge", 0)))))
        elif shifting and not stroke.get("erase"):
            stroke_pad = max(stroke_pad, refine.shift_selection_context(edit, stroke))
        radius = stroke.get("radius", 0) + stroke_pad
        if not np.isfinite(radius) or radius < stroke_pad:
            raise InvalidSample("Choose a valid brush radius")
        low = np.floor(points.min(0) - radius).astype(int)
        high = np.ceil(points.max(0) + radius).astype(int) + 1
        box = (max(0, low[0]), max(0, low[1]), min(w, high[0]), min(h, high[1]))
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        index = 0
        while index < len(boxes):
            left, top, right, bottom = boxes[index]
            if left < box[2] and box[0] < right and top < box[3] and box[1] < bottom:
                box = (min(left, box[0]), min(top, box[1]), max(right, box[2]), max(bottom, box[3]))
                boxes.pop(index)
                index = 0
            else:
                index += 1
        boxes.append(box)
    return boxes


_TILE = 256
_WORK_PIXELS = 2_000_000


def _work_areas(box, halo=128, *, budget_scale=1, strips=False):
    left, top, right, bottom = box
    if (right - left) * (bottom - top) <= _WORK_PIXELS * budget_scale:
        yield box, box
        return
    if strips:
        width, height = right - left, bottom - top
        shorter = min(width, height)
        # For a panorama or a modest photograph a strip avoids rereading a
        # second axis of overlap. Keep the native support under 1.25 MP.
        step = 1_250_000 // shorter - 2 * halo
        if step >= 512:
            if width >= height:
                for x in range(left, right, step):
                    edge = min(x + step, right)
                    yield (max(left, x - halo), top, min(right, edge + halo), bottom), (x, top, edge, bottom)
            else:
                for y in range(top, bottom, step):
                    edge = min(y + step, bottom)
                    yield (left, max(top, y - halo), right, min(bottom, edge + halo)), (left, y, right, edge)
            return
    # Wide gestures are evaluated with overlapping native support. Keep only
    # the interior of each task so neighboring output tiles cannot overwrite it.
    for y in range(top, bottom, 768):
        for x in range(left, right, 768):
            edge_x, edge_y = min(x + 768, right), min(y + 768, bottom)
            yield ((max(left, x - halo), max(top, y - halo),
                    min(right, edge_x + halo), min(bottom, edge_y + halo)),
                   (x, y, edge_x, edge_y))


def _background_areas(edit, box):
    halo = _background_halo(edit)
    if halo is None:
        return ((box, box),)
    if edit.get("smooth_algorithm") == 3:
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        # Larger halos make small square tiles expensive. Prefer a single
        # working rectangle when affordable, then split along the long axis.
        budget = _WORK_PIXELS * 3 if halo >= 640 else (9 * _WORK_PIXELS) // 4
        if width * height <= budget:
            return ((box, box),)
        horizontal = height >= width
        length, cross = (height, width) if horizontal else (width, height)
        step = budget // cross - 2 * halo
        if step >= min(512, max(1, length // 8)):
            def strip(start):
                end = min(start + step, length)
                lo, hi = max(0, start - halo), min(length, end + halo)
                if horizontal:
                    return (left, top + lo, right, top + hi), (left, top + start, right, top + end)
                return (left + lo, top, left + hi, bottom), (left + start, top, left + end, bottom)

            return (strip(start) for start in range(0, length, step))
    # Each neighboring tile refilters its halo. Allow a larger single patch
    # when the blur needs wide context, with a four-million-pixel ceiling.
    return _work_areas(box, halo, budget_scale=1 + min(halo / 512, 1))


def _translated(edit, x, y):
    def points(values):
        return [[p[0] - x, p[1] - y, *p[2:]] for p in values]

    result = {**edit}
    if edit.get("strokes"):
        result["strokes"] = [
            {**stroke, "points": points(stroke["points"])} for stroke in edit["strokes"]
        ]
    if "points" in edit:
        result["points"] = points(edit["points"])
    return result


def _recompose(rgb, before, after, original, plate, profile):
    changed = after != before
    if not changed.any():
        return rgb
    a, b = before[changed].astype(np.float32), after[changed].astype(np.float32)
    increasing = b > a
    amount = abs(b - a) / np.where(increasing, 65535 - a, a)
    endpoint = np.where(increasing[:, None], original[changed], plate[changed])
    samples = rgb[changed]
    if profile:
        left, right = (color.convert(value[None].astype(np.float32) / 65535, profile)[0]
                       for value in (samples, endpoint))
        mixed = left + (right - left) * amount[:, None]
        samples = np.rint(color.convert(mixed[None], profile, True)[0].clip(0, 1) * 65535)
    else:
        samples = np.rint(samples + (endpoint.astype(np.float32) - samples) * amount[:, None])
    result = rgb.copy()
    result[changed] = np.where((amount == 1)[:, None], endpoint, samples).astype(np.uint16)
    return result


def _tile_bounds(shape, box):
    h, w = shape[:2]
    x0, y0, x1, y1 = box
    for y in range(y0 // _TILE * _TILE, y1, _TILE):
        for x in range(x0 // _TILE * _TILE, x1, _TILE):
            yield x, y, min(w, x + _TILE), min(h, y + _TILE)


def _region(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def _overlap(first, second):
    return (max(first[0], second[0]), max(first[1], second[1]),
            min(first[2], second[2]), min(first[3], second[3]))


def _relative(box, parent):
    return tuple(value - parent[i % 2] for i, value in enumerate(box))


def _read_working(base, patches, box):
    region = _region(box)
    rgb, matte = base["rgb"][region].copy(), base["matte"][region].copy()
    for tile in _tile_bounds(base["rgb"].shape, box):
        if tile in patches:
            overlap = _overlap(box, tile)
            target = _region(_relative(overlap, box))
            sample = _region(_relative(overlap, tile))
            pixels, coverage = patches[tile]
            rgb[target], matte[target] = pixels[sample], coverage[sample]
    return rgb, matte


def _smooth_frame(frame):
    return frame.envelope if frame.angle else frame


def _smooth_scene(result, frame, rgb, matte):
    path = result.get("extension_scene")
    if path:
        return tifffile.memmap(path, mode="r")
    if not frame.angle:
        return tifffile.memmap(result["master"], mode="r")
    work = _smooth_frame(frame)
    basis = result.get("extension_basis")
    if basis:
        # Ordinary local edits update the photo while retaining the original
        # generated margin. Rebuild from those donors before adding the edits.
        donor = tifffile.memmap(basis["master"], mode="r")
        donor_matte = tifffile.memmap(basis["alpha"], mode="r")
        return work.update_scene(work.render(donor, donor_matte), rgb)
    return work.render(rgb, matte)


def _smooth_frame_regions(scene, frame, edit, matte_at, surfaces, *, cancel=None):
    """Solve the photographed edge and the generated backdrop in one native grid."""
    from .cleanup import clean_regions

    translated = _translated(edit, frame.x, frame.y)
    for box in _boxes(translated, scene.shape):
        for support, interior in _background_areas(edit, box):
            if cancel and cancel.is_set():
                return
            pixels = scene[_region(support)]
            source_box = _overlap(_relative(support, (-frame.x, -frame.y)), frame.intersection)
            layers = {key: np.zeros(pixels.shape[:2], value.dtype) for key, value in surfaces.items()}
            generated = np.ones(pixels.shape[:2], bool) if edit.get("remove_extension") else None
            matte = np.zeros(pixels.shape[:2], np.uint16)
            x0, y0, x1, y1 = source_box
            if x0 < x1 and y0 < y1:
                target = _region(_relative(source_box, (frame.x + support[0], frame.y + support[1])))
                region = _region(source_box)
                matte[target] = matte_at(source_box)
                for key, value in surfaces.items():
                    layers[key][target] = value[region]
                if generated is not None:
                    generated[target] = False
            if generated is not None:
                layers["generated"] = generated
            operation = _translated(translated, *support[:2])
            if (edit["kind"] == "smooth_background" and edit.get("smooth_algorithm") in (2, 3)
                    and support != interior):
                from .soften_background import apply

                output = apply(pixels, matte, layers, operation, core=_relative(interior, support))
            else:
                output = clean_regions(pixels, matte, layers, operation)
            source_core = _overlap(_relative(interior, (-frame.x, -frame.y)), source_box)
            if support != interior:
                output = output[_region(_relative(interior, support))].copy()
            yield interior, source_core, output


def _sync_smooth_scene(scene, frame, patches):
    for tile, (pixels, _) in patches.items():
        overlap = _overlap(frame.intersection, tile)
        if overlap[0] < overlap[2] and overlap[1] < overlap[3]:
            scene[_region(_relative(overlap, (frame.x, frame.y)))] = pixels[_region(_relative(overlap, tile))]


def _paint_background_scene(scene, frame, context, edit):
    passes = list(_smooth_passes(edit))
    if passes:
        for operation in passes:
            _paint_background_scene(scene, frame, context, operation)
        return
    patches = context["patches"]
    _require_remove_subject(context["matte"], patches, edit)
    _sync_smooth_scene(scene, frame, patches)

    def matte_at(box):
        return _reference_region((context["matte"], patches), box)

    regions = list(_smooth_frame_regions(scene, frame, edit, matte_at, context["surfaces"]))
    for box, source_box, output in regions:
        scene[_region(box)] = output
        if source_box[0] >= source_box[2] or source_box[1] >= source_box[3]:
            continue
        origin = frame.x + box[0], frame.y + box[1]
        for tile in _tile_bounds(context["rgb"].shape, source_box):
            overlap = _overlap(tile, source_box)
            working, matte = _read_working(context, patches, tile)
            region = _region(_relative(overlap, tile))
            sample = output[_region(_relative(overlap, origin))]
            if not np.array_equal(working[region], sample):
                working[region] = sample
                patches[tile] = working, matte


def _reference_region(reference, box):
    matte, patches = reference
    region = _region(box)
    if not patches:
        return matte[region]
    coverage = matte[region].copy()
    for tile in _tile_bounds(matte.shape, box):
        if tile in patches:
            overlap = _overlap(box, tile)
            target = _region(_relative(overlap, box))
            sample = _region(_relative(overlap, tile))
            coverage[target] = patches[tile][1][sample]
    return coverage


def _refine_guides(base, edit, reference):
    """Make one coarse prior and cut per wide stroke, independent of native tiles."""
    from functools import lru_cache

    @lru_cache(maxsize=8)
    def guide(index):
        stroke = edit["strokes"][index]
        (box,) = _boxes({**edit, "strokes": [stroke]}, base["matte"].shape)
        left, top, right, bottom = box
        h, w = bottom - top, right - left
        if h * w <= _WORK_PIXELS:
            return None
        scale = 384 / max(h, w)
        shape = tuple(max(1, round(dimension * scale)) for dimension in (h, w))
        # Downsample directly from mapped RGB. Only the single-channel
        # prior needs an assembled copy when other edits overlap the box.
        prior = refine.resize(_reference_region(reference, box), shape, cv.INTER_AREA)
        source = refine.resize(base["original"][_region(box)], shape, cv.INTER_AREA)
        return refine.gesture_guide(prior.astype(np.float32) / 65535, source,
                                    (left, top), (h, w), stroke)

    return guide


def lasso_shift_would_empty(edit, shape):
    """Check both footprints with the same support used by the local renderer."""
    shift = edit.get("shift_edge", 0)
    if shift >= 0:
        return False
    feather = edit.get("feather", 0)
    halo = max(128, ceil(abs(shift) + feather) + 20)
    has_unshifted = False
    for box in _boxes(edit, shape):
        for support, interior in _work_areas(box, halo):
            x0, y0, x1, y1 = support
            points = _translated(edit, x0, y0)["points"]
            size = y1 - y0, x1 - x0
            core = _region(_relative(interior, support))
            options = {"antialias": edit.get("antialias", True), "feather": feather}
            if lasso_coverage(size, points, shift=shift, **options)[core].any():
                return False
            if not has_unshifted:
                has_unshifted = lasso_coverage(size, points, **options)[core].any()
    return has_unshifted


def _require_remove_subject(matte, patches, edit):
    from .general_remove import DETAIL, is_next

    method = edit.get("remove_engine")
    if (edit.get("protect_subject") and (method == DETAIL or is_next(method))
            and not matte.any() and not any(m.any() for _, m in patches.values())):
        raise InvalidSample("No subject detected. Paint a mask or turn off Protect Subject.")


def _smooth_worker_count(edit, areas):
    if (len(areas) < 5 or edit.get("smooth_algorithm") != 3 or _background_halo(edit) < 512
            or len({stroke["radius"] for stroke in edit["strokes"]}) != 1):
        return 1
    largest = sorted(((right - left) * (bottom - top) for
                      (left, top, right, bottom), _ in areas), reverse=True)[:3]
    if largest[0] > 7_000_000:
        return 1
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        memory = 0
    return 3 if memory > 16 * 1024**3 and sum(largest) <= 14_000_000 else 2


def _smooth_source_regions(base, patches, edit, areas):
    from .soften_background import apply

    areas = list(areas)
    workers = _smooth_worker_count(edit, areas)

    def solve(piece):
        support, interior = piece
        rgb, matte = _read_working(base, patches, support)
        region = _region(support)
        layers = {key: values[region] for key, values in base["surfaces"].items()}
        operation = _translated(edit, *support[:2])
        core = _relative(interior, support) if support != interior else None
        output = apply(rgb, matte, layers, operation, core=core)
        if workers == 1:
            return support, interior, (rgb, matte, output)
        # Return only the pixels the main thread may publish. The large
        # filter halo can be released before the next worker starts.
        sample = _region(core) if core is not None else np.s_[:, :]
        return interior, interior, (rgb[sample].copy(), matte[sample].copy(), output[sample].copy())

    if workers == 1:
        yield from map(solve, areas)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        remaining = iter(areas)
        inflight = deque(pool.submit(solve, area) for area in islice(remaining, workers))
        for area in remaining:
            yield inflight.popleft().result()
            inflight.append(pool.submit(solve, area))
        while inflight:
            yield inflight.popleft().result()


def render_regions(base: dict, edit: dict, revision: int, *, scan=None) -> dict:
    """Render source-coordinate gestures to native dirty RGB and matte tiles."""
    patches = base.get("patches", {})
    if refine.edge_edit(edit):
        return {"revision": revision, "patches": _render_edges(base, patches, edit, scan)}
    passes = list(_smooth_passes(edit))
    if passes:
        updated = {}
        for i, operation in enumerate(passes):
            working = dict(base, patches={**patches, **updated})
            if base.get("tile_directory"):
                # Never truncate a prior pass's still-mapped donor tiles.
                folder = base["tile_directory"] / f"pass-{i}"
                folder.mkdir(mode=0o700)
                working["tile_directory"] = folder
            updated.update(render_regions(working, operation, revision)["patches"])
        return {"revision": revision, "patches": updated}
    _require_remove_subject(base["matte"], patches, edit)
    updates = {}
    shape = base["rgb"].shape
    reference = base.get("refine_reference")
    guides = None
    if edit["kind"] == "refine_mask" and edit.get("refine_algorithm") == refine.GUIDED_ALGORITHM:
        guides = _refine_guides(base, edit, reference or (base["matte"], patches))
    halo = max(128, ceil(abs(edit.get("shift_edge", 0)) + edit.get("feather", 0)) + 20,
               *(ceil(abs(stroke.get("shift_edge", 0))) + 20 for stroke in edit.get("strokes", ())))
    if edit["kind"] == "refine_mask":
        halo = max(halo, max((refine.brush_context(stroke["radius"])
                              + ceil(abs(stroke.get("shift_edge", edit.get("shift_edge", 0))))
                              for stroke in edit.get("strokes", ())), default=0))
    elif refine.shift_selection_edit(edit):
        halo = max(halo, max((refine.shift_selection_context(edit, stroke)
                              for stroke in edit.get("strokes", ()) if not stroke.get("erase")), default=0))
    elif edit["kind"] == ERASER:
        halo = 0
    for box in _boxes(edit, shape):
        if edit["kind"] in BACKGROUND_TOOLS:
            areas = _background_areas(edit, box)
        elif guides is not None:
            areas = _work_areas(box, halo, strips=True)
        else:
            areas = _work_areas(box, halo)
        if edit["kind"] == "smooth_background" and edit.get("smooth_algorithm") in (2, 3):
            regions = _smooth_source_regions(base, patches, edit, areas)
        else:
            regions = ((support, interior, None) for support, interior in areas)
        for support, interior, smooth in regions:
            if smooth is not None:
                rgb, matte, output = smooth
                coverage = matte
            else:
                rgb, matte, output, coverage = _render_source_region(
                    base, patches, edit, support, guides, reference, scan)
            _record_local_tiles(base, patches, updates, support, interior, rgb, matte, output, coverage)
    return {"revision": revision, "patches": updates}


def _record_local_tiles(base, patches, updates, support, interior, rgb, matte, output, coverage, *, changed_only=False):
    shape = base["rgb"].shape
    for tile in _tile_bounds(shape, interior):
        overlap = _overlap(tile, interior)
        sample = _region(_relative(overlap, support))
        if (np.array_equal(rgb[sample], output[sample])
                and np.array_equal(matte[sample], coverage[sample])):
            continue
        if tile not in updates:
            tile_pixels, tile_matte = _read_working(base, patches, tile)
            directory = base.get("tile_directory")
            if directory:
                name = f"{tile[0]}-{tile[1]}"
                stored = np.lib.format.open_memmap(
                    directory / (name + "-rgb.npy"), mode="w+", dtype=np.uint16, shape=tile_pixels.shape,
                )
                selection = np.lib.format.open_memmap(
                    directory / (name + "-matte.npy"), mode="w+", dtype=np.uint16, shape=tile_matte.shape,
                )
                stored[:], selection[:] = tile_pixels, tile_matte
                tile_pixels, tile_matte = stored, selection
            updates[tile] = tile_pixels, tile_matte
        target = _region(_relative(overlap, tile))
        if changed_only:
            changed = (matte[sample] != coverage[sample]) | np.any(rgb[sample] != output[sample], axis=2)
            updates[tile][0][target][changed] = output[sample][changed]
            updates[tile][1][target][changed] = coverage[sample][changed]
        else:
            updates[tile][0][target] = output[sample]
            updates[tile][1][target] = coverage[sample]


def _render_edges(base, patches, edit, scan):
    from .refine_edge import (
        STUDIO_METHODS, apply_coarse, coarse_repair, context_box, edge_method,
        repairs, solve_repair, studio_repair_regions,
    )

    updates = {}
    shape = base["matte"].shape
    method = edge_method(edit)
    solver = getattr(scan, "edge", solve_repair)

    def read_matte(box):
        return _reference_region((base["matte"], patches), box)

    for group in repairs(shape, edit.get("strokes", ()), clip=edit.get("edge_clip"),
                         algorithm=edit.get("refine_algorithm")):
        if method in STUDIO_METHODS:
            for read, interior, matte, coverage in studio_repair_regions(
                    read_matte, base["original"], group, method=method, solver=solver):
                if np.array_equal(matte, coverage):
                    continue
                rgb, _ = _read_working(base, patches, read)
                region = _region(read)
                output = _selection_rgb(base, region, rgb, matte, coverage)
                _record_local_tiles(base, patches, updates, read, interior, rgb, matte,
                                    output, coverage, changed_only=True)
            continue
        support = context_box(group, shape)
        left, top, right, bottom = support
        plan = None
        if (right - left) * (bottom - top) > 1_500_000:
            region = _region(support)
            original_matte = _reference_region((base["matte"], patches), support)
            plan = coarse_repair(original_matte, base["original"][region], group, support, method=method)
        areas = _work_areas(support, halo=32, budget_scale=.55) if plan is not None else ((support, group.box),)
        for read, interior in areas:
            interior = _overlap(interior, group.box)
            if interior is None:
                continue
            rgb, matte = _read_working(base, patches, read)
            region = _region(read)
            source = base["original"][region]
            if plan is None:
                coverage = solver(matte, source, group, origin=read[:2], method=method)
            else:
                coverage = apply_coarse(matte, source, group, read, plan)
            output = _selection_rgb(base, region, rgb, matte, coverage)
            _record_local_tiles(base, patches, updates, read, interior, rgb, matte, output, coverage, changed_only=True)
    return updates


def _selection_rgb(base, region, rgb, before, after):
    if base.get("original_only"):
        return rgb
    return _recompose(rgb, before, after, base["original"][region],
                      base["plate"][region], base.get("profile"))


def _render_source_region(base, patches, edit, support, guides, reference, scan):
    rgb, matte = _read_working(base, patches, support)
    region = _region(support)
    operation = _translated(edit, *support[:2])
    if operation["kind"] in SUBJECT_TOOLS:
        options = {"scan": scan} if scan is not None else {}
        if reference is not None and refine.progressive_edit(operation):
            options["reference"] = _reference_region(reference, support)
        if guides is not None:
            options.update(guides=guides, origin=support[:2])
        coverage = refine.refine_regions(matte, base["original"][region], operation, **options)
        output = _selection_rgb(base, region, rgb, matte, coverage)
    elif operation["kind"] == ERASER:
        output = paint_original(rgb, base["original"][region], edit,
                                bounds=base.get("bounds"), origin=support[:2])
        if "original_coverage" in base:
            generated = base["original_coverage"][region] == 0
            output[generated] = rgb[generated]
        coverage = matte
    else:
        from .cleanup import clean_regions

        surfaces = {key: value[region] for key, value in base["surfaces"].items()}
        output = clean_regions(rgb, matte, surfaces, operation)
        coverage = matte
    return rgb, matte, output, coverage


def _write_mask_proxy(path, data):
    success, encoded = cv.imencode(".png", data)
    if not success:
        raise OSError("Could not write the local mask preview")
    encoded.tofile(path)


def _aligned_span(start, stop, native, reduced):
    groups = gcd(native, reduced)
    step, output = native // groups, reduced // groups
    first, last = start // step, (stop + step - 1) // step
    return first * step, last * step, first * output, last * output


def _write_local_preview(attempt, initial, source, patches, profile, notify):
    preview = attempt / "preview.tif"
    mask = attempt / "preview-mask.png"
    if initial is None:
        rgb = preview_pixels(tifffile.memmap(source["master"], mode="r"), 1024)
        matte = preview_pixels(tifffile.memmap(source["alpha"], mode="r"), 1024)
        if patches:
            # Small images may be returned as a read-only view of the native TIFF.
            rgb = rgb if rgb.flags.writeable else rgb.copy()
            matte = matte if matte.flags.writeable else matte.copy()
    else:
        rgb = tifffile.imread(initial["preview"])
        matte = cv.imread(initial["preview_mask"], cv.IMREAD_UNCHANGED)
    frame = Frame.from_record(source["frame"]) if source.get("frame") else None
    shape = (frame.height, frame.width) if frame else source["source_shape"]
    height, width = shape
    dx, dy = (frame.x, frame.y) if frame else (0, 0)
    if patches:
        # Only resize at common source/destination boundaries. At a fractional
        # scale each output pixel can straddle multiple unrelated dirty tiles.
        # Private mappings keep preceding revisions immutable and only copy
        # the pages we touch. Coprime dimensions need the complete axis.
        layers = (("master", rgb), ("alpha", matte))
        for channel, (path, proxy) in enumerate(layers):
            pixels = tifffile.memmap(source[path], mode="c")
            x0, y0, x1, y1 = width, height, 0, 0
            for tile, values in patches.items():
                box = _relative(tile, (dx, dy))
                visible = _overlap(box, (0, 0, width, height))
                left, top, right, bottom = visible
                if right <= left or bottom <= top:
                    continue
                piece = values[channel][_region(_relative(visible, box))]
                if np.array_equal(pixels[_region(visible)], piece):
                    continue
                pixels[_region(visible)] = piece
                x0, x1 = min(x0, left), max(x1, right)
                y0, y1 = min(y0, top), max(y1, bottom)
            if x0 < x1:
                a, b, i, j = _aligned_span(x0, x1, width, proxy.shape[1])
                c, d, k, l = _aligned_span(y0, y1, height, proxy.shape[0])
                cv.resize(pixels[c:d, a:b], (j-i, l-k), dst=proxy[k:l, i:j],
                          interpolation=cv.INTER_AREA)
            del pixels
    tifffile.imwrite(preview, rgb, photometric="rgb", iccprofile=profile, metadata=None)
    _write_mask_proxy(mask, matte)
    event = {
        "preview": str(preview), "preview_mask": str(mask), "shape": list(shape),
        **({"frame": frame.record} if frame else {}),
    }
    if notify:
        notify(event)
    return event


def _empty_master(path, template, shape, profile):
    with tifffile.TiffFile(template) as tiff:
        tags = tiff.pages[0].tags
        copied = [
            (key, "s", 0, str(tags[key].value).encode("ascii", "replace"), False)
            for key in (271, 272, 306, 315, 33432) if key in tags
        ]
        resolution = tuple(tags[key].value for key in (282, 283)) if all(
            key in tags for key in (282, 283)
        ) else None
        resolution_unit = tags[296].value if 296 in tags else None
    return tifffile.memmap(
        path, shape=shape, dtype=np.uint16, photometric="rgb", iccprofile=profile,
        resolution=resolution, resolutionunit=resolution_unit, extratags=copied,
        software=False, metadata=None,
    )


def _empty_matte(path, shape):
    return tifffile.memmap(path, shape=shape, dtype=np.uint16, photometric="minisblack", metadata=None)


def _copy_native(source, target):
    """Use copy-on-write on macOS scratch volumes when available."""
    if sys.platform == "darwin":
        clone = ctypes.CDLL(None).clonefile
        clone.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
        clone.restype = ctypes.c_int
        if clone(os.fsencode(source), os.fsencode(target), 0) == 0:
            return tifffile.memmap(target, mode="r+")
    shutil.copyfile(source, target)
    return tifffile.memmap(target, mode="r+")


def _save_refine_reference(reference, path):
    matte, patches = reference
    source = Path(matte.filename)
    if not patches:
        try:
            os.link(source, path)
        except OSError:
            _copy_native(source, path)
        return
    destination = _copy_native(source, path)
    for tile, (_, coverage) in patches.items():
        destination[_region(tile)] = coverage
    destination.flush()


def _render_local(job, attempt, stage, publish, base, edits, previous):
    initial = base["result"]
    if not edits:
        return {**initial, "revision": job["revision"], "local_base": base, "local_operations": []}

    started = monotonic()
    if stage:
        stage("repair", None)
    prefix = (previous or {}).get("local_operations", ())
    use_previous = (bool(prefix) and previous.get("local_base") is base
                    and list(prefix) == edits[:len(prefix)])
    reference_path = (previous or {}).get("refine_reference")
    last_subject = next((op for op in reversed(prefix) if op["kind"] in SUBJECT_TOOLS), None)
    same_reference = last_subject is not None and refine.progressive_edit(last_subject)
    if use_previous and same_reference:
        use_previous = bool(reference_path and Path(reference_path).is_file())
    working = previous if use_previous else initial
    master = working.get("source_master", working["master"])
    native = working.get("source_native_masks", working["native_masks"])
    profile = worker._tiff_format(Path(master))[1]
    frame = Frame.from_record(working["frame"]) if working.get("frame") else None
    smooth_frame = _smooth_frame(frame) if frame and frame.extends_source else None
    context = {
        "rgb": tifffile.memmap(master, mode="r"),
        "matte": tifffile.memmap(native["subject"], mode="r"),
        "original": tifffile.memmap(base["original"], mode="r"),
        "plate": tifffile.memmap(base["plate"], mode="r"),
        "surfaces": {key: tifffile.memmap(native[key], mode="r") for key in ("floor", "shadow")},
        "profile": profile,
        "bounds": frame.intersection if frame else None,
        "original_only": bool(working.get("original_only")),
    }
    if "original_coverage" in base:
        context["original_coverage"] = tifffile.memmap(base["original_coverage"], mode="r")
    warnings = list(working["warnings"])
    patches = context["patches"] = {}
    if use_previous and same_reference:
        context["refine_reference"] = (tifffile.memmap(reference_path, mode="r"), {})
    attempt.mkdir(mode=0o700, parents=True)
    try:
        offset = len(prefix) if use_previous else 0
        unchanged_refine = False
        update_extension = False
        scene = None

        def working_scene():
            path = attempt / ("extension-scene.tif" if frame.angle else "framed.tif")
            shape = (smooth_frame.height, smooth_frame.width, 3)
            output = _empty_master(path, master, shape, profile)
            regenerate = update_extension or (patches and not working.get("fixed_extension"))
            if regenerate and not working.get("extension_scene"):
                # Match a new snapshot of the preceding source-only edits.
                bounds = smooth_frame.intersection
                rgb = context["rgb"].copy()
                matte = context["matte"].copy()
                rgb[_region(bounds)], matte[_region(bounds)] = _read_working(context, patches, bounds)
                smooth_frame.render(rgb, matte, output=output)
            else:
                previous_scene = _smooth_scene(working, frame, context["rgb"], context["matte"])
                for row in range(0, len(output), _TILE):
                    output[row:row+_TILE] = previous_scene[row:row+_TILE]
            return output

        for index, edit in enumerate(edits[offset:], start=offset):
            directory = attempt / f"tiles-{index}"
            directory.mkdir(mode=0o700)
            context["tile_directory"] = directory
            if refine.progressive_edit(edit):
                if "refine_reference" not in context:
                    context["refine_reference"] = context["matte"], patches.copy()
            elif edit["kind"] in SUBJECT_TOOLS:
                context.pop("refine_reference", None)
            try:
                paint_extension = (
                    (edit["kind"] == "smooth_background" and edit.get("smooth_extension"))
                    or (edit["kind"] == "remove_background" and edit.get("remove_extension"))
                )
                if smooth_frame and scene is None and "eraser_frame" in edit:
                    # Freeze the margin before source restoration changes its donors.
                    scene = working_scene()
                if smooth_frame and paint_extension:
                    if scene is None:
                        scene = working_scene()
                    _paint_background_scene(scene, smooth_frame, context, edit)
                    continue
                updated = render_regions(context, edit, job["revision"])["patches"]
                if index == len(edits) - 1 and edit["kind"] == "refine_mask":
                    # Preserve this commit. It may anchor later progressive edits.
                    unchanged_refine = not updated
                patches.update(updated)
                if frame and edit["kind"] == "smooth_background":
                    update_extension |= any(frame.touches_extension(tile) for tile in updated)
            except InvalidSample as error:
                if previous is not None and (index >= len(prefix) or edit != prefix[index]):
                    raise InvalidSample(
                        f"Could not apply the local edit. {error}. "
                        "Try a smaller stroke that leaves nearby clean backdrop visible."
                    ) from error
                warnings.append(f"Local edit needs review. {error}")
        source_shape = context["rgb"].shape[:2]
        # Retouch can show a native lasso patch. Publishing the 1024-pixel
        # whole-photo proxy flashes between two sampling grids at Fit.
        preview_callback = None if edits[-1]["kind"] in {"lasso", "polygonal_lasso"} else publish
        full_preview = bool(update_extension or scene is not None or working.get("extension_scene")
                            or (frame and frame.angle))
        if not full_preview:
            initial_preview = _local_preview_base(base)
            # A preceding private proxy could already include pixels from
            # the old shared preview. Downsample the native revision instead.
            if initial_preview is not None and use_previous:
                initial_preview = working["local_preview"]
            transient = _write_local_preview(
                attempt, initial_preview,
                {**working, "source_shape": source_shape}, patches, profile, preview_callback,
            )
        timings = {"repair": monotonic() - started}
        if stage:
            stage("repair", timings["repair"])
            stage("write_verify", None)
        started = monotonic()
        predecessor = {**working, "fixed_extension": False} if update_extension else working
        if scene is None and working.get("extension_scene"):
            scene = working_scene()
        if scene is not None:
            _sync_smooth_scene(scene, smooth_frame, patches)
            scene.flush()
        result = _assemble(predecessor, master, native, attempt, patches, profile, scene=scene)
        if full_preview:
            transient = _write_local_preview(
                attempt, None, {**result, "source_shape": source_shape}, {}, profile, preview_callback,
            )
        result.pop("refine_reference", None)
        if "refine_reference" in context:
            path = attempt / "refine-reference.tif"
            _save_refine_reference(context["refine_reference"], path)
            result["refine_reference"] = str(path)
        approved = _digest(result["master"])
        timings["write_verify"] = monotonic() - started
        diagnostics = attempt / "metrics.json"
        metadata = json.loads(Path(initial["diagnostics"]).read_text(encoding="utf-8"))
        metadata.update(warnings=warnings, timings=timings, elapsed=sum(timings.values()))
        diagnostics.write_text(json.dumps(metadata), encoding="utf-8")
        if stage:
            stage("write_verify", timings["write_verify"])
        return {
            **result, "warnings": warnings, "timings": timings, "diagnostics": str(diagnostics),
            "approved_master_sha256": approved, "revision": job["revision"],
            "local_base": base, "local_operations": edits, "local_preview": transient,
            "unchanged_refine": unchanged_refine,
        }
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise
    finally:
        patches.clear()
        for directory in attempt.glob("tiles-*"):
            shutil.rmtree(directory, ignore_errors=True)


def _assemble(preceding, template, native, attempt, patches, profile, *, scene=None):
    source_master = attempt / "master.tif"
    source_alpha = attempt / "alpha.tif"
    rgb = _copy_native(template, source_master)
    matte = _copy_native(native["subject"], source_alpha)
    for tile, (pixels, coverage) in patches.items():
        rgb[_region(tile)] = pixels
        matte[_region(tile)] = coverage
    rgb.flush()
    matte.flush()
    master, alpha = source_master, source_alpha
    native_masks = {**native, "subject": str(source_alpha)}
    masks = {**preceding.get("source_masks", preceding["masks"]), "subject": str(source_alpha)}
    result = {key: value for key, value in preceding.items() if key != "repair_base"}
    if preceding.get("frame"):
        frame = Frame.from_record(preceding["frame"])
        master = attempt / "framed.tif"
        alpha = attempt / "framed-alpha.tif"
        framed = (scene if scene is not None and not frame.angle else
                  _empty_master(master, template, (frame.height, frame.width, 3), profile))
        framed_matte = _empty_matte(alpha, (frame.height, frame.width))
        if scene is not None:
            if frame.angle:
                frame._warp(scene, framed, frame.envelope, cv.BORDER_REPLICATE)
            result["extension_scene"] = str(scene.filename if frame.angle else master)
            result.pop("extension_basis", None)
        elif preceding.get("fixed_extension"):
            existing = tifffile.memmap(preceding["master"], mode="r")
            for row in range(0, len(framed), _TILE):
                framed[row:row+_TILE] = existing[row:row+_TILE]
            frame.update_scene(framed, rgb)
            if frame.angle and frame.extends_source and "extension_basis" not in result:
                result["extension_basis"] = {"master": template, "alpha": native["subject"]}
        else:
            frame.render(rgb, matte, output=framed)
            result.pop("extension_basis", None)
        x0, y0, x1, y1 = frame.intersection
        if frame.angle:
            framed_matte[:] = frame.matte(matte)
        else:
            framed_matte[y0-frame.y:y1-frame.y, x0-frame.x:x1-frame.x] = matte[y0:y1, x0:x1]
        framed.flush()
        framed_matte.flush()
        result.update(
            source_master=str(source_master), source_alpha=str(source_alpha),
            source_native_masks=native_masks, source_masks=masks,
        )
        native_masks = {**preceding["native_masks"], "subject": str(alpha)}
        masks = {**preceding["masks"], "subject": str(alpha)}
        shape = framed.shape
    else:
        shape = rgb.shape
    if worker._tiff_format(master) != (shape, profile, 1, tifffile.COMPRESSION.NONE):
        raise ValueError("Local edit master failed TIFF verification")
    return {
        **result, "master": str(master), "alpha": str(alpha), "native_masks": native_masks,
        "masks": masks,
    }
