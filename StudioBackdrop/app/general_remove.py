"""Adaptive removal in native, oriented RGB. Never fetch weights while editing."""

from enum import IntEnum
from functools import lru_cache
import os
from pathlib import Path
import sys

import cv2 as cv
import numpy as np

from . import models
from .sampling import InvalidSample, fit_plane


# https://huggingface.co/Carve/LaMa-ONNX/blob/main/lama_fp32.onnx
LAMA = {
    "filename": "lama_fp32.onnx",
    "size": 208044816,
    "sha256": "1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6",
}
CLASSIC = "adaptive-1"
HYBRID = CLASSIC + "+lama-" + LAMA["sha256"][:8]
DETAIL = HYBRID + "+detail2"
NEXT_CLASSIC = CLASSIC + "+detail3"
NEXT = HYBRID + "+detail3"
BACKGROUND_CLASSIC = NEXT_CLASSIC + "+background"
BACKGROUND = NEXT + "+background"
SURFACE_CLASSIC = BACKGROUND_CLASSIC + "+boundary"
SURFACE = BACKGROUND + "+boundary"
SEAM_CLASSIC = SURFACE_CLASSIC + "+seam"
SEAM = SURFACE + "+seam"
EDGE_CLASSIC = SEAM_CLASSIC + "+edge"
EDGE = SEAM + "+edge"
PAPER_CLASSIC = EDGE_CLASSIC + "+paper"
PAPER = EDGE + "+paper"
STABLE_CLASSIC = PAPER_CLASSIC + "+stable"
STABLE = PAPER + "+stable"
GRADIENT_CLASSIC = STABLE_CLASSIC + "+gradient"
GRADIENT = STABLE + "+gradient"
PROFILE_CLASSIC = GRADIENT_CLASSIC + "+profile"
PROFILE = GRADIENT + "+profile"
SPOTS_CLASSIC = PROFILE_CLASSIC + "+spots"
SPOTS = PROFILE + "+spots"
RECONSTRUCT_CLASSIC = SPOTS_CLASSIC + "+reconstruct"
RECONSTRUCT = SPOTS + "+reconstruct"
GRAIN_CLASSIC = RECONSTRUCT_CLASSIC + "+grain"
GRAIN = RECONSTRUCT + "+grain"
FRAME_PROFILE_CLASSIC = GRAIN_CLASSIC + "+frame-profile"
FRAME_PROFILE = GRAIN + "+frame-profile"
SEAM_MATCH_CLASSIC = FRAME_PROFILE_CLASSIC + "+seam-match"
SEAM_MATCH = FRAME_PROFILE + "+seam-match"
SCALED_SURFACE_CLASSIC = SEAM_MATCH_CLASSIC + "+scaled-surface"
SCALED_SURFACE = SEAM_MATCH + "+scaled-surface"
MATERIAL_EDGE_CLASSIC = SCALED_SURFACE_CLASSIC + "+material-edge"
MATERIAL_EDGE = SCALED_SURFACE + "+material-edge"
SUBJECT_FIRST_CLASSIC = MATERIAL_EDGE_CLASSIC + "+subject-first"
SUBJECT_FIRST = MATERIAL_EDGE + "+subject-first"
CONTEXT = 192


class _Revision(IntEnum):
    ADAPTIVE = 0
    DETAIL = 1
    NEXT = 2
    BACKGROUND = 3
    SURFACE = 4
    SEAM = 5
    EDGE = 6
    PAPER = 7
    STABLE = 8
    GRADIENT = 9
    PROFILE = 10
    SPOTS = 11
    RECONSTRUCT = 12
    GRAIN = 13
    FRAME_PROFILE = 14
    SEAM_MATCH = 15
    SCALED_SURFACE = 16
    MATERIAL_EDGE = 17
    SUBJECT_FIRST = 18


# New work uses full reconstruction. Serialized IDs retain their
# original reconstruction pipeline and whether they can use LaMa.
_REPLAY = {
    CLASSIC: (_Revision.ADAPTIVE, False),
    HYBRID: (_Revision.ADAPTIVE, True),
    DETAIL: (_Revision.DETAIL, True),
    **{
        name: (revision, use_model)
        for revision, classical, hybrid in (
            (_Revision.NEXT, NEXT_CLASSIC, NEXT),
            (_Revision.BACKGROUND, BACKGROUND_CLASSIC, BACKGROUND),
            (_Revision.SURFACE, SURFACE_CLASSIC, SURFACE),
            (_Revision.SEAM, SEAM_CLASSIC, SEAM),
            (_Revision.EDGE, EDGE_CLASSIC, EDGE),
            (_Revision.PAPER, PAPER_CLASSIC, PAPER),
            (_Revision.STABLE, STABLE_CLASSIC, STABLE),
            (_Revision.GRADIENT, GRADIENT_CLASSIC, GRADIENT),
            (_Revision.PROFILE, PROFILE_CLASSIC, PROFILE),
            (_Revision.SPOTS, SPOTS_CLASSIC, SPOTS),
            (_Revision.RECONSTRUCT, RECONSTRUCT_CLASSIC, RECONSTRUCT),
            (_Revision.GRAIN, GRAIN_CLASSIC, GRAIN),
            (_Revision.FRAME_PROFILE, FRAME_PROFILE_CLASSIC, FRAME_PROFILE),
            (_Revision.SEAM_MATCH, SEAM_MATCH_CLASSIC, SEAM_MATCH),
            (_Revision.SCALED_SURFACE, SCALED_SURFACE_CLASSIC, SCALED_SURFACE),
            (_Revision.MATERIAL_EDGE, MATERIAL_EDGE_CLASSIC, MATERIAL_EDGE),
            (_Revision.SUBJECT_FIRST, SUBJECT_FIRST_CLASSIC, SUBJECT_FIRST),
        )
        for name, use_model in ((classical, False), (hybrid, True))
    },
}

# Historical comparison scripts also use these lookups.
BACKGROUND_ENGINES = {name: NEXT if use_model else NEXT_CLASSIC
                      for name, (revision, use_model) in _REPLAY.items()
                      if revision >= _Revision.BACKGROUND}
EDGE_ENGINES = tuple(name for name, (revision, _) in _REPLAY.items() if revision >= _Revision.EDGE)
STABLE_ENGINES = tuple(name for name, (revision, _) in _REPLAY.items() if revision >= _Revision.STABLE)


def is_next(method):
    return isinstance(method, str) and _REPLAY.get(method, (-1, False))[0] >= _Revision.NEXT


def _weights():
    if getattr(sys, "frozen", False):
        from .preflight import frozen_core_directory
        root = frozen_core_directory(Path(sys._MEIPASS))
    else:
        import studio_backdrop
        root = Path(os.environ.get("STUDIO_MODEL_DIR",
                                   Path(studio_backdrop.__file__).resolve().parents[2] / "models"))
    return root / LAMA["filename"]


def _model_available():
    return models._verified(_weights(), LAMA)


def engine():
    """Pin the available repair pipeline when the user commits the edit."""
    return SUBJECT_FIRST if _model_available() else SUBJECT_FIRST_CLASSIC


@lru_cache(maxsize=1)
def _session(path):
    runtime = models.runtime()
    runtime.disable_telemetry_events()
    options = runtime.SessionOptions()
    options.intra_op_num_threads = min(6, os.cpu_count() or 1)
    return runtime.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


@lru_cache(maxsize=1)
def _metal_available():
    # Importing MLX without a GPU can abort a headless macOS worker.
    if sys.platform != "darwin":
        return False
    import ctypes
    try:
        metal = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
        return bool(metal.MTLCreateSystemDefaultDevice())
    except (OSError, AttributeError):
        return False


def prime():
    """Best effort only. Model verification is repeated on real edits."""
    try:
        if _metal_available() and _model_available():
            from .remove_metal import weights
            weights(_weights())
    except (ImportError, RuntimeError, ValueError, MemoryError, OSError):
        pass


def _predict(image, unavailable, *, accelerate=False):
    path = _weights()
    if not models._verified(path, LAMA):
        raise InvalidSample("Restore the verified local LaMa model to replay this Remove edit.")
    # Fit a square model input without distorting straight lines or dropping
    # narrow masks while resampling. Padding mirrors both image and exclusions.
    h, w = unavailable.shape
    ratio = 512 / max(h, w)
    size = max(1, round(w * ratio)), max(1, round(h * ratio))
    top, left = (512 - size[1]) // 2, (512 - size[0]) // 2

    def square(array):
        crop = cv.resize(array, size, interpolation=cv.INTER_AREA if ratio < 1 else cv.INTER_LINEAR)
        return cv.copyMakeBorder(crop, top, 512-size[1]-top, left, 512-size[0]-left, cv.BORDER_REFLECT)

    pixels = square(image).astype(np.float32) / 65535
    holes = square(unavailable.astype(np.float32)) > 0
    pixels[holes] = 0
    result = None
    if accelerate and _metal_available():
        try:
            from .remove_metal import predict

            result = predict(path, pixels, holes)
            if not np.isfinite(result).all():
                result = None
        except (ImportError, RuntimeError, ValueError, MemoryError, OSError):
            # Headless workers and systems without Metal use the verified CPU graph.
            result = None
    if result is None:
        result = _cpu(path, pixels, holes)
    crop = result[top:top + size[1], left:left + size[0]]
    result = cv.resize(crop, (w, h), interpolation=cv.INTER_CUBIC)
    result *= 257
    return result


def _cpu(path, pixels, holes):
    inputs = {"image": pixels.transpose(2, 0, 1)[None].copy(),
              "mask": holes[None, None].astype(np.float32)}
    try:
        result = _session(path).run(["output"], inputs)[0][0].transpose(1, 2, 0)
    except Exception as error:
        # Runtime errors must not change the appearance of already saved edits.
        raise InvalidSample("Local Remove model failed. Check its installation and retry.") from error
    if not np.isfinite(result).all():
        raise InvalidSample("Local Remove returned an invalid image.")
    return result


def _textured(rgb, donors, distance, floor, *, detail=False):
    """Can a single smooth surface on each side account for the clean rim?"""
    from .cleanup import _has_floor_edge

    near = donors & (distance <= 18)
    sides = (~floor, floor) if _has_floor_edge(rgb, floor, donors, distance) else (True,)
    for side in sides:
        y, x = np.nonzero(near & side)
        if len(y) < 8:
            continue
        step = max(1, len(y) // 6000)
        xy = np.column_stack((x[::step], y[::step]))
        values = rgb[y[::step], x[::step]].astype(np.float32)
        try:
            residual = np.max(abs(values - fit_plane(xy, values)(xy)), axis=1)
        except InvalidSample:
            return True
        if np.quantile(residual, .95) > 2000 or np.quantile(residual, .99) > 3500:
            # A broad, clean light falloff also has high plane error. Verify
            # local detail before replacing the specialized shadow repair.
            usable = cv.erode(donors.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ring = near & usable & side
            if ring.sum() < 8:
                return True
            blurred = cv.blur(rgb, (3, 3))
            high = np.max(abs(blurred[ring].astype(np.int32) - rgb[ring]), axis=1)
            if detail:
                # A long, clean edge can occupy less than 1% of the ring.
                # Check for a sustained step over a wider baseline.
                kernel = np.ones((7, 7), np.uint8)
                interior = cv.erode(donors.astype(np.uint8), kernel).astype(bool)
                gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
                jumps = cv.morphologyEx(gray, cv.MORPH_GRADIENT, kernel)
                if np.count_nonzero(near & side & interior & (jumps > 12000)) >= 24:
                    return True
            if np.quantile(high, .9) > 900 or np.quantile(high, .99) > 1600:
                return True
    return False


def _matching_patch(rgb, component, clean, distance):
    """Find a complete unpainted repeat, using only the outer rim to score it."""
    padding = 8
    x, y, w, h = cv.boundingRect(component.view(np.uint8))
    height, width = component.shape
    if (min(x, y, width-x-w, height-y-h) < padding or min(w, h) > CONTEXT
            or component.size > 2_000_000):
        return None
    box = np.s_[y-padding:y+h+padding, x-padding:x+w+padding]
    rim = clean[box] & (distance[box] <= padding)
    if rim.sum() < 20:
        return None

    # Mask both the candidate repair area and its rim against the whole
    # group's exclusions. Matching only the rim could copy another defect.
    footprint = component[box] | rim
    overlap = cv.matchTemplate((~clean).astype(np.float32), footprint.astype(np.float32),
                               cv.TM_CCORR)
    if overlap.min() > .5:
        return None
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY).astype(np.float32) / 65535
    score = cv.matchTemplate(gray, gray[box], cv.TM_SQDIFF, mask=rim.astype(np.uint8))
    score[overlap > .5] = np.inf
    sy, sx = np.unravel_index(np.argmin(score), score.shape)
    source = np.s_[sy:sy + rim.shape[0], sx:sx + rim.shape[1]]
    if not clean[source][footprint].all():
        return None
    difference = rgb[box][rim].astype(np.float32) - rgb[source][rim]
    bias = np.median(difference, axis=0)
    error = np.max(abs(difference - bias), axis=1)
    spread = np.max(rgb[box][rim].std(axis=0))
    if np.mean(error) > max(420, spread * .18) or np.quantile(error, .97) > max(1200, spread * .5):
        return None
    return rgb[source][component[box]].astype(np.float32) + bias


def _repair(rgb, component, donors, distance, use_model, detail=False, multiscale=False,
            stable=False, *, predictor=None):
    match = _matching_patch(rgb, component, donors, distance)
    if match is not None:
        return match

    missing = ~donors
    if use_model and component.sum() >= 48 and donors.mean() > .08:
        predict = _predict if predictor is None else predictor
        if detail:
            from .remove_detail import finish, restore_multiscale

            prediction = predict(rgb, missing, accelerate=True)
            values = finish(rgb, prediction, component, donors, distance)
            if multiscale:
                values = restore_multiscale(rgb, prediction, values, component, donors, distance)
            return values
        return predict(rgb, missing)[component]

    # Small holes and installations without the model stay native depth.
    # OpenCV's multi-channel inpainting would otherwise require 8-bit RGB.
    if stable:
        from .remove_detail import classical_texture

        textured = classical_texture(rgb, component, donors, distance)
        if textured is not None:
            return textured
    mask = missing.astype(np.uint8)
    return np.column_stack([cv.inpaint(channel, mask, 3, cv.INPAINT_NS)[component]
                            for channel in cv.split(rgb)])



def _repair_isolated(rgb, component, donors, distance, use_model, *, predictor=None):
    """Replace a coherent opaque color while preserving most of loose paint."""
    from .remove_isolated import opaque_color

    core = opaque_color(rgb, component, donors, distance)
    if core is None:
        return None
    depth = cv.distanceTransform(core.view(np.uint8), cv.DIST_L2, 5).max()
    limit = (4 if depth > 22 else 12) if use_model else 2
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (limit * 2 + 1, limit * 2 + 1))
    target = (cv.dilate(core.view(np.uint8), kernel) != 0) & component
    usable = donors | (component & ~target)
    if use_model:
        predict = _predict if predictor is None else predictor
        values = predict(rgb, ~usable, accelerate=True)[target]
    else:
        mask = (~usable).astype(np.uint8)
        values = np.column_stack([cv.inpaint(channel.astype(np.float32), mask, 3, cv.INPAINT_TELEA)[target]
                                  for channel in cv.split(rgb)])
    # Reject a candidate that still contains the anomalous color. Both
    # modes must make a clear change to the detected opaque core.
    original = rgb[component].astype(np.float32)
    selected = target[component]
    edited_core = core[target]
    old = original[core[component]]
    new = values[edited_core]
    def chroma(pixels):
        return pixels - pixels.mean(axis=1, keepdims=True)
    axis = chroma(old).mean(axis=0)
    axis /= max(np.linalg.norm(axis), 1.)
    reduction = np.median((chroma(old) - chroma(new)) @ axis)
    if reduction < 5200:
        return None
    depth = cv.distanceTransform(target.view(np.uint8), cv.DIST_L2, 5)[target]
    blend = np.minimum(1., depth / min(limit, 6))
    original_target = original[selected]
    original[selected] = original_target + blend[:, None] * (values - original_target)
    return original

def apply(image, coverage, surfaces, edit, weight):
    """Handle each disjoint gesture according to its own surrounding detail."""
    from .cleanup import _clean_weight, _has_floor_edge

    saved_method = edit.get("remove_engine")
    if not saved_method:
        saved_method = PAPER if _model_available() else PAPER_CLASSIC
    replay = _REPLAY.get(saved_method) if isinstance(saved_method, str) else None
    if replay is None:
        raise InvalidSample("This Remove edit requires an unavailable repair engine.")
    revision, use_model = replay
    detail = revision >= _Revision.DETAIL
    multiscale = revision >= _Revision.NEXT
    stable = revision >= _Revision.STABLE
    protect_subject = edit.get("protect_subject", False)
    valid = np.ones(weight.shape, bool)
    if protect_subject:
        if not isinstance(coverage, np.ndarray) or coverage.shape != weight.shape:
            raise InvalidSample("Restore the subject mask to use Protect Subject.")
        valid &= coverage == 0
    if "valid" in surfaces:
        valid &= surfaces["valid"] != 0
    weight *= valid
    painted = weight > 0
    if not painted.any():
        return image
    clean = valid & ~painted
    if not clean.any():
        raise InvalidSample("Leave some unpainted pixels around the area to remove.")

    if revision >= _Revision.RECONSTRUCT:
        from .remove_reconstruct import reconstruct

        subject = coverage if (not protect_subject and isinstance(coverage, np.ndarray)
                               and coverage.shape == weight.shape) else None
        return reconstruct(image, painted, clean, weight, use_model, subject,
                           floor=surfaces.get("floor"), shadow=surfaces.get("shadow"),
                           generated=surfaces.get("generated"), retain_grain=revision >= _Revision.GRAIN,
                           frame_profile=revision >= _Revision.FRAME_PROFILE,
                           seam_match=revision >= _Revision.SEAM_MATCH,
                           scaled_surface=revision >= _Revision.SCALED_SURFACE,
                           material_edge=revision >= _Revision.MATERIAL_EDGE,
                           subject_first=revision >= _Revision.SUBJECT_FIRST)

    count, labels, stats, _ = cv.connectedComponentsWithStats(painted.view(np.uint8))
    floor = surfaces.get("floor")
    shadow = surfaces.get("shadow", 0) != 0
    h, w = painted.shape
    output = None
    smooth_areas = []
    wide_marks = []
    if multiscale:
        for stroke in edit["strokes"]:
            radius = stroke["radius"]
            if stroke.get("erase") or (radius <= 16 and not stroke.get("closed_loop")):
                continue
            points = np.asarray(stroke["points"], dtype='f')[:, :2]
            wide_marks.append((points.min(axis=0)-radius, points.max(axis=0)+radius))
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        area = np.s_[max(y-CONTEXT, 0):min(y+height+CONTEXT, h),
                     max(x-CONTEXT, 0):min(x+width+CONTEXT, w)]
        component = labels[area] == label
        local = image[area]
        donors = clean[area]
        if not donors.any():
            raise InvalidSample("Leave some unpainted pixels around the area to remove.")
        split = floor[area] >= 32768 if floor is not None else False
        local_shadow = shadow[area] if isinstance(shadow, np.ndarray) else shadow
        broad_background = False
        paper_backdrop = False
        replacement = None
        localized_replacement = False
        touches_subject = (revision >= _Revision.BACKGROUND and not protect_subject
                           and isinstance(coverage, np.ndarray) and np.any(coverage[area][component]))
        use_seam = revision >= _Revision.SEAM and not touches_subject
        if use_seam:
            from .remove_seam import continue_shadow, reconstruct

            generated = surfaces.get("generated")
            touches_extension = generated is not None and np.any(generated[area] & component)
            if touches_extension and np.any(~generated[area] & component):
                replacement = continue_shadow(local, component, donors)
            paper_backdrop = revision >= _Revision.PAPER and not touches_extension
        use_profiles = revision >= _Revision.PROFILE and paper_backdrop
        if use_profiles:
            from . import remove_profiles

            if isinstance(local_shadow, np.ndarray):
                replacement = remove_profiles.soften_shadow_join(local, component, donors, local_shadow)
            if replacement is None:
                replacement = remove_profiles.repair(local, component, donors, valid[area])
            localized_replacement = replacement is not None
        # An accepted tint or shadow profile is already localized and does
        # not need a distance field or the broad backdrop reconstruction.
        if not localized_replacement:
            distance = cv.distanceTransform((~component).view(np.uint8), cv.DIST_L2, 5)
        if revision >= _Revision.BACKGROUND and not localized_replacement:
            from .background_remove import broad_area, correction

            use_spots = revision >= _Revision.SPOTS and use_seam
            if use_spots and isinstance(coverage, np.ndarray):
                use_spots = not np.any((distance < 24) & (coverage[area] != 0))
            small_spots = min(width, height) < 100
            if use_spots and small_spots and replacement is None:
                from . import remove_spots

                replacement = remove_spots.repair(local, component, donors, valid[area], distance)
                localized_replacement = replacement is not None
            if use_profiles and replacement is None:
                replacement = remove_profiles.repair_weave(local, component, donors, distance)
                if replacement is None:
                    from .remove_strands import repair_backdrop_strands

                    replacement = repair_backdrop_strands(local, component, donors)
                localized_replacement = replacement is not None
            broad_background = not touches_subject and not localized_replacement and broad_area(component)
            if use_seam:
                if (revision >= _Revision.GRADIENT and replacement is None
                        and not touches_extension and min(width, height) >= 100):
                    local_floor_edge = (isinstance(split, np.ndarray) and np.any(split & component)
                                        and np.any(~split & component)
                                        and _has_floor_edge(local, split, donors, distance))
                    if (local_floor_edge and not np.any(local_shadow & component)
                            and not protect_subject):
                        from .remove_isolated import dark_line_at_floor

                        replacement = dark_line_at_floor(local, component, donors, distance, split)
                        localized_replacement = replacement is not None
                    if not local_floor_edge and not np.any(local_shadow & component):
                        from .remove_gradient import reconstruct as reconstruct_gradient

                        replacement = reconstruct_gradient(local, component, donors, distance)
                        localized_replacement = replacement is not None
                if (revision >= _Revision.GRADIENT and replacement is None
                        and not protect_subject):
                    replacement = _repair_isolated(local, component, donors, distance, use_model)
                    localized_replacement = replacement is not None
                if use_spots and not small_spots and replacement is None:
                    from . import remove_spots

                    replacement = remove_spots.repair(
                        local, component, donors, valid[area], distance,
                        directional_only=touches_extension or np.any(local_shadow & component))
                    localized_replacement = replacement is not None
                # Let the measured seam and wide-frame reconstructions
                # establish a guide before searching for discrete defects.
                structure_first = broad_background
                if paper_backdrop and not structure_first and not stable:
                    depth = cv.distanceTransform(component.view(np.uint8), cv.DIST_L2, 5)
                    structure_first = depth.max() > 135
                if replacement is None and paper_backdrop and (stable or not structure_first):
                    from .remove_backdrop_detail import repair as repair_paper

                    options = {}
                    if stable:
                        options["partial"] = True
                        if isinstance(split, np.ndarray) and isinstance(shadow, np.ndarray):
                            options.update(floor=split, shadow=local_shadow)
                    replacement = repair_paper(local, component, donors, clean[area] | painted[area], distance,
                                               **options)
                    if (stable and protect_subject and replacement is not None
                            and np.array_equal(replacement, local[component])):
                        from .remove_backdrop_detail import repair_beside_subject

                        reconsidered = repair_beside_subject(local, component, donors,
                                                            coverage[area] != 0, distance)
                        if reconsidered is not None:
                            replacement = reconsidered
                if replacement is None and revision >= _Revision.EDGE:
                    from .remove_edge import reconstruct as reconstruct_edge

                    replacement = reconstruct_edge(local, component, donors)
                if replacement is None:
                    replacement = reconstruct(local, component, donors, valid[area],
                                              require_sharp=revision >= _Revision.PAPER)
            if replacement is None and broad_background:
                if (paper_backdrop and isinstance(split, np.ndarray)
                        and np.any(split & component) and np.any(~split & component)
                        and not _has_floor_edge(local, split, donors, distance)):
                    # The estimated floor mask can cut across a continuous
                    # light ramp. Independent tone lifts on its two sides
                    # would reveal the mask as a false seam.
                    from .remove_backdrop_detail import repair as repair_paper

                    replacement = repair_paper(local, component, donors, clean[area] | painted[area], distance,
                                               preserve_ramp=True)
                    split = False
                    structure_first = False
            if replacement is None and broad_background:
                patch = correction(local, component, donors, valid[area], split, local_shadow,
                                   weight[area] * component, edit, revise_boundary=revision >= _Revision.SURFACE)
                if patch is not None:
                    if not np.shares_memory(patch, image):
                        if output is None:
                            output = image.copy()
                        output[area][component] = patch[component]
                    weight[area][component] = 0
                    continue
            if replacement is None and not stable and not touches_subject and paper_backdrop and structure_first:
                from .remove_backdrop_detail import repair as repair_paper

                replacement = repair_paper(local, component, donors, clean[area] | painted[area], distance)
        if replacement is None and multiscale:
            from .remove_ripples import bridge, merge
            from .remove_stains import recover_soft_tint, recover_stain
            from .remove_strands import trace

            baseline = None

            def low_tone_guide():
                nonlocal baseline
                baseline = _repair(local, component, donors, distance, True, detail=True, stable=stable)
                return baseline

            if stable:
                replacement = recover_soft_tint(local, component, donors, distance)
            directed = bridge(local, component, donors, validate=stable) if replacement is None else None
            if directed is not None:
                base = _repair(local, component, donors, distance, use_model, detail=True, stable=stable)
                replacement = merge(component, directed, base)
            if replacement is None and use_model:
                replacement = recover_stain(local, component, donors, distance, low_tone_guide)
                if replacement is None:
                    replacement = baseline
            if replacement is None and not any(
                lo[0] <= x+width and hi[0] >= x and lo[1] <= y+height and hi[1] >= y
                for lo, hi in wide_marks
            ):
                replacement = trace(local, component, valid[area] & (donors | component),
                                    protect_subject=protect_subject)
        if replacement is None:
            if not _textured(local, donors, distance, split, detail=detail):
                if multiscale:
                    smooth_areas.append((area, label, broad_background))
                continue
            replacement = _repair(local, component, donors, distance,
                                  use_model, detail=detail,
                                  multiscale=multiscale, stable=stable)
        if output is None:
            output = image.copy()
        current = local[component].astype(np.float32)
        mixed = replacement - current
        mixed *= weight[area][component, None]
        mixed += current
        np.rint(mixed, out=mixed)
        np.clip(mixed, 0, 65535, out=mixed)
        output[area][component] = mixed.astype(np.uint16)
        if broad_background and not localized_replacement:
            from .background_remove import restore_paper_grain

            restore_paper_grain(local, output[area], component, donors, weight[area])
        weight[area][component] = 0
        valid[area][component] = False

    if output is None:
        output = image
    if not weight.any():
        return output
    # Preserve the established smooth-surface and broad shadow paths.
    # If a selection is itself on a shadow, allow samples of the same tone.
    if not (clean & ~np.asarray(shadow)).any():
        shadow = False
    repaired = _clean_weight(output, weight, valid, shadow,
                             floor >= 32768 if floor is not None else False, edit,
                             subject=coverage, local_shadow_donors=revision >= _Revision.PAPER)
    if repaired is not output and smooth_areas:
        from .remove_detail import balance_grain

        for area, label, broad_background in smooth_areas:
            component = (labels[area] == label)
            # The backdrop pass can narrow broad edits to detected defects.
            # Leave those decisions intact when balancing fine grain.
            changed = np.any(output[area] != repaired[area], axis=2) & component
            if changed.any():
                distance = cv.distanceTransform((~component).view(np.uint8), cv.DIST_L2, 5)
                balance_grain(output[area], repaired[area], changed, clean[area], distance, weight[area])
                if broad_background:
                    from .background_remove import restore_paper_grain

                    restore_paper_grain(output[area], repaired[area], component, clean[area], weight[area])
    return repaired
