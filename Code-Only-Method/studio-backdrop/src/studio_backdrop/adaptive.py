"""Adaptive subject masking. The model stays unchanged on disk."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
from scipy.special import ndtr

from .utils import blur, guided, ramp, resize, tiles


@lru_cache(maxsize=1)
def dynamic_session(path, device):
    import onnx
    import onnxruntime as ort

    ort.disable_telemetry_events()
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491":
        raise ValueError(
            "Adaptive mode requires the verified U²-Net weights in models/README.md"
        )
    model = onnx.load_from_string(raw)
    del raw
    # This export computes all decoder resize targets from the skip tensors.
    for tensor in [*model.graph.input, *model.graph.output]:
        shape = tensor.type.tensor_type.shape.dim
        shape[2].dim_param = "height"
        shape[3].dim_param = "width"
    onnx.checker.check_model(model)
    provider = (
        dict(cpu="CPU", coreml="CoreML", cuda="CUDA")[device] + "ExecutionProvider"
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(7, os.cpu_count() or 1) if device == "cpu" else 3
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3
    return ort.InferenceSession(
        model.SerializeToString(), sess_options=opts, providers=[provider]
    ), digest


def context_detection(rgb, c, metrics):
    h, w = rgb.shape[:2]
    shape = tuple(max(1, round(v * 1024 / max(h, w))) for v in (h, w))
    x = resize(rgb, shape, cv.INTER_AREA)
    session, digest = dynamic_session(c.model_path, c.device)
    metrics.update(
        model_sha256=digest,
        providers=session.get_providers(),
        detection_size=list(shape[::-1]),
    )
    x = (x / max(x.max(), 1e-6) - np.array([0.485, 0.456, 0.406], "f")) / np.array(
        [0.229, 0.224, 0.225], "f"
    )
    result = session.run(
        [session.get_outputs()[0].name],
        {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]},
    )[0][0, 0]
    if result.shape != shape or not np.isfinite(result).all() or np.ptp(result) < 0.2:
        raise ValueError("Ambiguous adaptive detection. Supply a foreground mask.")
    coarse = (result - result.min()) / np.ptp(result)
    detector = getattr(c, "model_type", "u2net")
    # At high resolution the network sometimes splits extended body parts.
    # Only repair large disagreements, retaining the primary mask's fine edge.
    votes = []
    for side in (320, 512, 704):
        dims = tuple(max(1, round(v * side / 1024)) for v in shape)
        small = resize(x, dims, cv.INTER_AREA)
        vote = session.run(
            [session.get_outputs()[0].name],
            {session.get_inputs()[0].name: small.transpose(2, 0, 1)[None]},
        )[0][0, 0]
        if np.isfinite(vote).all() and np.ptp(vote) > 0.2:
            votes.append(resize((vote - vote.min()) / np.ptp(vote), shape))
    if len(votes) >= 2:
        consensus = np.median(votes, axis=0)
        # Limit false color-key activations from remote, unsupported specks.
        supported = cv.dilate(consensus, np.ones((47, 47), "uint8")) > 0.1
        # Small, disconnected detections far from all other scales are often
        # stand hardware. Keep anything adjacent or independently supported.
        _, cc, stats, _ = cv.connectedComponentsWithStats(
            (coarse > 0.01).astype("uint8")
        )
        drop = stats[:, 4] < 0.04 * coarse.size
        drop[np.unique(cc[supported])] = False
        drop[0] = False
        coarse[drop[cc]] = 0
        coarse[~supported & (coarse < 0.5)] = 0
        missing = (consensus > 0.62) & (coarse < 0.42)
        count, labels, stats, _ = cv.connectedComponentsWithStats(
            missing.astype("uint8")
        )
        substantial = stats[:, 4] > 0.0015 * coarse.size
        substantial[0] = False
        lost = substantial[labels]
        metrics["consensus_recovery_pixels"] = int(lost.sum())
        if lost.any():
            neighborhood = blur(
                cv.dilate(lost.astype("f"), np.ones((23, 23), "uint8")), 3
            )
            coarse += neighborhood * np.maximum(0, consensus - coarse)
            metrics.setdefault("warnings", []).append(
                "Scale disagreement. Inspect recovered subject edges."
            )
    if detector != "u2net-baseline":
        from .model_adapters import PORTRAIT, portrait, recover_people

        def crop_prediction(crop):
            dimensions = tuple(
                max(1, round(v * 704 / max(crop.shape[:2]))) for v in crop.shape[:2]
            )
            sample = resize(crop, dimensions, cv.INTER_AREA)
            sample = (
                sample / max(float(sample.max()), 1e-6)
                - np.array([0.485, 0.456, 0.406], "f")
            ) / np.array([0.229, 0.224, 0.225], "f")
            raw = session.run(
                [session.get_outputs()[0].name],
                {session.get_inputs()[0].name: sample.transpose(2, 0, 1)[None]},
            )[0][0, 0]
            if not np.isfinite(raw).all() or np.ptp(raw) < 0.2:
                return np.zeros(dimensions, "f")
            return (raw - raw.min()) / np.ptp(raw)

        coarse = recover_people(rgb, coarse, c, metrics, crop_prediction)
        if detector == "birefnet":
            candidate = portrait(resize(rgb, shape, cv.INTER_AREA), c)
            # Prefer agreement. An isolated salient object needs support from
            # the U²-Net silhouette or a recovered person proposal.
            near = cv.dilate(coarse, np.ones((15, 15), "uint8"))
            candidate *= ramp((near - 0.06) / 0.38)
            weight = 0.65 * (1 - ramp((coarse - 0.75) / 0.24))
            coarse += weight * np.clip(candidate - coarse, -0.25, 0.15)
            metrics["portrait_model_sha256"] = PORTRAIT.sha256
            metrics["segmentation_models"] = ["U²-Net", "BiRefNet Portrait"]
    # On a uniform sweep, reject spurious detections identical to the border.
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    if np.ptp(border, axis=0).max() < 1 / 255:
        difference = np.max(
            abs(resize(rgb, shape, cv.INTER_AREA) - border.mean(0)), axis=2
        )
        if np.mean(difference < 0.005) > 0.5 and np.any(
            (difference > 0.2) & (coarse > 0.8)
        ):
            coarse = ramp((difference - 0.005) / 0.1)
            metrics["uniform_border"] = True
    return coarse


def refinement_map(rgb, coarse):
    """Detect narrow shapes, edge clusters and texture inside or near the outline."""
    small = resize(rgb, coarse.shape, cv.INTER_AREA)
    gray = cv.cvtColor(small, cv.COLOR_RGB2GRAY)
    inside = (coarse > 0.5).astype("uint8")
    edge = cv.morphologyEx(inside, cv.MORPH_GRADIENT, np.ones((3, 3), "uint8"))
    density = cv.blur(edge.astype("f"), (41, 41))
    near = cv.dilate(inside, np.ones((39, 39), "uint8")) > 0
    uncertain = (coarse > 0.04) & (coarse < 0.96)
    detail = cv.blur((abs(gray - blur(gray, 1.2)) > 0.03).astype("f"), (21, 21))
    complex_area = near & (
        (density > 0.086)
        | (detail > 0.12)
        | (cv.blur(uncertain.astype("f"), (25, 25)) > 0.35)
    )
    return blur(
        cv.dilate(complex_area.astype("f"), np.ones((25, 25), "uint8")), 4
    ).clip(0, 1)


def neutral_details(
    rgb, coarse, complexity, alpha, scale, floor_map=None, rejection=None
):
    """On neutral paper, compare native colors with nearby background samples."""
    small = resize(rgb, coarse.shape, cv.INTER_AREA)
    outside = cv.dilate(coarse, np.ones((19, 19), "uint8")) < 0.04
    if outside.sum() < 128 or np.median(np.ptp(small[outside], axis=1)) > 0.075:
        return alpha
    sure = outside & (np.ptp(small, axis=2) < 0.1)
    if not sure.any():
        return alpha
    _, labels = cv.distanceTransformWithLabels(
        (~sure).astype("uint8"), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL
    )
    paper = blur(small, 2)[sure][labels - 1]
    inside = coarse > 0.5
    dist = cv.distanceTransform(
        inside.astype("uint8"), cv.DIST_L2, 5
    ) - cv.distanceTransform((~inside).astype("uint8"), cv.DIST_L2, 5)
    band = ramp((14 + complexity * 17 - abs(dist)) / 5)
    # Look for thin, fully enclosed neutral openings between dark limbs.
    diff = np.max(abs(small - paper), axis=2)
    candidate = (dist > 4) & (diff < 0.065) & (small[:, :, 1] > 0.38)
    count, lab, stats, _ = cv.connectedComponentsWithStats(candidate.astype("uint8"))
    for k in range(1, count):
        x, y, w, h, area = stats[k]
        if area < 35 or max(w, h) < 20 or area > 0.45 * w * h:
            continue
        blob = lab == k
        ring = (cv.dilate(blob.astype("uint8"), np.ones((11, 11), "uint8")) > 0) & ~blob
        if ring.any() and np.median(small[ring, 1]) < 0.45 * small[blob, 1].mean():
            band = np.maximum(
                band, blur(cv.dilate(blob.astype("f"), np.ones((9, 9), "uint8")), 1)
            )
    size = alpha.shape
    coarse_prior = resize(coarse, size)
    reliable_interior = cv.distanceTransform(
        (coarse_prior > 0.88).astype("uint8"), cv.DIST_L2, 5
    )
    # Resample only the small maps once. Work in strips to bound peak memory.
    if floor_map is None:
        from .sweep import detect as detect_sweep

        floor_map, _ = detect_sweep(small, outside, {})
    floor_map = resize(floor_map, size)
    weight = resize(band, size)
    bg = resize(paper[:, :, 1], size)
    delta = resize(paper[:, :, 0] - paper[:, :, 2], size)
    # A strong change in adjacent paper samples can indicate a roll or wall.
    roll = resize(
        cv.dilate(paper[:, :, 1], np.ones((39, 39), "uint8"))
        - cv.erode(paper[:, :, 1], np.ones((39, 39), "uint8")),
        size,
    )
    # A nearest paper sample can come from the wrong side of a strong
    # boundary. Keep a second estimate using the darkest reliable samples
    # around that point, without using any detected foreground.
    local_dark = cv.erode(
        np.where(sure, small[:, :, 1], np.float32(1)),
        np.ones((55, 55), "uint8"),
    )
    local_dark = resize(local_dark, size)
    refined = alpha.copy()
    for dst, roi, mid in tiles(size, 512, max(40, round(58 * scale))):
        if weight[dst].max() < 0.01:
            continue
        r, g, b = cv.split(blur(rgb[roi], max(0.6, scale * 0.8)))
        chroma = r - b
        warm = ramp((chroma - np.maximum(delta[roi], 0) - 0.021) / 0.075)
        dark = ramp((bg[roi] - g - 0.018) / np.maximum(0.1, bg[roi] * 0.53))
        # Very dark studio walls cannot serve as a reliable luminance key.
        dark *= ramp((bg[roi] - 0.28) / 0.20)
        light = ramp((g - bg[roi] - 0.033) / 0.09)
        key = np.maximum(warm, np.maximum(dark, light))
        # Across a roll or wall boundary, use the local color of the arm.
        arm = cv.blur((chroma > 0.09).astype("f"), (51, 51))
        crossing = (roll[roi] > 0.13) & (arm > 0.02) & (g > 0.13) & (g < 0.65)
        key[crossing] = warm[crossing]
        # On a dim neutral wall, chroma is more reliable than intensity.
        wall = (bg[roi] < 0.37) & (arm > 0.005) & (g > 0.16) & (g < 0.42)
        a = alpha[roi]
        confidence = np.maximum(ramp((bg[roi] - 0.28) / 0.2), ramp(arm / 0.05))
        mix = weight[roi] * confidence
        # Preserve highlights near the center of opaque features.
        key = np.maximum(key, (a > 0.995) * ramp((chroma + 0.005) / 0.035))
        # If color separation is weak, retain the guided boundary.
        low_contrast = (abs(bg[roi] - g) < 0.14) & (chroma > 0.006) & (arm < 0.01)
        key = np.where(
            low_contrast & (a > 0.5), np.maximum(key, ramp((a - 0.45) / 0.44)), key
        )
        key = np.where(
            (arm > 0.04) & (chroma > 0.01) & (a > 0.2),
            np.maximum(key, ramp((chroma - 0.005) / 0.035)),
            key,
        )
        # Avoid mistaking the faint floor shadow for a continuation of a foot.
        floor = floor_map[roi] > 0.3
        key = np.where((abs(g - bg[roi]) < 0.06) & (chroma < 0.006), 0, key)
        # Discard weak neutral spill where only the nearby background varies.
        key = np.where((chroma < 0.01) & (a < 0.38) & (g > 0.42) & (g < 0.95), 0, key)
        pale_floor = (
            floor
            & (g > 0.48)
            & (bg[roi] > 0.48)
            & (chroma > -0.06)
            & (abs(g - bg[roi]) < 0.38)
        )
        key = np.where(
            pale_floor, ramp((chroma - 0.008) / 0.036) * ramp((a - 0.03) / 0.28), key
        )
        key = np.where(pale_floor & (chroma > 0.05), 1, key)
        # Keep neutral roll and shadow pixels out of warm contours.
        beside_skin = (arm > 0.04) & (g > 0.18) & (g < 0.93) & (chroma < 0.025)
        key = np.where(
            beside_skin & (a < 0.94),
            np.minimum(key, ramp((chroma - 0.018) / 0.06)),
            key,
        )
        result = a + mix * (key - a)
        result = np.where(wall, ramp((chroma - 0.04) / 0.08), result)
        # A bright nail glint may have no red-blue separation at all.
        glint = (
            (arm > 0.12)
            & (r > 0.91)
            & (b > 0.89)
            & (r - g > 0.02)
            & (g - bg[roi] > 0.005)
        )
        # Dark fabric can cross the end of the paper. Grow only from a
        # selected cool fabric seed and stop at neutral stands or warm walls.
        fabric = (chroma < -0.013) & (g < 0.43)
        seed = fabric & (a > 0.78)
        if seed.any():
            radius = max(3, round(52 * scale))
            near = (
                cv.dilate(seed.astype("uint8"), np.ones((2 * radius + 1,) * 2, "uint8"))
                > 0
            )
            region = near & (roll[roi] > 0.085) & ((arm < 0.01) | fabric)
            tint = ramp((-chroma - 0.008) / 0.012) * ramp((0.48 - g) / 0.08)
            # Thin vertical hardware can touch the fabric on both sides.
            # Reject narrow excursions in the new key, never erode the
            # original guided contour. Bridge reflections within the cloth.
            k = max(3, round(17 * scale) | 1)
            disk = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
            cloth = cv.morphologyEx(tint, cv.MORPH_CLOSE, np.ones((5, 5), "uint8"))
            cloth = cv.morphologyEx(cloth, cv.MORPH_OPEN, disk)
            cloth = cv.morphologyEx(cloth, cv.MORPH_CLOSE, disk)
            result[region] = np.maximum(result[region], cloth[region])
            # Suppress protruding stands only at dark paper crossings.
            smooth = cv.morphologyEx(result, cv.MORPH_OPEN, disk)
            spill = (
                region
                & (bg[roi] < 0.55)
                & (chroma > -0.016)
                & (arm < 0.005)
                & ((a < 0.54) | (g > 0.16))
            )
            result[spill] = smooth[spill]
            result[region & (g > 0.29) & (abs(chroma) < 0.01) & (a < 0.5)] = 0
        result[glint] = 1
        result[(a > 0.97) & (g < 0.29) & (bg[roi] > 0.4)] = 1
        # Dark wall pixels must not become opaque simply because the clean
        # paper on the other side of the boundary is brighter. In a warm
        # contour, find the dark backdrop from confirmed exterior samples.
        alternate = local_dark[roi]
        observed = rgb[roi]
        brightness = observed[..., 1]
        skin_context = cv.blur((chroma > 0.09).astype("f"), (71, 71))
        dark_surface = (
            ramp((skin_context - 0.002) / 0.012)
            * ramp((0.27 - alternate) / 0.13)
            * ramp((0.17 - abs(brightness - alternate)) / 0.105)
        )
        # Coarse masks can bridge narrow finger gaps. The nearby skin and
        # dark wall brightness bound coverage even when the prior is opaque.
        local_skin = cv.dilate(g, np.ones((21, 21), "uint8"))
        cap = ramp(
            (brightness - alternate - 0.022)
            / np.maximum(0.22, 0.70 * (local_skin - alternate))
        )
        allowed = 1 - dark_surface * (1 - cap)
        # Shaded skin inside a confident silhouette has separate foreground
        # evidence even when its brightness approaches the nearby wall.
        warm_interior = (
            ramp((reliable_interior[roi] - 1.5 * scale) / max(1, 3 * scale))
            * ramp((observed[..., 0] - brightness - 0.055) / 0.05)
            * ramp((observed[..., 0] - 0.17) / 0.10)
        )
        # Where narrow skin details have model support, red dominance in
        # the original is stronger evidence than a green-channel match
        # against gray paper or the wall. Preserve color-saturated creases.
        warm_supported = (
            ramp((coarse_prior[roi] - 0.28) / 0.42)
            * ramp((observed[..., 0] - brightness - 0.075) / 0.065)
            * ramp((observed[..., 0] - observed[..., 2] - 0.09) / 0.065)
            * ramp((observed[..., 0] - 0.22) / 0.1)
        )
        np.maximum(warm_interior, warm_supported, out=warm_interior)
        # If a strong wall edge continues vertically alongside a warm
        # contour, compare its RGB against known exterior at several offsets.
        if np.any((roll[roi] > 0.15) & (skin_context > 0.015)):
            match = np.zeros_like(a)
            for direction in (-1, 1):
                same_surface = np.zeros_like(a)
                for offset in (16, 27, 42, 56):
                    step = max(2, round(offset * scale)) * direction
                    if abs(step) >= len(a):
                        continue
                    target = slice(None, -step) if step > 0 else slice(-step, None)
                    source = slice(step, None) if step > 0 else slice(None, step)
                    difference = np.max(
                        abs(rgb[roi][target] - rgb[roi][source]), axis=2
                    )
                    same_surface[target] += ramp((0.065 - difference) / 0.045) * (
                        a[source] < 0.05
                    )
                np.maximum(match, ramp((same_surface - 1) / 1.5), out=match)
            crossing_veto = (
                ramp((roll[roi] - 0.12) / 0.20)
                * ramp((skin_context - 0.008) / 0.012)
                * ramp((0.12 - chroma) / 0.07)
                * (1 - ramp((a - 0.64) / 0.35))
                * match
            )
            np.minimum(allowed, 1 - crossing_veto, out=allowed)
        np.maximum(allowed, warm_interior, out=allowed)
        # Light paper can remain visible between fingers immediately beside
        # a dark wall. A neutral exterior candidate with weak model support
        # cannot use the backdrop discontinuity as a foreground edge.
        weak_neutral = (
            ramp((roll[roi] - 0.11) / 0.15)
            * ramp((skin_context - 0.01) / 0.04)
            * ramp((0.058 - np.ptp(observed, axis=2)) / 0.04)
            * ramp((brightness - 0.24) / 0.13)
            * (1 - ramp((coarse_prior[roi] - 0.47) / 0.25))
            * ~glint
        )
        np.minimum(allowed, 1 - weak_neutral, out=allowed)
        np.minimum(result, allowed, out=result)
        result = np.maximum(result, warm_interior)
        if seed.any():
            # A small shallow notch inside dark fabric can come from a
            # stand running behind a shoe. Bridge only dark source pixels
            # near verified cloth and backed by the guided silhouette.
            closed = cv.morphologyEx(result, cv.MORPH_CLOSE, disk)
            fabric_support = region & (g < 0.16) & (a > 0.18)
            result[fabric_support] = np.maximum(
                result[fabric_support], closed[fabric_support]
            )
        if rejection is not None:
            # A contour search can latch onto the nearby wall edge again.
            # Save the color rejection bound for use after contour polishing.
            # A thin vertical excursion running along a strong backdrop
            # edge lacks subject width and has an unsupported color.
            width = max(3, round(11 * scale) | 1)
            across = cv.morphologyEx(
                result, cv.MORPH_OPEN, np.ones((1, width), "uint8")
            )
            edge_color = (observed[..., 0] - brightness < 0.08) & (
                observed[..., 2] - observed[..., 0] < 0.035
            )
            straight_leak = (
                ramp((roll[roi] - 0.13) / 0.15)
                * (1 - ramp((coarse_prior[roi] - 0.32) / 0.42))
                * edge_color
            )
            rejection[dst] = np.minimum(
                allowed[mid], (1 - straight_leak * (1 - across))[mid]
            )
        # Wall and highlight overrides bypass the color blend. Keep them
        # within the search band or on the subject, never across a whole tile.
        supported = (weight[dst] > 0) | (a[mid] > 0.01)
        refined[dst] = np.where(supported, result[mid], a[mid])
    alpha = refined
    # Discard faint islands that never reach an opaque seed.
    _, weak = cv.connectedComponents((alpha > 0.01).astype("uint8"))
    keep = np.zeros(weak.max() + 1, bool)
    keep[weak[alpha > 0.65]] = True
    alpha[~keep[weak]] = 0
    # Suppress isolated false positives and enclosed specular pinholes only.
    for inverse in (False, True):
        mask = alpha < 0.94 if inverse else alpha > 0.025
        _, labels, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"))
        small = stats[:, cv.CC_STAT_AREA] < max(
            12, (250 if inverse else 2500) * scale**2
        )
        if inverse:
            # Only fill enclosed pinholes with strong local highlight evidence.
            small[np.unique(labels[alpha < 0.015])] = False
        small[0] = False
        alpha[small[labels]] = 1 if inverse else 0
    return alpha.clip(0, 1)


def _context_refine(rgb, coarse, c, metrics):
    shape = rgb.shape[:2]
    scale = max(shape) / 4000
    complexity = refinement_map(rgb, coarse)
    metrics["complex_fraction"] = float((complexity > 0.5).mean())
    p = resize(coarse, shape, cv.INTER_CUBIC).clip(0, 1)
    detail = resize(complexity, shape)
    alpha = p.copy()
    radius = c.guided_radius or max(2, round(10 * scale))
    for dst, roi, mid in tiles(shape, min(c.tile_size, 768), 3 * radius + 8):
        a = p[roi]
        if a.max() < 0.001 or a.min() > 0.999:
            continue
        guide = rgb[roi]
        x = guided(guide, a, radius, c.guided_eps)
        if detail[dst].max() > 0.01:
            fine = guided(guide, x, max(2, radius // 3), c.guided_eps * 0.5)
            x += detail[roi] * (fine - x)
        alpha[dst] = ramp((x[mid] - 0.12) / 0.76)
    from .sweep import detect as detect_sweep

    floor_map, _ = detect_sweep(
        resize(rgb, coarse.shape, cv.INTER_AREA), coarse < 0.04, {}, c.floor_start
    )
    rejection = np.ones(shape, "f")
    alpha = neutral_details(rgb, coarse, complexity, alpha, scale, floor_map, rejection)
    if getattr(c, "model_type", "u2net") == "birefnet":
        from .local_matte import refine_uncertain

        alpha = refine_uncertain(rgb, alpha, p, detail, metrics)
    from .contours import polish
    from .precision import resolve

    early = np.minimum(alpha, rejection)
    if c.debug:
        metrics["_pre_precision"] = early
    sigma = getattr(c, "feather", None)
    if sigma is None:
        sigma = 1.15 * max(shape) / 5000
    precision = metrics["precision"] = dict(
        sigma_target=float(sigma), extra_passes=1, stages={}
    )
    material = np.zeros(shape, "f")
    physical = np.full(shape, np.nan, "f")
    opaque, opening, fringe, ambiguous = resolve(
        rgb, p, alpha, rejection, scale, metrics, material, physical
    )
    np.maximum(alpha, material, out=alpha, where=~opening & ~fringe)
    np.maximum(rejection, material, out=rejection, where=~opening & ~fringe)
    crossing = np.isfinite(physical)
    field = physical[crossing]
    if sigma > 0:
        coverage = ndtr(field / sigma)
        coverage[field > 3.3 * sigma] = 1
        coverage[field < -3.3 * sigma] = 0
    else:
        coverage = np.clip(field + 0.5, 0, 1)
    opaque[crossing] = False
    opening[crossing] = False
    fringe[crossing] = False
    alpha[crossing] = coverage
    np.minimum(alpha, 0.47, out=alpha, where=fringe)
    started = monotonic()
    alpha = polish(rgb, alpha, sigma, opaque, opening)
    np.minimum(alpha, rejection, out=alpha, where=~opaque)
    np.minimum(alpha, 0.62, out=alpha, where=fringe)
    alpha[crossing] = coverage
    alpha[opaque] = 1
    alpha[opening] = 0
    precision["stages"]["contours"] = round(monotonic() - started, 4)
    from .boundary import align
    from .integrity import (
        finish,
        protect_material,
        reconcile,
        restore_cracks,
        supported_transitions,
        trim_contact,
    )
    from .occlusion import restore_rails

    del material, physical, opaque, opening, fringe, rejection
    started = monotonic()
    alpha = reconcile(rgb, alpha, early, scale)
    alpha, fitted = align(rgb, alpha, sigma, scale)
    alpha = reconcile(rgb, alpha, early, scale)
    if sigma > 0:
        alpha = protect_material(rgb, alpha, early, scale)
        alpha = finish(rgb, alpha, p, scale)
    restored, trimmed = supported_transitions(rgb, alpha, early, scale)
    precision["material_pixels"] = restored
    precision["trimmed_pixels"] = trimmed
    precision["contact_trimmed_pixels"] = trim_contact(
        rgb, alpha, early, p, scale, floor_map
    )
    del early
    precision["interior_rechecks"] = restore_cracks(rgb, alpha, p, scale, ambiguous)
    precision["ambiguous_pixels"] = int(ambiguous.sum())
    precision["extra_passes"] += 1
    precision["fitted_pixels"] = fitted
    precision["stages"]["boundary_fit"] = round(monotonic() - started, 4)
    started = monotonic()
    alpha, restored = restore_rails(rgb, alpha, sigma, scale)
    precision["rail_pixels"] = restored
    precision["stages"]["occlusion"] = round(monotonic() - started, 4)
    if not (np.any(alpha > 0.95) and np.any(alpha < 0.05)):
        raise ValueError("Ambiguous refined mask. Supply a foreground mask.")
    if c.debug:
        metrics["_initial"] = p
        metrics["_uncertainty"] = np.maximum(
            np.minimum(alpha, 1 - alpha) * 2,
            np.abs(alpha - p),
        )
        metrics["_uncertainty"][ambiguous] = 1
    return alpha


def overlay(rgb, alpha):
    """Blend pure red over display sRGB with opacity 0.5 times selection."""
    out = np.empty(rgb.shape, "uint8")
    for y in range(0, len(rgb), 256):
        sl = slice(y, y + 256)
        opacity = alpha[sl, ..., None] * 0.5
        block = rgb[sl] * (1 - opacity)
        block[:, :, 0] += opacity[:, :, 0]
        out[sl] = np.rint(block.clip(0, 1) * 255).astype("uint8")
    return out


def _predict(session, rgb, side):
    shape = tuple(max(1, round(v * side / max(rgb.shape[:2]))) for v in rgb.shape[:2])
    x = resize(rgb, shape, cv.INTER_AREA)
    x = (
        x / max(float(x.max()), 1e-6) - np.array([0.485, 0.456, 0.406], "f")
    ) / np.array([0.229, 0.224, 0.225], "f")
    raw = session.run(
        [session.get_outputs()[0].name],
        {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]},
    )[0][0, 0]
    if raw.shape != shape or not np.isfinite(raw).all() or np.ptp(raw) < 0.2:
        return None
    return (raw - raw.min()) / np.ptp(raw)


def detect(rgb, c, metrics):
    if getattr(c, "model_type", "u2net") == "u2net-baseline":
        return context_detection(rgb, c, metrics)
    session, _ = dynamic_session(c.model_path, c.device)
    start = monotonic()
    high = _predict(session, rgb, 2048)
    mid = _predict(session, rgb, 1536)
    metrics["high_resolution_seconds"] = round(monotonic() - start, 4)
    context = context_detection(rgb, c, metrics)
    metrics["detection_scales"] = [2048, 1536, 1024, 704, 512, 320]
    if high is None or mid is None:
        metrics.setdefault("warnings", []).append(
            "Flat high-resolution prediction. Using available context for support."
        )
    if high is None:
        high = mid if mid is not None else context
    if metrics.get("uniform_border"):
        # Very large, featureless subjects can collapse to outlines in the
        # high-res network. Use the measured flat border at the new scale,
        # restricted to the independently supported silhouette.
        hq = resize(rgb, high.shape, cv.INTER_AREA)
        distance = np.max(np.abs(hq - rgb[0, 0]), axis=2)
        silhouette = resize(context, high.shape)
        high = ramp((distance - 0.005) / 0.1) * ramp(silhouette / 0.2)
    metrics["detection_size"] = list(high.shape[::-1])
    metrics["_context"] = context
    metrics["_support"] = mid if mid is not None else context
    return high


def refine(rgb, coarse, c, metrics):
    context = metrics.pop("_context", None)
    poses = metrics.pop("_poses", [])
    if context is None:
        return _context_refine(rgb, coarse, c, metrics)
    support = metrics.pop("_support")
    anchor = _context_refine(rgb, context, c, metrics)
    from .maximum import enhance
    from .vision_bridge import Vision

    session, _ = dynamic_session(c.model_path, c.device)

    metrics["selection_effort"] = getattr(c, "selection_effort", "balanced")
    metrics["inference_threads"] = session.get_session_options().intra_op_num_threads
    metrics["inference_log"] = []

    def infer(crop, side):
        t = monotonic()
        p = _predict(session, crop, side)
        metrics["inference_log"].append(
            {
                "model": "U2Net",
                "side": side,
                "seconds": round(monotonic() - t, 4),
                "valid": p is not None,
            }
        )
        if p is None:
            return np.zeros(crop.shape[:2], "f")
        return resize(p, crop.shape[:2], cv.INTER_CUBIC).clip(0, 1)

    initial = resize(coarse, rgb.shape[:2], cv.INTER_CUBIC).clip(0, 1)
    secondary = resize(support, rgb.shape[:2], cv.INTER_CUBIC).clip(0, 1)
    if c.debug:
        metrics["_initial"] = initial
    from .model_adapters import PORTRAIT, model_path, portrait

    check = None
    portrait_path = model_path(c, PORTRAIT)
    if portrait_path is not None and portrait_path.is_file():
        metrics["portrait_model_sha256"] = PORTRAIT.sha256

        def check(crop):
            t = monotonic()
            vote = portrait(crop, c)
            metrics["inference_log"].append(
                {
                    "model": "BiRefNet",
                    "side": 1024,
                    "seconds": round(monotonic() - t, 4),
                }
            )
            return vote
    else:
        metrics.setdefault("warnings", []).append(
            "BiRefNet unavailable for hand verification."
        )
    return enhance(
        rgb,
        initial,
        secondary,
        anchor,
        poses,
        infer,
        Vision(c, metrics),
        metrics,
        c.debug,
        portrait=check,
        natural=c.feather is None,
    )
