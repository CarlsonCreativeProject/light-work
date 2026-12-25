import json
import time
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import yaml

from . import backdrop, color, grain, matting
from . import image_io as io
from .utils import blur, grow, ramp, resize


def _cleanup_surface_edits(source, background, paper, floor, settings, even, adaptive, *, plate=None):
    """Apply explicit surface overrides to the automatic correction."""
    wall = settings.get("wall_smoothing", 1.)
    scuffs, footprints, wrinkles, stains = [
        1 - settings.get(key, 1.) for key in (
            "floor_scuffs", "floor_footprints", "floor_wrinkles", "floor_stains",
        )
    ]
    wall_color = settings.get("wall_color", 1.)
    wall_light = settings.get("wall_evenness", 0.)
    floor_light = settings.get("floor_lighting", 0.)
    if (wall == wall_color == 1. and not any((scuffs, footprints, wrinkles, stains))
            and not (even and (wall_light or floor_light))):
        return
    height, width = source.shape[:2]
    native_floor = resize(floor, (height, width))
    native_paper = resize(paper.astype(np.uint8), (height, width), cv.INTER_NEAREST)
    if plate is not None and even and (wall_light or floor_light):
        delta = backdrop.lateral_correction(plate, even, adaptive=adaptive, floor=floor)
        light = resize(delta, (height, width), cv.INTER_CUBIC)
    else:
        light = None
    luminance = None
    if any((scuffs, footprints, wrinkles)):
        luminance = np.empty((height, width), np.float32)
        for y in range(0, height, 128):
            rows = slice(y, y + 128)
            luminance[rows] = (background[rows] - source[rows]).mean(axis=2)
        medium = blur(luminance, 1.25)
        broad = blur(luminance, max(4, max(height, width) / 275))
        floor_detail = ((luminance - medium) * scuffs + (medium - broad) * wrinkles
                        + broad * footprints)
    for y in range(0, height, 128):
        rows = slice(y, y + 128)
        band = native_floor[rows, :, None]
        interior = native_paper[rows, :, None]
        difference = background[rows] - source[rows]
        if wall_color != 1. or stains:
            chroma = difference - difference.mean(axis=2, keepdims=True)
            difference -= chroma * (((1 - wall_color) * (1 - band) + stains * band) * interior)
        if luminance is not None:
            difference -= floor_detail[rows, :, None] * band * interior
        difference *= 1 - (1 - wall) * (1 - band) * interior
        if light is not None:
            difference += light[rows] * (wall_light * (1 - band) + floor_light * band)
        background[rows] = source[rows] + difference


def process(path, dest, c, *, stage_callback=None):
    analysis = getattr(c, "_analysis", None)
    desktop = hasattr(analysis, "render_inputs")
    cv.setNumThreads(5 if desktop else 1)
    start = t = time.monotonic()
    m = dict(file=path.name, warnings=[], seed=c.seed, timings={})

    def stage(key):
        nonlocal t
        now = time.monotonic()
        m["timings"][key] = round(now - t, 3)
        t = now
        if stage_callback is not None:
            stage_callback(key, m["timings"][key])
        if c.verbose:
            print(path.name, key, m["timings"][key], flush=True)

    photo = io.read(path, c.input_profile)
    if not photo.embedded and not c.input_profile:
        m["warnings"].append("Assumed sRGB")
    rgb = photo.rgb
    h, w = rgb.shape[:2]
    if min(w, h) < 48:
        raise ValueError("Image too small")
    if h * w > 110_000_000:
        raise MemoryError("Exceeds in-memory safety limit")
    m.update(size=[w, h], input_dtype=str(rgb.dtype))
    if desktop:
        x, proxy = analysis.render_inputs(photo)
    else:
        normalized = rgb.astype("f") / np.iinfo(rgb.dtype).max
        x = color.convert(normalized, photo.icc)
        proxy = normalized if color.is_srgb(photo.icc) else color.encode(x.clip(0, 1))
        del normalized
    d = matting.preset(c.preset, x.shape)
    stage("decode")
    mask_editor = getattr(c, "_mask_editor", None)
    treatment = getattr(c, "_surface_treatment", None)
    look = getattr(c, "_background_treatment", None)
    automatic_cleanup = look is not None and look.mode == "cleanup"
    candidate = getattr(c, "_cleanup_candidate", "C") if automatic_cleanup else None
    cleanup_surface_settings = (
        getattr(analysis, "job", {}).get("surface_settings", {}) if automatic_cleanup else {}
    )
    even_strength = 0 if look is not None and look.mode in ("natural", "cleanup") else c.even_strength
    matte = matting.matte if analysis is None else analysis.matte
    a = matte(proxy, c, d, m)
    if not np.isfinite(a).all():
        raise ValueError("Invalid matte")
    hair = m.pop("_hair_guard", None)
    initial = m.pop("_initial", None)
    uncertainty = m.pop("_uncertainty", None)
    maps = m.pop("_maximum_maps", {})
    pre_precision = m.pop("_pre_precision", None)
    selection16 = None
    if c.adaptive:
        selection16 = np.rint(a * 65535).astype("uint16")
        a = selection16.astype("f") / 65535
    m["engine"] = "python"
    m["model_type"] = c.model_type
    stage("matte")
    pool = getattr(analysis, "pool", None)
    noise = None
    # Automatic cleanup normally reuses native texture. Defer the full RGB
    # random field until a canvas or a fallback actually needs it.
    native_cleanup = (candidate == "C" and c.grain_mode == "auto" and c.grain_sample is None)
    if (pool and not native_cleanup and look is not None and look.mode != "replacement" and c.grain_mode != "off"
            and c.grain_intensity and h * w <= 36_000_000):
        noise = pool.submit(grain.samples, rgb.shape, c.seed)
    scale = min(1, 1600 / max(h, w))
    shape = round(h * scale), round(w * scale)
    small = resize(proxy, shape, cv.INTER_AREA)
    excluded = grow(
        resize(a, shape, cv.INTER_AREA) > 0.001, max(2, round(max(shape) / 340))
    )
    paper = backdrop.support(small, excluded, c, d, (h, w), m)
    if not (c.adaptive or c.preset or c.foreground_mask or c.trimap):
        a = matting.refine_neutral(proxy, a, paper)
    if analysis is not None:
        a = analysis.inspect(proxy, a, paper, hair, m, manual=bool(c.foreground_mask))
        if c.adaptive:
            selection16 = np.rint(a * 65535).astype("uint16")
            a = selection16.astype("f") / 65535
    unedited = a
    if mask_editor is not None:
        a = mask_editor.subject(a)
        if mask_editor.subject_edited and c.adaptive:
            selection16 = np.rint(a * 65535).astype("uint16")
            a = selection16.astype("f") / 65535
    if c.debug and c.adaptive and not desktop:
        from .adaptive import overlay

        preview = overlay(proxy, a)
    del proxy
    selection = a
    if not c.adaptive:
        a = matting.edge_guard(unedited, paper, c)
        if mask_editor is not None and mask_editor.subject_edited:
            np.copyto(a, selection, where=selection != unedited)
    del unedited
    excluded = grow(
        resize(a, shape, cv.INTER_AREA) > 0.001, max(2, round(max(shape) / 340))
    )
    scene = None
    if candidate == "C":
        from . import cleanup_final
        # Record the same physical boundary for the UI, Surface controls and
        # extension. The old support estimate is only a sampling hint here.
        scene = cleanup_final.analyze(x, a, {"valid": paper & ~excluded}, m)
        paper = resize((~scene[2]).astype("uint8"), shape, cv.INTER_NEAREST) > 0
        m["extension_fraction"] = float(scene[2].mean())
    stage("boundary")
    surface_options = (
        {"edit_surfaces": partial(mask_editor.surfaces, selection, paper)}
        if mask_editor is not None else {}
    )
    cleaned, aux = backdrop.clean(
        resize(x, shape, cv.INTER_AREA), paper, excluded, c, d, (h, w), m,
        **surface_options,
    )
    if automatic_cleanup:
        aux["paper"] = paper
        aux["cleaned"] = cleaned
        aux["cleanup_scene"] = scene
    if treatment is not None:
        m["surface_settings"] = treatment.settings
    if analysis is not None:
        analysis.finish(m)
    shadow_coverage = mask_editor.shadow_coverage if mask_editor is not None else None
    floor_coverage = mask_editor.floor_coverage if mask_editor is not None else None
    cleanup_change = mask_editor.cleanup_change if mask_editor is not None else None
    if mask_editor is not None:
        mask_editor.cleanup_change = None
    stage("repair")
    bg = resize(cleaned, (h, w), cv.INTER_CUBIC)
    restored = None
    if cleanup_change is not None:
        if np.any(cleanup_change > 0) and not automatic_cleanup:
            # Positive edits increase smoothing even when the baseline already
            # contains a clean plate. Grain and shadow restoration follow this pass.
            smoother = blur(cleaned, max(1, max(shape) * .025))
            increment = resize(smoother - cleaned, (h, w), cv.INTER_CUBIC)
            amount = np.clip(cleanup_change, 0, 1)
            bg = bg + increment * amount[..., None]
            del increment, amount, smoother
        if np.any(cleanup_change < 0):
            restored = np.clip(-cleanup_change, 0, 1)
    # Native detail is only retained on known paper, outside foreground support.
    if scale < 1 and c.texture_strength < 1:
        safe = resize(aux["valid"].astype("f"), (h, w))
        bg += (
            (1 - c.texture_strength)
            * (x - resize(resize(x, shape, cv.INTER_AREA), (h, w), cv.INTER_CUBIC))
            * safe[..., None]
        )
    lighting = None
    if pool and treatment is not None and even_strength:
        lighting = pool.submit(treatment.relight, cleaned, even_strength, aux["floor"], c.adaptive)
    unshadowed = aux["shadow"] < 0.02
    sample_valid = aux.pop("sample_valid", None)
    coarse_grain = aux.pop("coarse_grain", False)
    ref = grain.analyze(x, aux["valid"] & unshadowed, c.grain_sample, m,
                        fallback_valid=(sample_valid & unshadowed
                                        if sample_valid is not None else None),
                        calibrate=coarse_grain)
    if candidate == "C":
        aux["grain_future"] = noise
    elif look is None or look.mode != "replacement":
        grain.add(bg, ref, c, c.seed, m, samples_future=noise)
        del noise
    surface_delta = lighting.result() if lighting is not None else (
        treatment.relight(cleaned, even_strength, aux["floor"], c.adaptive)
        if treatment is not None and even_strength else None
    )

    def apply_appearance():
        return look.apply(
            bg, x, aux, surface_delta, ref, c, m, floor_coverage,
        )

    shadow_delta = None
    if candidate == "C" and treatment is not None and not cleanup_surface_settings and shadow_coverage is None:
        # Cleanup preserves native shadows and extends their photographed profile.
        apply_appearance()
    elif treatment is not None:
        coverage = (
            shadow_coverage if shadow_coverage is not None else resize(aux["shadow"], (h, w))
        )
        continuation_paper = (
            paper if not c.shadow_mask and shadow_coverage is None
            and (look is None or look.mode in ("seamless", "cleanup")) else None
        )
        shadow_controls = {"shadow_density", "secondary_shadow", "shadow_softness",
                           "shadow_color", "wall_shadow_removal"}
        if shadow_controls.intersection(cleanup_surface_settings):
            base_treatment = type(treatment)({
                key: value for key, value in treatment.settings.items() if key not in shadow_controls
            })
            shadow_delta = bg.copy()
            base_treatment.restore(
                x, shadow_delta, cleaned, aux, a, coverage,
                floor_override=floor_coverage, paper=continuation_paper,
            )
        treatment.restore(
            x, bg, cleaned, aux, a, coverage,
            floor_override=floor_coverage,
            appearance=apply_appearance if look is not None else None,
            paper=continuation_paper,
        )
        if shadow_delta is not None:
            np.subtract(bg, shadow_delta, out=shadow_delta)
        del coverage
    elif c.preserve_shadows:
        # Composite the actual native-resolution shadow once, retaining the contact
        # edge. This is a separate pass, never a source for the paper blur.
        sh = shadow_coverage if shadow_coverage is not None else resize(aux["shadow"], (h, w))
        sh = sh * c.shadow_strength
        rows = np.flatnonzero(sh.max(axis=1) > 0)
        y0 = max(0, int(rows[0]) - max(32, h // 50)) if rows.size else 0
        src = x[y0:]
        edge = cv.distanceTransform(paper.astype("uint8"), cv.DIST_L2, 5)
        sh = sh[y0:, ..., None]
        if not d or c.shadow_mask:
            # Fade diffuse shadows gradually where the real paper ends.
            fade = (
                max(16, 0.095 * min(shape)) if c.adaptive and not c.shadow_mask else 16
            )
            sh *= resize(ramp(edge / fade), (h, w))[y0:, ..., None]
        # Reduce small scuffs without softening the toe or the shadow's core.
        near = grow(a[y0:] > 0, 6)
        filtered = cv.medianBlur(src, 5)
        spots = (np.max(abs(filtered - src), axis=2) > 0.015) & ~near
        if c.shadow_mask:
            spots &= sh[..., 0] < 0.5
        filtered[~spots] = src[~spots]
        # Find narrow horizontal shoe rubs in otherwise smooth shadow areas.
        # Compare along and across the paper, excluding the actual contact edge.
        radius = max(1.0, h / 540)
        detail = src - cv.GaussianBlur(src, (0, 0), radius)
        ridge = cv.GaussianBlur(
            detail.mean(2), (0, 0), sigmaX=radius, sigmaY=radius * 0.23
        )
        safe = ~grow(near, int(3 * radius))
        if c.preset == "pointe":
            safe[:, round(0.34 * w) :] = False
        blemish = (ridge < (-0.022 if c.preset == "pointe" else -0.013)) & safe
        if blemish.any():
            blend = cv.GaussianBlur(
                grow(blemish, round(radius)).astype("f"), (0, 0), radius * 0.42
            )
            if c.adaptive or c.shadow_mask:
                # A narrow cast shadow can itself look like a shoe rub.
                # Taper suppression to zero in the restored shadow core.
                blend *= 1 - ramp(sh[..., 0] / max(c.shadow_strength, 1e-6))
            filtered -= detail * (blend * safe)[..., None]
        bg[y0:] += sh * (filtered - bg[y0:])
    if automatic_cleanup:
        if candidate == "B":
            from . import cleanup_scene as cleanup
        elif candidate == "C":
            from . import cleanup_final as cleanup
        else:
            from . import cleanup_adapt as cleanup

        bg = cleanup.render(x, bg, a, aux, c, m)
        aux.pop("cleanup_scene", None)
        scene = None
        aux.pop("grain_future", None)
        aux.pop("cleaned")
        aux.pop("paper")
        if cleanup_surface_settings:
            _cleanup_surface_edits(
                x, bg, paper, aux["floor"], cleanup_surface_settings, c.even_strength, c.adaptive,
                plate=cleaned,
            )
        if shadow_delta is not None:
            bg += shadow_delta
            del shadow_delta
        if cleanup_change is not None and np.any(cleanup_change > 0):
            smoother = blur(cleaned, max(1, max(shape) * .025))
            increment = resize(smoother - cleaned, (h, w), cv.INTER_CUBIC)
            bg += increment * np.clip(cleanup_change, 0, 1)[..., None]
            del increment, smoother
    del cleanup_change
    if restored is not None:
        bg = bg + restored[..., None] * (x - bg)
    stage("grain")
    foreground = None
    if c.adaptive and hair is not None:
        from .edge_color import extract

        base = matting.composite(x, np.broadcast_to(np.float32(0), x.shape), a, c)
        foreground = extract(
            x,
            a,
            hair,
            c.decontamination_strength if c.decontaminate else 0,
            m,
            base=base,
        )
        del base
        out = foreground + bg * (1 - a[..., None])
        if not c.debug:
            del foreground
    else:
        out = matting.composite(x, bg, a, c)
    relight = None
    if even_strength:
        # The original margin contains paper too. Relight that paper using
        # the true matte to avoid a dark outline on the brighter backdrop.
        if treatment is not None:
            delta = surface_delta
        else:
            delta = backdrop.lateral_correction(
                cleaned,
                even_strength,
                adaptive=c.adaptive,
                preserve_floor=c.preserve_shadows,
                floor=aux["floor"],
            )
            shadow = aux["shadow_lock"]
            if c.adaptive and c.preserve_shadows:
                # A wider fade avoids drawing the shadow detector's hard boundary
                # onto the floor when lighting on either side changes substantially.
                margin = blur(shadow, max(1, shape[0] / 24))
                shadow = np.maximum(shadow, ramp(margin / 0.20))
                # For a floating shadow, restore the measured contrast but
                # continue the broad floor lighting through its far ends.
                # Otherwise a large gradient gets stamped into the shadow mask.
                if not c.shadow_mask and not np.any(excluded & (aux["floor"] > 0.8)):
                    adjustment = np.maximum(delta.mean(axis=2), 0)
                    shadow *= 1 - ramp((adjustment - 0.012) / 0.047)

            delta *= (1 - shadow * min(c.shadow_strength, 1))[..., None]
        relight = resize(delta, (h, w), cv.INTER_CUBIC)
        if look is not None and look.coverage is not None:
            amount = look.coverage
            relight *= 1 - (amount if np.isscalar(amount) else amount[..., None])
        if restored is not None:
            relight = relight * (1 - restored[..., None])
        out += relight * (1 - selection[..., None])
        a = selection
    exterior = None
    if look is not None and look.mode == "natural":
        exterior = resize(
            ramp(cv.distanceTransform(paper.astype("uint8"), cv.DIST_L2, 5) / 3),
            (h, w),
        )
        out = x + exterior[..., None] * (out - x)
    protected = a == 1
    if selection16 is not None:
        protected = selection16 == 65535
    if exterior is not None:
        protected |= exterior == 0
    if automatic_cleanup:
        for first in range(0, h, 128):
            rows = slice(first, first + 128)
            unchanged = (bg[rows] == x[rows]).all(axis=2)
            protected[rows] |= unchanged
            np.copyto(out[rows], x[rows], where=unchanged[..., None])
    del x
    p = color.profile(c.output_profile, photo.icc)
    if pool is not None:
        out16, m["clipped_fraction"] = color.encode_master(out, p, pool)
    else:
        encoded = color.convert(out, p, True)
        if not np.isfinite(encoded).all():
            raise ValueError("Nonfinite output")
        m["clipped_fraction"] = float(((encoded < 0) | (encoded > 1)).mean())
        out16 = np.rint(encoded.clip(0, 1) * 65535).astype(np.uint16)
        del encoded
    del out
    orig = rgb if rgb.dtype == np.uint16 else rgb.astype("uint16") * 257
    if p == photo.icc:
        np.copyto(out16, orig, where=protected[..., None])
    cache_plate = getattr(c, "_cache_plate", None)
    if cache_plate is not None:
        share_plate = exterior is None and hair is None and c.adaptive
        cache_plate(orig, bg, relight, exterior, p, out16, selection if share_plate else None)
    local_repairs = getattr(c, "_local_repairs", None)
    if local_repairs is not None:
        local_repairs(out16, a, m["warnings"])
    if p == photo.icc:
        m["protected_pixels"] = int(protected.sum())
        m["protected_max_difference"] = int(
            cv.norm(out16, orig, cv.NORM_INF, protected.astype("uint8"))
        )
    stage("composite")
    io.write(dest, out16, p, photo, c.compression, c.metadata)
    stage("write_verify")
    if c.debug and desktop:
        # Desktop review needs the native matte and region proxies, not the CLI study images.
        import tifffile
        directory = dest.parent / "debug" / dest.stem
        directory.mkdir(parents=True, exist_ok=True)
        if selection16 is None:
            selection16 = np.rint(selection * 65535).astype("uint16")
        tifffile.imwrite(directory / "alpha.tif", selection16, photometric="minisblack", metadata=None)
        if mask_editor is not None:
            if mask_editor.recording is not None:
                mask_editor.recording.result()
            for label, field in mask_editor.proxies.items():
                if not cv.imwrite(str(directory / f"mask-{label}.png"), field):
                    raise OSError("Could not write review mask")
        stage("diagnostics")
        m["elapsed"] = time.monotonic() - start
        (directory / "metrics.json").write_text(json.dumps(m, indent=2))
    elif c.debug:
        directory = (
            Path(c.debug_dir) if c.debug_dir else dest.parent / "debug"
        ) / dest.stem
        directory.mkdir(parents=True, exist_ok=True)

        def save(key, z):
            if z.ndim == 3:
                z = z[..., ::-1]
            cv.imencode(".png", z)[1].tofile(directory / (key + ".png"))

        if foreground is not None:
            import tifffile

            tifffile.imwrite(
                directory / "foreground.tiff",
                np.rint(foreground.clip(0, 1) * 65535).astype("uint16"),
                photometric="rgb",
                compression="deflate",
                metadata=None,
            )
        if c.adaptive:
            save("overlay", preview)
        for label, field in (("initial", initial), ("uncertainty", uncertainty)):
            if field is None:
                field = (
                    selection if label == "initial" else 4 * selection * (1 - selection)
                )
            if field.shape != selection.shape:
                field = resize(field, selection.shape)
            save(label, np.rint(field.clip(0, 1) * 65535).astype("uint16"))
        for key, field in maps.items():
            save(key, np.rint(field.astype("f").clip(0, 1) * 65535).astype("uint16"))
        if pre_precision is not None:
            save("pre_precision", np.rint(pre_precision * 65535).astype("uint16"))
        if selection16 is None:
            selection16 = np.rint(selection * 65535).astype("uint16")
        save("alpha", selection16)
        if mask_editor is not None:
            for label, field in mask_editor.proxies.items():
                save("mask-" + label, field)
        save("protected", protected.astype("uint8") * 255)
        save("paper", paper.astype("uint8") * 255)
        vis = (small * 255).astype("uint8")
        cv.drawContours(
            vis,
            cv.findContours(
                paper.astype("uint8"), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE
            )[0],
            -1,
            (255, 70, 0),
            3,
        )
        save("boundary", vis)
        cy = np.rint(aux.pop("bend") * shape[0]).clip(0, shape[0] - 1)
        points = np.column_stack((np.arange(shape[1]), cy)).astype("int32")
        cv.polylines(vis, [points], False, (42, 32, 10), 7, cv.LINE_AA)
        cv.polylines(vis, [points], False, (255, 195, 0), 4, cv.LINE_AA)
        save("sweep", vis)
        after = color.encode(
            color.convert(resize(out16, shape, cv.INTER_AREA).astype("f") / 65535, p)
        )
        save(
            "before_after",
            np.rint(np.hstack([small, after]).clip(0, 1) * 255).astype("uint8"),
        )
        save("difference", np.clip(abs(small - after) * 1500, 0, 255).astype("uint8"))
        for key, z in aux.items():
            if z.ndim == 3:
                if c.debug == "light":
                    continue
                z = 0.5 + 8 * z if key == "high" else color.encode(z)
            save(key, (z.clip(0, 1) * 65535).astype("uint16"))
        stage("diagnostics")
        m["elapsed"] = time.monotonic() - start
        (directory / "metrics.json").write_text(json.dumps(m, indent=2))
        settings = {
            key: value for key, value in vars(c).items()
            if key not in {
                "_analysis", "_mask_editor", "_surface_treatment", "_background_treatment",
                "_local_repairs", "_cache_plate", "_optional_model_paths", "_vision_model_dir",
            }
        }
        (directory / "resolved.yaml").write_text(yaml.safe_dump(settings))
    m["elapsed"] = time.monotonic() - start
    return m
