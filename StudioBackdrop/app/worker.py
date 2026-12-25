"""Render an immutable Lightroom rendition into a verified review master."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import shutil
from pathlib import Path
from time import monotonic

import cv2 as cv
import numpy as np
import tifffile
from studio_backdrop import backdrop, color, image_io, pipeline

from . import refine
from .analysis import RenderAnalysis
from .composition import Frame, replay
from .masks import RenderMasks
from .repairs import ERASER, REPAIR_LABELS, SELECTION_TOOLS, repair
from .sampling import InvalidSample
from .surfaces import SurfaceTreatment
from .treatment import BackgroundTreatment

MAX_PIXELS = 110_000_000
FRAME_CLIP_WARNING = "The frame clips photographed anatomy. Review the edges."


def _tiff_format(path: Path) -> tuple[tuple[int, int, int], bytes, int, int]:
    # Inspect header dimensions before the engine allocates pixel buffers.
    with tifffile.TiffFile(path) as tiff:
        if len(tiff.pages) != 1 or tiff.pages[0].subifds:
            raise ValueError("Expected a single-page TIFF")
        page = tiff.pages[0]
        if page.imagedepth != 1:
            raise ValueError("Expected a two-dimensional TIFF")
        if (
            page.photometric != tifffile.PHOTOMETRIC.RGB
            or page.samplesperpixel != 3
            or page.dtype != np.uint16
            or page.bitspersample != 16
        ):
            raise ValueError("Expected a 16-bit RGB TIFF")
        width, height = page.imagewidth, page.imagelength
        if width * height > MAX_PIXELS:
            raise MemoryError("Exceeds in-memory safety limit")
        if min(width, height) < 48:
            raise ValueError("Image too small")
        orientation_tag = page.tags.get(274)
        orientation = orientation_tag.value if orientation_tag is not None else 1
        if orientation not in range(1, 9):
            raise ValueError("Invalid TIFF orientation")
        profile_tag = page.tags.get(34675)
        if profile_tag is None or not profile_tag.value:
            raise ValueError("Expected an embedded ICC profile")
        if orientation >= 5:
            width, height = height, width
        return (height, width, 3), profile_tag.value, orientation, page.compression


def validated_source(job: dict):
    source = Path(job["input"])
    shape, profile, _, _ = _tiff_format(source)
    with source.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != job["sha256"]:
            raise ValueError("Rendition SHA-256 does not match job")
    return source, shape, profile


def refine_preview(ticket, directory, *, write_candidate=True):
    job = {**ticket.job, "alpha": ticket.alpha}
    _, shape, _ = validated_source(job)
    return refine.prepare(job, ticket.geometry, directory, ticket.mode, shape[:2], write_candidate=write_candidate)


def repair_preview(result, operation, directory):
    """Render a proposed edit from the current full-resolution review master."""
    frame = Frame.from_record(result["frame"]) if result.get("frame") else None
    photo = image_io.read(result.get("source_master", result["master"]))
    subject = image_io.mask(result.get("source_alpha", result["alpha"]), photo.rgb.shape[:2])
    original = None
    if operation["kind"] == ERASER:
        files = result.get("local_base") or result["local_files"]
        original = tifffile.memmap(files["original"], mode="r")
    rgb = repair(photo.rgb, {"subject": subject}, operation, _in_place=True,
                 bounds=frame.intersection if frame else None, original=original)
    if frame:
        if frame.extends_source and (operation["kind"] in SELECTION_TOOLS
                                     or "eraser_frame" in operation or result.get("fixed_extension")):
            rgb = frame.update_scene(image_io.read(result["master"]).rgb, rgb)
        else:
            rgb = frame.render(rgb, np.rint(subject * 65535).astype(np.uint16))
    path = directory / "repair-preview.tif"
    directory.mkdir(mode=0o700)
    image_io.write(path, rgb, photo.icc, photo, compression="none", metadata="none")
    return str(path)


def _retouch_base(source, master, config, analysis, editor, reason):
    """Open a non-studio photograph unchanged for local retouching."""
    photo = image_io.read(source)
    pixels = photo.rgb
    alpha = analysis.selection
    metrics = analysis.selection_metrics
    metrics["warnings"].append(f"{reason.rstrip(' .')}. Automatic backdrop cleanup skipped. Review the original before retouching.")
    blank = np.zeros_like(alpha)
    analysis.inspect(None, alpha, blank.astype(bool), None, metrics)
    analysis.checks["required_checks"]["paper_support"] = False
    metrics["sweep"] = {"method": "fallback"}
    analysis.finish(metrics)
    if hasattr(config, "_cache_plate"):
        for name in ("original", "clean-plate"):
            tifffile.imwrite(master.parent / (name + ".tif"), pixels, photometric="rgb", metadata=None)
    _write_retouch_base(photo, master, config, editor, alpha, blank, metrics)
    return _write_retouch_report(master, metrics)


def _original_base(source, master, config, analysis, editor, notify, local_files, *, reuse_source=False):
    """Keep the Lightroom rendition as the baseline for manual retouching."""
    editor.pool = None
    started = monotonic()
    metrics = {"warnings": [], "timings": {}, "sweep": {"method": "original"}}

    def stage(name):
        nonlocal started
        now = monotonic()
        metrics["timings"][name] = now - started
        started = now
        if notify is not None:
            notify(name, metrics["timings"][name])

    photo = image_io.read(source)
    stage("decode")
    alpha = analysis.original_selection(photo, metrics)
    stage("matte")
    if local_files:
        # Original and plate are identical. Reuse the verified master when
        # there are no legacy RGB repairs changing it during this render.
        original = source if reuse_source else master
        if hasattr(config, "_local_repairs"):
            original = master.parent / "original.tif"
            tifffile.imwrite(original, photo.rgb, photometric="rgb", metadata=None)
        local_files.update(original=str(original), plate=str(original))
    blank = np.zeros((1, 1), dtype=np.float32)
    _write_retouch_base(photo, master, config, editor, alpha, blank, metrics, write_master=not reuse_source)
    stage("write_verify")
    return _write_retouch_report(master, metrics)


def _write_retouch_base(photo, master, config, editor, alpha, blank, metrics, *, write_master=True):
    debug = master.parent / "debug" / master.stem
    debug.mkdir(parents=True, exist_ok=True)
    alpha = editor.subject(alpha)
    editor.surfaces(alpha, blank, blank, blank)
    pixels = photo.rgb
    if hasattr(config, "_local_repairs"):
        config._local_repairs(pixels, alpha, metrics["warnings"])
    if write_master:
        image_io.write(master, pixels, photo.icc, photo, compression="none", metadata=config.metadata)
    tifffile.imwrite(debug / "alpha.tif", np.rint(alpha * 65535).astype(np.uint16), metadata=None)
    for name, field in editor.proxies.items():
        if not cv.imwrite(str(debug / f"mask-{name}.png"), field):
            raise OSError("Unable to save retouch masks")


def _write_retouch_report(master, metrics):
    report = {k: metrics[k] for k in ("analysis", "warnings", "timings", "sweep")}
    (master.parent / "debug" / master.stem / "metrics.json").write_text(json.dumps(report))
    return report


def _reusable_original(source, shape):
    """Use a validated source directly when it already meets native canvas requirements."""
    if source.is_symlink():
        return False
    try:
        _, _, orientation, compression = _tiff_format(source)
        if orientation != 1 or compression != tifffile.COMPRESSION.NONE:
            return False
        pixels = tifffile.memmap(source, mode="r")
        return pixels.shape == shape and pixels.dtype == np.uint16 and pixels.flags.c_contiguous
    except (OSError, ValueError, TypeError):
        return False


def render(job: dict, attempt: Path, *, stage_callback=None, cache_plate=False) -> dict:
    """Process a validated job in a new attempt directory and return ready artifacts."""
    source, shape, profile = validated_source(job)
    job = replay(job, {})
    frame_errors = []
    try:
        frame = Frame.from_job(job, shape) if job.get("frame_settings") else None
    except (ValueError, TypeError, OverflowError) as error:
        frame = None
        frame_errors.append(f"Framing needs review. {error}")
    if frame and frame.identity:
        frame = None
    analysis = RenderAnalysis(job)
    analysis.selection_preview = getattr(stage_callback, "selection_preview", None)
    config = analysis.config
    config._analysis = analysis
    look = config._background_treatment = BackgroundTreatment(job.get("background_settings", {}))

    attempt = Path(attempt).absolute()
    attempt.mkdir(mode=0o700, parents=True)
    master = attempt / "master.tif"
    debug = attempt / "debug" / master.stem
    local_files = {}
    if cache_plate:
        original = attempt / "original.tif"
        plate = attempt / "clean-plate.tif"

        def save_plate(source_pixels, background, relight, exterior, profile, master_pixels, alpha):
            tifffile.imwrite(original, source_pixels, photometric="rgb", metadata=None)
            output = tifffile.memmap(
                plate, shape=source_pixels.shape, dtype=np.uint16, photometric="rgb", metadata=None,
            )
            def write_band(row):
                rows = slice(row, row + 128)
                section = background[rows]
                if alpha is not None:
                    # The zero-alpha pixels in the seamless master already contain
                    # the final ICC-encoded plate. Convert only the covered samples.
                    output[rows] = master_pixels[rows]
                    y, x = np.nonzero(alpha[rows])
                    if not len(y):
                        return
                    section = section[y, x]
                    if relight is not None:
                        section = section + relight[rows][y, x]
                    encoded = color.convert(section[None], profile, True)[0]
                    output[rows][y, x] = np.rint(encoded.clip(0, 1) * 65535).astype(np.uint16)
                    return
                if relight is not None:
                    section = section + relight[rows]
                if exterior is not None:
                    source = color.convert(source_pixels[rows].astype(np.float32) / 65535, profile)
                    section = source + exterior[rows, :, None] * (section - source)
                encoded = color.convert(section, profile, True)
                output[rows] = np.rint(encoded.clip(0, 1) * 65535).astype(np.uint16)
            list(analysis.pool.map(write_band, range(0, len(output), 128)))
            output.flush()

        config._cache_plate = save_plate
        local_files = {"original": str(original), "plate": str(plate)}
    mask_editor = config._mask_editor = RenderMasks(job.get("mask_edits", ()), debug)
    config._surface_treatment = SurfaceTreatment(job.get("surface_settings", {}))
    repairs = [repair_edit for repair_edit in job.get("repair_edits", ())
               if repair_edit.get("visible", True)]
    reuse_source = bool(job.get("original_only") and frame is None and not frame_errors
                        and not repairs and _reusable_original(source, shape))
    framed_before_selection = None
    if repairs:
        source_pixels = None

        def apply_repairs(rgb, subject, warnings):
            nonlocal framed_before_selection, source_pixels
            for index, operation in enumerate(repairs, start=1):
                if (frame and frame.extends_source
                        and (operation["kind"] in SELECTION_TOOLS or "eraser_frame" in operation)
                        and framed_before_selection is None and not frame_errors):
                    try:
                        framed_before_selection = frame.render(
                            rgb, np.rint(subject * 65535).astype(np.uint16),
                        )
                    except ValueError as error:
                        frame_errors.append(f"Framing needs review. {error}")
                try:
                    if operation["kind"] == ERASER and source_pixels is None:
                        source_pixels = (tifffile.memmap(local_files["original"], mode="r") if cache_plate
                                         else image_io.read(source).rgb)
                    repair(rgb, {"subject": subject}, operation, _in_place=True,
                           bounds=frame.intersection if frame else None, original=source_pixels)
                except InvalidSample as error:
                    label = REPAIR_LABELS.get(operation["kind"], "Local repair")
                    message = f"{label} {index} needs review. {error}"
                    (frame_errors if frame else warnings).append(message)

        config._local_repairs = apply_repairs
    alpha = debug / "alpha.tif"
    diagnostics = debug / "metrics.json"
    try:
        import onnxruntime

        onnxruntime.disable_telemetry_events()
        options = (
            {"stage_callback": stage_callback} if stage_callback is not None else {}
        )
        try:
            with ThreadPoolExecutor(max_workers=6, thread_name_prefix="render") as pool:
                analysis.pool = pool
                mask_editor.pool = pool
                if job.get("original_only"):
                    metrics = _original_base(source, master, config, analysis, mask_editor,
                                             stage_callback, local_files, reuse_source=reuse_source)
                else:
                    metrics = pipeline.process(source, master, config, **options)
        except backdrop.InsufficientBackdrop as error:
            if (not hasattr(analysis, "selection") or job.get("backdrop_box")
                    or job.get("surface_settings") or look.mode not in ("natural", "seamless", "cleanup")):
                raise
            mask_editor.pool = None
            reuse_source = False
            metrics = _retouch_base(source, master, config, analysis, mask_editor, str(error).split(". Supply")[0])
        if reuse_source:
            master = source
        else:
            output_shape, output_profile, orientation, compression = _tiff_format(master)
            output = image_io.read(master)
            if (
                orientation != 1
                or compression != tifffile.COMPRESSION.NONE
                or output_shape != shape
                or output.rgb.shape != shape
                or output.rgb.dtype != np.uint16
                or not output.embedded
                or output_profile != profile
                or output.icc != profile
            ):
                raise ValueError("Rendered master failed TIFF verification")
        if not alpha.is_file() or not diagnostics.is_file():
            raise OSError("Rendered attempt is missing diagnostics")
        native_alpha = debug / "alpha.tif"
        coverage = tifffile.memmap(alpha, mode="r")
        if coverage is None or coverage.shape != shape[:2] or coverage.dtype != np.uint16:
            raise ValueError("Rendered matte failed verification")
        masks = {"subject": str(alpha), **{
            label: str(debug / f"mask-{label}.png") for label in mask_editor.proxies
        }}
        native_masks = {"subject": str(native_alpha), **mask_editor.native_masks}
        framing = {}
        if frame and not frame_errors:
            if frame.clips_anatomy(coverage):
                metrics["warnings"].append(FRAME_CLIP_WARNING)
            try:
                if framed_before_selection is None:
                    pixels = frame.render(output.rgb, coverage)
                else:
                    pixels = frame.update_scene(framed_before_selection, output.rgb)
            except ValueError as error:
                frame_errors.append(f"Framing needs review. {error}")
            if not frame_errors:
                framing = write_frame(
                    attempt, debug, frame, pixels, profile, output, config.metadata, master, alpha,
                    coverage, masks, native_masks, mask_editor.proxies.get("changes"),
                    fixed=framed_before_selection is not None,
                )
                del pixels
                master, alpha = Path(framing["master"]), framing["alpha"]
        metrics["warnings"].extend(frame_errors)
        if frame or frame_errors:
            evidence = json.loads(diagnostics.read_text(encoding="utf-8"))
            evidence["frame"] = framing.get("frame")
            evidence["exportable"] = not frame_errors
            evidence["warnings"] = metrics["warnings"]
            diagnostics.write_text(json.dumps(evidence), encoding="utf-8")
        if reuse_source:
            approved_master_sha256 = job["sha256"]
        else:
            with master.open("rb") as stream:
                approved_master_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    except Exception:
        shutil.rmtree(attempt, ignore_errors=True)
        raise

    identity_keys = (
        "session_id",
        "catalog_id",
        "photo_id",
        "copy_id",
        "index",
        "source",
        "input",
        "revision",
        "sha256",
    )
    return {
        "version": job.get("version", 1),
        **{key: job[key] for key in identity_keys},
        "master": str(master),
        "approved_master_sha256": approved_master_sha256,
        "alpha": str(alpha),
        "native_masks": native_masks,
        "masks": masks,
        "exportable": not frame_errors,
        **framing,
        "diagnostics": str(diagnostics),
        "appearance": look.appearance,
        "reference_digest": metrics.get("reference_digest"),
        "skipped_regions": look.skipped_regions,
        "analysis": metrics["analysis"],
        "warnings": metrics["warnings"],
        "timings": metrics["timings"],
        **({"original_only": True} if job.get("original_only") else {}),
        **({"local_files": local_files} if local_files else {}),
    }


def _write_frame_proxy(directory, label, field):
    height, width = field.shape
    scale = min(1, 1600 / max(height, width))
    proxy = cv.resize(field, (round(width * scale) or 1, round(height * scale) or 1),
                      interpolation=cv.INTER_AREA) if scale < 1 else field
    path = directory / f"framed-{label}.png"
    cv.imencode(".png", proxy)[1].tofile(path)
    return path


def write_frame(attempt, debug, frame, pixels, profile, output, metadata, master, alpha,
                coverage, masks, native_masks, changes, *, fixed=False):
    """Materialize the same verified TIFF and mask set for fresh and cached scenes."""
    framed = attempt / "framed.tif"
    image_io.write(framed, pixels, profile, output, compression="none", metadata=metadata)
    del pixels
    if _tiff_format(framed) != ((frame.height, frame.width, 3), profile, 1, tifffile.COMPRESSION.NONE):
        raise ValueError("Framed master failed TIFF verification")
    framing = {
        "frame": frame.record, "source_master": str(master), "source_alpha": str(alpha),
        "source_masks": masks.copy(), "source_native_masks": native_masks.copy(),
        "fixed_extension": fixed,
    }
    master = framed
    for label, original in native_masks.items():
        data = coverage if label == "subject" else tifffile.memmap(original, mode="r")
        field = frame.matte(data)
        native = debug / f"framed-{label}.tif"
        tifffile.imwrite(native, field, photometric="minisblack")
        native_masks[label] = str(native)
        masks[label] = str(_write_frame_proxy(debug, label, field))
    if changes is not None:
        data = cv.resize(changes, (frame.source_width, frame.source_height))
        masks["changes"] = str(_write_frame_proxy(debug, "changes", frame.matte(data)))
    alpha = native_masks["subject"]
    return {**framing, "master": str(master), "alpha": str(alpha),
            "masks": masks, "native_masks": native_masks}
