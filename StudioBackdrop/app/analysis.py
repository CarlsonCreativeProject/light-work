"""Full-resolution subject analysis and review evidence for desktop renders."""

import hashlib
import json
import sqlite3
from contextlib import suppress
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import cv2 as cv
import imagecodecs
import numpy as np
from PIL import Image
from studio_backdrop import backdrop, cli, color, image_io, matting, sweep
from studio_backdrop.crossing_detail import refine_crossings
from studio_backdrop.utils import grow, resize

from . import approval, studio_select, selection_queue

DEFAULT_QUALITY = studio_select.NAME
_CACHE_VERSION = 4


def configuration(job, quality=DEFAULT_QUALITY):
    args = [
        "process", str(job["input"]), "--debug", "light", "--compression", "none",
        "--output-profile", "source",
    ]
    for key in ("foreground_mask", "shadow_mask", "floor_start"):
        if job.get(key) is not None:
            args.extend(("--" + key.replace("_", "-"), str(job[key])))
    if job.get("backdrop_box") is not None:
        args.extend(("--backdrop-box", *map(str, job["backdrop_box"])))
    config = cli.config(args)
    if config.adaptive:
        config.model_type = studio_select.NAME
    return DEFAULT_QUALITY, config


def _read_cache(path, shape):
    if path.is_symlink():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            alpha = stored["alpha"]
            if (alpha.shape != shape or alpha.dtype != np.float32 or not np.isfinite(alpha).all()
                    or alpha.min() < 0 or alpha.max() > 1 or alpha.min() == alpha.max()):
                return None
            evidence = json.loads(stored["metadata"].item())
            if not isinstance(evidence, dict) or not isinstance(evidence.get("warnings"), list):
                return None
            for name in stored.files:
                if name.startswith("field/"):
                    evidence[name.removeprefix("field/")] = stored[name]
                elif name.startswith("map/"):
                    evidence.setdefault("_maximum_maps", {})[name.removeprefix("map/")] = stored[name]
            return alpha, evidence
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        return None


def _write_cache(path, alpha, evidence):
    if path.is_symlink():
        return
    fields = {"alpha": alpha}
    metadata = {}
    for name, value in evidence.items():
        if isinstance(value, np.ndarray):
            fields[f"field/{name}"] = value
        elif name == "_maximum_maps":
            fields.update({f"map/{key}": field for key, field in value.items()})
        else:
            metadata[name] = value
    temp = None
    try:
        fields["metadata"] = np.array(json.dumps(metadata))
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            np.savez_compressed(stream, **fields)
        temp.replace(path)
    except (OSError, ValueError, TypeError):
        # Cache availability does not determine whether a master can be rendered.
        pass
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)


def selection_source(rgb):
    h, w = rgb.shape[:2]
    scale = min(1., 384 / max(h, w))
    return cv.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_AREA)


def selection_thumbnail(proxy, alpha, profile=None, *, with_outline=False):
    """In-memory grid preview only. Never draw on the working image or matte."""
    h, w = alpha.shape
    scale = min(1., 384 / max(h, w))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    rgb = cv.resize(proxy, size, interpolation=cv.INTER_AREA)
    if np.issubdtype(rgb.dtype, np.integer):
        rgb = rgb.astype(np.float32) / np.iinfo(rgb.dtype).max
    rgb = np.rint(rgb.clip(0, 1) * 255).astype("uint8")
    outline = (255, 222, 80)
    if profile and not color.is_srgb(profile):
        values = np.array([[outline]], dtype=np.float32) / 255
        converted = imagecodecs.cms_transform(
            values, color.srgb(), profile, colorspace="rgb", outcolorspace="rgb", intent=1,
        )
        outline = tuple(np.rint(converted.clip(0, 1).ravel() * 255).astype(int).tolist())
    mask = (cv.resize(alpha, size, interpolation=cv.INTER_AREA) >= .5).astype("uint8")
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    cv.drawContours(rgb, contours, -1, outline, 1, cv.LINE_AA)
    encoded = BytesIO()
    Image.fromarray(rgb).save(encoded, "PNG", icc_profile=profile or color.srgb())
    if not with_outline:
        return encoded.getvalue()
    # Keep a small immediate preview, then composite just the outline over
    # the display-sized rendition once Grid has decoded it.
    layer = np.zeros((*mask.shape, 4), np.uint8)
    cv.drawContours(layer, contours, -1, (*outline, 255), 1, cv.LINE_8)
    overlay = BytesIO()
    Image.fromarray(layer).save(overlay, "PNG", icc_profile=profile or color.srgb())
    return encoded.getvalue(), overlay.getvalue()


class RenderAnalysis:
    """Use the same analysis for an inspection and for the master renderer."""

    selection_preview = None

    def __init__(self, job, quality=DEFAULT_QUALITY):
        self.quality, self.config = configuration(job, quality)
        self.job = job
        self.identity = job.get("sha256")
        self.input = Path(job["input"])
        self.index = job.get("index")
        self.session_id = job.get("session_id")
        self.checks = None
        self.frame = job.get("frame_settings")

    def _cache_path(self, c, shape):
        directory = self.input.with_suffix(".analysis")
        if (
            self.input.name != f"{self.index}.tif"
            or self.input.parent.name != "input"
            or self.input.parent.parent.name != self.session_id
            or self.input.parent.is_symlink()
            or self.input.parent.parent.is_symlink()
            or directory.is_symlink()
        ):
            return None
        settings = {
            key: value for key, value in vars(c).items()
            if key not in {"_analysis", "_mask_editor", "_surface_treatment",
                           "_background_treatment", "_local_repairs", "_cache_plate"}
        }
        # The SHA covers the entire Lightroom TIFF, including orientation, ICC and crop.
        key = (_CACHE_VERSION, self.identity, shape, self.frame, settings, self.provider)
        digest = hashlib.sha256(repr(key).encode()).hexdigest()
        return directory / f"{digest}.npz"

    def render_inputs(self, photo):
        if self.selection_preview:
            self._thumbnail_source = selection_source(photo.rgb), photo.icc
        return selection_queue.decoded(self.job, photo.rgb.shape) or color.render_inputs(photo.rgb, photo.icc)

    def matte(self, proxy, c, preset, metrics):
        alpha = self._matte(proxy, c, preset, metrics)
        if getattr(c, "_analysis", None) is self and self.quality != "Manual":
            self.selection = alpha
            self.selection_metrics = metrics
            if (not self.job.get("original_only")
                    and metrics.get("studio_select", {}).get("no_subject")):
                raise backdrop.InsufficientBackdrop("No portrait detected.")
            if self.selection_preview:
                with suppress(cv.error, OSError, TypeError, ValueError):
                    image, profile = getattr(self, "_thumbnail_source", (proxy, None))
                    self.selection_preview(selection_thumbnail(image, alpha, profile, with_outline=True))
        return alpha

    def original_selection(self, photo, metrics):
        """Prepare subject protection without analyzing a backdrop."""
        c = self.config
        proxy = self.render_inputs(photo)[1]
        try:
            alpha = self.matte(proxy, c, matting.preset(c.preset, proxy.shape), metrics)
        except (OSError, RuntimeError, ValueError) as error:
            if c.foreground_mask or c.trimap or c.preset:
                raise
            alpha = np.zeros(photo.rgb.shape[:2], dtype=np.float32)
            metrics["warnings"].append(f"Subject selection unavailable. {error}")
        if not np.isfinite(alpha).all():
            raise ValueError("Invalid matte")
        selected = bool(np.any(alpha))
        metrics["analysis"] = {
            **approval.runtime_identity(),
            "quality": self.quality,
            "issues": [],
            "required_checks": {"subject_matte": selected},
            "checks_complete": False,
            "fallbacks": [],
            "coverage": {"subject": float(np.mean(alpha))},
        }
        return alpha

    def _matte(self, proxy, c, preset, metrics):
        if c.foreground_mask or c.trimap or preset:
            self.quality = "Manual"
            return matting.matte(proxy, c, preset, metrics)
        self.provider = studio_select.identity()
        if not self.identity:
            return studio_select.infer(proxy, self.provider, metrics)
        shape = proxy.shape[:2]
        path = self._cache_path(c, shape)
        result = _read_cache(path, shape) if path is not None else None
        cached = True
        if result is None:
            # Reserve this rendition while producing a cache miss. SQLite releases
            # the lock even if the Lightroom worker is cancelled mid-inference.
            connection = None
            try:
                if path is not None:
                    path.parent.mkdir(mode=0o700, exist_ok=True)
                    lock = path.parent / "cache.sqlite"
                    if not lock.is_symlink():
                        connection = sqlite3.connect(lock, timeout=300)
                        connection.execute("BEGIN IMMEDIATE")
                        result = _read_cache(path, shape)
            except (OSError, sqlite3.Error):
                if connection is not None:
                    connection.close()
                connection = None
            try:
                if result is None:
                    evidence = {"warnings": []}
                    cached = False
                    prepared = selection_queue.take(self.job, self.provider, shape)
                    if prepared is None:
                        alpha = studio_select.infer(proxy, self.provider, evidence)
                    else:
                        alpha, evidence = prepared
                    result = alpha, evidence
                    if connection is not None and not evidence.get("studio_select", {}).get("incomplete"):
                        _write_cache(path, alpha, evidence)
            finally:
                if connection is not None:
                    connection.close()
        alpha, evidence = result
        if cached:
            evidence["studio_select"] = {"provider": studio_select.NAME, "cache_hit": True, "total": 0.0}
        metrics["warnings"].extend(evidence.pop("warnings"))
        metrics.update(evidence)
        return alpha

    def inspect(self, proxy, alpha, paper, hair, metrics, *, manual=False):
        """Check where the subject outline crosses the detected paper boundary."""
        paper_size = paper.shape
        subject = resize(alpha, paper_size, cv.INTER_AREA) > 0.25
        paper_edge = grow(paper, 2) & ~grow(paper, -2)
        subject_edge = grow(subject, 2) & ~grow(subject, -2)
        nearby = grow(paper_edge & subject_edge, 3)
        count, _, stats, _ = cv.connectedComponentsWithStats(nearby.astype("uint8"))
        height, width = alpha.shape
        sy, sx = height / paper_size[0], width / paper_size[1]
        padding = max(12, round(max(alpha.shape) * 0.008))
        issues = []
        crossings = []
        output = alpha
        for x, y, w, h, _ in stats[1:count]:
            x0 = max(0, int(x * sx) - padding)
            y0 = max(0, int(y * sy) - padding)
            x1 = min(width, int(np.ceil((x + w) * sx)) + padding)
            y1 = min(height, int(np.ceil((y + h) * sy)) + padding)
            box = [x0, y0, x1, y1]
            region = np.s_[y0:y1, x0:x1]
            crop = alpha[region]
            hair_crop = hair[region] if hair is not None else np.zeros(crop.shape, bool)
            local = {}
            refine_crossings(proxy[region], crop.copy(), hair_crop, local)
            measurements = {"native": local["crossing_detail"]}
            # Inspection is diagnostic. Never rewrite the source matte at a paper crossing.
            checked = bool(measurements["native"]["examined"])
            landmarks = any(
                x0 <= cx < x1 and y0 <= cy < y1
                for cx, cy in metrics.get("hand_landmark_centers", [])
            )
            crossings.append({
                "kind": "backdrop_crossing", "box": box, "checked": checked,
                "hand_landmarks": landmarks, "resolved": checked and landmarks,
                "measurements": measurements,
            })
        issues.extend(crossings)
        for box in metrics.get("review_boxes", []):
            issues.append({"kind": "uncertain_boundary", "box": box, "checked": True})

        vision = metrics.get("mediapipe", {})
        required = {
            "subject_matte": not metrics.get("studio_select", {}).get("no_subject", False),
            "paper_support": True,
            "local_crossing": all(issue["checked"] for issue in crossings),
        }
        if crossings:
            required["hand_helper_used"] = all(issue["hand_landmarks"] for issue in crossings)
        unresolved = sum(not issue["resolved"] for issue in crossings)
        if unresolved:
            metrics["warnings"].append(
                f"Review {unresolved} backdrop crossing regions with limited local evidence."
            )
        fallbacks = []
        if not all(required.values()) or vision.get("error") or any(
            "unavailable" in warning.casefold() or "fell back" in warning.casefold()
            for warning in metrics["warnings"]
        ):
            fallbacks.append("fallback")
            metrics["warnings"].append(
                "Limited analysis. Review uncertain subject edges and paper crossings."
            )

        models = {
            name: metrics[key]
            for name, key in (
                ("U2Net", "model_sha256"),
                ("BiRefNet", "portrait_model_sha256"),
                ("pose", "pose_model_sha256"),
            )
            if key in metrics
        }
        if vision.get("models"):
            models.update(vision["models"])
        provider = next(iter(metrics.get("providers", ())), None)
        self.checks = {
            **approval.runtime_identity(),
            "quality": self.quality,
            "issues": issues,
            "required_checks": required,
            "checks_complete": all(required.values()) and not fallbacks,
            "fallbacks": fallbacks,
            "device": provider or self.config.device,
            "models": models,
            "coverage": {
                "subject": float(np.mean(output)),
                "paper": float(np.mean(paper)),
                "crossings_checked": sum(issue["checked"] for issue in crossings),
                "crossings_unresolved": unresolved,
                "detection_scales": metrics.get("detection_scales", []),
            },
        }
        metrics["analysis"] = self.checks
        return output

    def finish(self, metrics):
        self.checks["surface"] = metrics["sweep"]
        established = metrics["sweep"]["method"] != "fallback"
        self.checks["required_checks"]["sweep_transition"] = established
        if not established:
            self.checks["checks_complete"] = False
            if "fallback" not in self.checks["fallbacks"]:
                self.checks["fallbacks"].append("fallback")


def analyze(job: dict, quality: str = DEFAULT_QUALITY) -> dict:
    """Return float32 masks and JSON-ready review metadata in oriented coordinates."""
    from .worker import validated_source

    source, _, _ = validated_source(job)
    analysis = RenderAnalysis(job, quality)
    c = analysis.config
    photo = image_io.read(source, c.input_profile)
    normalized = photo.rgb.astype("f") / np.iinfo(photo.rgb.dtype).max
    linear = color.convert(normalized, photo.icc)
    proxy = normalized if color.is_srgb(photo.icc) else color.encode(linear.clip(0, 1))
    preset = matting.preset(c.preset, proxy.shape)
    metrics = {"warnings": []}
    alpha = analysis.matte(proxy, c, preset, metrics)
    if c.adaptive:
        alpha = np.rint(alpha * 65535).astype("uint16").astype("f") / 65535
    height, width = alpha.shape
    scale = min(1, 1600 / max(height, width))
    shape = round(height * scale), round(width * scale)
    small = resize(proxy, shape, cv.INTER_AREA)
    excluded = grow(resize(alpha, shape, cv.INTER_AREA) > 0.001,
                    max(2, round(max(shape) / 340)))
    paper = backdrop.support(small, excluded, c, preset, alpha.shape, metrics)
    if not (c.adaptive or c.preset or c.foreground_mask or c.trimap):
        alpha = matting.refine_neutral(proxy, alpha, paper)
    hair = metrics.get("_hair_guard")
    alpha = analysis.inspect(proxy, alpha, paper, hair, metrics,
                             manual=bool(c.foreground_mask))
    if c.adaptive:
        alpha = np.rint(alpha * 65535).astype("uint16").astype("f") / 65535
    from .masks import RenderMasks

    editor = RenderMasks(job.get("mask_edits", ()))
    unedited = alpha
    alpha = editor.subject(alpha)
    if c.adaptive:
        if editor.subject_edited:
            alpha = np.rint(alpha * 65535).astype("uint16").astype("f") / 65535
        boundary = alpha
    else:
        boundary = matting.edge_guard(unedited, paper, c)
        if editor.subject_edited:
            np.copyto(boundary, alpha, where=alpha != unedited)
    excluded = grow(resize(boundary, shape, cv.INTER_AREA) > 0.001,
                    max(2, round(max(shape) / 340)))
    valid = grow(paper, -max(1, round(3 * max(shape) / 1280))) & ~excluded
    from .surfaces import SurfaceTreatment

    treatment = SurfaceTreatment(job.get("surface_settings", {}))
    floor, curve = sweep.detect(
        color.encode(resize(linear, shape, cv.INTER_AREA).clip(0, 1)),
        valid, metrics, treatment.position(c.floor_start),
    )
    analysis.finish(metrics)
    masks = {
        "subject": np.asarray(alpha, dtype="f"),
        "paper": resize(paper.astype("f"), alpha.shape, cv.INTER_NEAREST),
        "floor": resize(treatment.sweep(floor, curve), alpha.shape),
        "uncertainty": (
            np.maximum(metrics["_uncertainty"], 4 * alpha * (1 - alpha))
            if "_uncertainty" in metrics else 4 * alpha * (1 - alpha)
        ).clip(0, 1).astype("f", copy=False),
    }
    if hair is not None:
        masks["hair"] = hair.astype("f")
    return {**analysis.checks, "masks": masks}
