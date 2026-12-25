"""Production background appearance rendering in linear light."""

from copy import copy

import cv2 as cv
import numpy as np
from studio_backdrop import color, grain, image_io
from studio_backdrop.utils import resize

from . import reference

MODES = {
    "cleanup": "Background Cleanup",
    "natural": "Natural Retouch",
    "seamless": "Seamless Studio",
    "replacement": "Replacement",
    "reference": "Match Reference",
}
REPLACEMENTS = {
    "solid": "Solid Color", "sampled": "Sampled Color", "linear": "Linear Gradient",
    "radial": "Radial Gradient", "multipoint": "Multipoint Gradient", "image": "Imported Image",
}


def match(reference_result: dict, target: dict) -> dict:
    """Apply a finished reference to a target job while preserving target geometry."""
    frozen = reference.freeze(reference_result.get("appearance", reference_result))
    return {**target, "background_settings": {"mode": "reference", "reference": frozen}}


def _unit_point(value):
    x, y = map(float, value)
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Gradient and sample coordinates must be in 0–100% of the frame")
    return x, y


def _color(value):
    if not isinstance(value, str) or len(value) != 7 or not value.startswith("#"):
        raise ValueError("Use a color in #RRGGBB format")
    return color.decode(np.array(list(bytes.fromhex(value[1:])), dtype="f") / 255)


def _grid(shape, first, last):
    height, width = shape
    return np.arange(width, dtype="f")[None, :] / max(1, width - 1), (
        np.arange(first, last, dtype="f")[:, None] / max(1, height - 1)
    )


class Replacement:
    def __init__(self, settings):
        self.kind = settings["kind"]
        if self.kind not in REPLACEMENTS:
            raise ValueError("Unknown replacement type")
        if self.kind == "solid":
            self.rgb = _color(settings["color"])
        elif self.kind == "sampled":
            self.point = _unit_point(settings["sample"])
        elif self.kind == "image":
            self.image = settings["image"]
        else:
            self.stops = [(_unit_point((x, y)), _color(rgb)) for x, y, rgb in settings["stops"]]
            points = {point for point, _ in self.stops}
            minimum = 3 if self.kind == "multipoint" else 2
            maximum = 12 if self.kind == "multipoint" else 2
            if len(points) != len(self.stops) or not minimum <= len(points) <= maximum:
                raise ValueError("Supply distinct gradient points")

    def paint(self, output, source):
        height, width = source.shape[:2]
        if self.kind == "solid":
            output[:] = self.rgb
        elif self.kind == "sampled":
            x, y = self.point
            output[:] = source[round(y * (height - 1)), round(x * (width - 1))]
        elif self.kind == "image":
            photo = image_io.read(self.image)
            plate = color.convert(photo.rgb.astype("f") / np.iinfo(photo.rgb.dtype).max, photo.icc)
            # Cover the frame with a centered aspect-preserving crop.
            h, w = plate.shape[:2]
            crop_w = max(1, min(w, round(h * width / height)))
            crop_h = max(1, min(h, round(w * height / width)))
            left, top = (w - crop_w) // 2, (h - crop_h) // 2
            interpolation = cv.INTER_AREA if crop_w > width else cv.INTER_CUBIC
            output[:] = resize(plate[top:top + crop_h, left:left + crop_w], (height, width), interpolation)
        else:
            for first in range(0, height, 256):
                last = min(first + 256, height)
                x, y = _grid((height, width), first, last)
                output[first:last] = self._gradient(x, y, width / height)

    def _gradient(self, x, y, aspect):
        if self.kind == "multipoint":
            total = np.zeros((y.shape[0], x.shape[1]), dtype="f")
            values = np.zeros((*total.shape, 3), dtype="f")
            for (px, py), rgb in self.stops:
                weight = 1 / np.maximum(((x - px) * aspect)**2 + (y - py)**2, 1e-8)
                total += weight
                values += weight[..., None] * rgb
            return values / total[..., None]
        (sx, sy), start = self.stops[0]
        (ex, ey), end = self.stops[1]
        dx, dy = (ex - sx) * aspect, ey - sy
        xx, yy = (x - sx) * aspect, y - sy
        if self.kind == "linear":
            position = (xx * dx + yy * dy) / (dx**2 + dy**2)
        else:
            position = np.sqrt((xx**2 + yy**2) / (dx**2 + dy**2))
        return start + np.clip(position, 0, 1)[..., None] * (end - start)


class BackgroundTreatment:
    def __init__(self, settings):
        self.mode = settings.get("mode", "seamless")
        if self.mode not in MODES:
            raise ValueError("Unknown background mode")
        self.replacement = Replacement(settings) if self.mode == "replacement" else None
        self.reference = reference.freeze(settings["reference"]) if self.mode == "reference" else None
        self.appearance = None
        self.skipped_regions = []
        self.coverage = None

    def apply(self, bg, source, aux, relight, estimate, config, metrics, floor_override):
        """Apply the look before photographed shadows and the subject are composited."""
        metrics["background_mode"] = self.mode
        if self.reference:
            metrics["reference_digest"] = self.reference["digest"]
        bend, regions = reference.floor_geometry(
            aux["floor"], aux["valid"], metrics["sweep"]["method"], floor_override is not None,
        )
        inherited = {}
        shadow_matches = []
        if self.replacement:
            self.replacement.paint(bg, source)
            self.coverage = 1
            estimate = None
        elif self.reference:
            inherited = {
                name: reference.region_appearance(self.reference, name) for name in reference.REGIONS
                if name in regions and name in self.reference["regions"]
            }
            self.skipped_regions = [name for name in reference.REGIONS if name not in inherited]
            for name in self.skipped_regions:
                metrics["warnings"].append(f"Match Reference skipped {name}: no corresponding visible surface.")
            if inherited:
                floor = (
                    floor_override if floor_override is not None else resize(aux["floor"], bg.shape[:2])
                ) if "floor" in regions else 0
                weights = {"wall": 1 - floor, "floor": floor}
                self.coverage = 1 if len(inherited) == 2 else weights[next(iter(inherited))]
                self._match(bg, bend, inherited, weights, config, metrics)
                shadow_matches = [(data["shadow"], weights[name]) for name, data in inherited.items()]

        # Use area sampling for the frozen appearance and carry a native grain model
        # separately. This samples the finished backdrop with no subject or shadows.
        plate = resize(bg, aux["floor"].shape, cv.INTER_AREA)
        if relight is not None:
            weight = 1 - self.coverage if self.coverage is not None else 1
            if not np.isscalar(weight):
                weight = resize(weight, aux["floor"].shape, cv.INTER_AREA)[..., None]
            plate = plate + relight * weight
        grain_record = self._grain_record(estimate, config)
        shadow = {key: config._surface_treatment.settings[key] for key in reference.SHADOW_KEYS}
        appearances = {
            name: (inherited[name]["grain"], inherited[name]["shadow"])
            if name in inherited else (grain_record, shadow)
            for name in regions
        }
        self.appearance = reference.capture(plate, bend, appearances)
        metrics["skipped_regions"] = self.skipped_regions
        return shadow_matches

    @staticmethod
    def _grain_record(estimate, config):
        if estimate is None or config.grain_mode == "off" or not config.grain_intensity:
            return None
        cov, rho, gain, variance = estimate[:4]
        record = {
            "covariance": cov.tolist(), "correlation": rho, "gain": gain,
            "variance": variance, "mode": config.grain_mode, "intensity": config.grain_intensity,
        }
        if len(estimate) > 4:
            record["calibration"] = estimate[4]
        return record

    def _match(self, bg, bend, inherited, weights, config, metrics):
        height, width = bg.shape[:2]
        boundary = np.interp(np.linspace(0, 1, width), np.linspace(0, 1, len(bend)), bend).astype("f")
        coverage = self.coverage
        bg *= 1 - (coverage if np.isscalar(coverage) else coverage[..., None])
        for name, appearance in inherited.items():
            grid = reference.plate_grid(appearance["plate"])
            weight = weights[name]
            measured = appearance["grain"]
            layer = np.empty_like(bg) if measured is not None else None
            for first in range(0, height, 256):
                last = min(first + 256, height)
                x, y = _grid((height, width), first, last)
                row = (
                    y / np.maximum(boundary, 1e-6) if name == "wall" else
                    (y - boundary) / np.maximum(1 - boundary, 1e-6)
                )
                map_x = np.broadcast_to(x * (reference.GRID - 1), row.shape).copy()
                remapped = cv.remap(
                    grid, map_x, row.clip(0, 1) * (reference.GRID - 1), cv.INTER_LINEAR,
                )
                if layer is None:
                    amount = weight if np.isscalar(weight) else weight[first:last, :, None]
                    bg[first:last] += remapped * amount
                else:
                    layer[first:last] = remapped
            if layer is not None:
                grain_config = copy(config)
                grain_config.grain_mode = measured["mode"]
                grain_config.grain_intensity = measured["intensity"]
                estimate = (
                    np.asarray(measured["covariance"]), measured["correlation"],
                    measured["gain"], measured["variance"],
                )
                if "calibration" in measured:
                    estimate += (measured["calibration"],)
                grain.add(layer, estimate, grain_config, config.seed, metrics)
                layer *= weight if np.isscalar(weight) else weight[..., None]
                bg += layer
