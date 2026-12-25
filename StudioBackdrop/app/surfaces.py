"""Sweep-aware background treatment shared by review and delivery renders."""

import cv2 as cv
import numpy as np
from studio_backdrop import backdrop, cli, color
from studio_backdrop.utils import blur, grow, ramp, resize

from . import shadows


# Labels and defaults also populate the per-photo controls.
CONTROLS = {
    "sweep_position": ("Sweep position", None),
    "sweep_width": ("Sweep width", .075),
    "sweep_blend": ("Sweep blend", 1.),
    "wall_smoothing": ("Wall smoothing", 1.),
    "wall_evenness": ("Wall evenness", 1.),
    "wall_color": ("Wall color correction", 1.),
    "floor_scuffs": ("Floor scuffs", 1.),
    "floor_footprints": ("Floor footprints", 1.),
    "floor_wrinkles": ("Floor wrinkles", 1.),
    "floor_stains": ("Floor stains", 1.),
    "floor_lighting": ("Floor lighting correction", 0.),
    "shadow_density": ("Shadow density", 1.),
    "shadow_softness": ("Shadow softness", 0.),
    "secondary_shadow": ("Secondary shadow", 1.),
    "shadow_color": ("Shadow color retention", 1.),
    "wall_shadow_removal": ("Wall shadow removal", 0.),
}


def settings_for(values):
    return {
        key: None if (value := values.get(key, default)) is None else min(1., max(0., float(value)))
        for key, (_, default) in CONTROLS.items()
    }


class SurfaceTreatment:
    def __init__(self, settings):
        self.settings = settings_for(settings)

    def position(self, detected):
        override = self.settings["sweep_position"]
        return detected if override is None else override

    def sweep(self, floor, curve):
        width = max(.005, self.settings["sweep_width"])
        blend = self.settings["sweep_blend"]
        if width == .075 and blend == 1:
            return floor
        # The engine positions the floor blend a little above the visible bend.
        offset = np.arange(floor.shape[0], dtype="f")[:, None] / floor.shape[0] - curve + .0775
        gradual = ramp(offset / width + .5)
        return gradual * blend + (offset >= 0) * (1 - blend)

    def shadow_mask(self, rgb, valid, floor, detected):
        return shadows.coverage(rgb, valid, floor, detected)

    def relight(self, cleaned, strength, floor, adaptive):
        delta = backdrop.lateral_correction(
            cleaned, strength, adaptive=adaptive, preserve_floor=True, floor=floor,
        )
        weight = (
            (1 - floor) * self.settings["wall_evenness"]
            + floor * self.settings["floor_lighting"]
        )
        return delta * weight[..., None]

    @staticmethod
    def unshadowed(paper, model, valid, shadow):
        # Sample across each row first so a wide cast shadow cannot leave a gap
        # in normalized convolution or mix the wall and floor illumination.
        weight = valid * (1 - shadow)
        kernel = (max(3, int(paper.shape[1] * .48) | 1), 1)
        support = cv.blur(weight, kernel)
        sampled = cv.blur(paper * weight[..., None], kernel)
        blend = ramp(support / .18)[..., None]
        sampled /= np.maximum(support[..., None], 1e-6)
        return model + (sampled - model) * blend

    def restore(self, source, output, cleaned, aux, alpha, coverage, *, floor_override=None,
                appearance=None, paper=None):
        """Put the measured surface detail back on a clean, shadow-free plate."""
        shape = alpha.shape
        settings = self.settings
        floor = floor_override if floor_override is not None else resize(aux["floor"], shape)
        visible = resize((aux["valid"] | aux["defects"]).astype("f"), shape)
        weights = (floor * visible)[..., None]

        # Split native spots, fine ridges, broad imprints, and color residuals.
        # Build them on the small paper estimate so subject colors stay outside.
        extended = aux["extended"]
        smooth = aux["low"]
        without_shadow = 1 - aux["shadow"]
        ridge = (extended - smooth) * without_shadow[..., None]
        original_lighting = blur(smooth, max(1, min(smooth.shape[:2]) / 45))
        mid = smooth - original_lighting
        chroma = mid - mid.mean(axis=2, keepdims=True)
        luminance = mid - chroma
        wrinkle = luminance - blur(luminance, max(1, min(smooth.shape[:2]) / 120))
        correction = (
            (1 - settings["floor_wrinkles"]) * (ridge + wrinkle)
            + (1 - settings["floor_footprints"]) * (luminance - wrinkle)
            + (1 - settings["floor_stains"]) * chroma
        )
        if np.any(correction):
            output += resize(correction, shape, cv.INTER_CUBIC) * weights
        if settings["floor_lighting"] < 1:
            # Both lighting estimates already continue beyond the sampled paper.
            # Applying the paper mask here would put its edge back in the image.
            modeled_lighting = blur(cleaned, max(1, min(smooth.shape[:2]) / 45))
            lighting = resize(original_lighting - modeled_lighting, shape, cv.INTER_CUBIC)
            lighting *= (1 - settings["floor_lighting"]) * floor[..., None]
            output += lighting
            del lighting
        if settings["floor_scuffs"] < 1:
            spots = source - cv.medianBlur(source, 5)
            output += (1 - settings["floor_scuffs"]) * spots * weights

        restore_wall = settings["wall_smoothing"] < 1 or settings["wall_color"] < 1
        has_shadow = np.any(coverage)
        if restore_wall or has_shadow:
            plate = resize(cleaned, shape, cv.INTER_CUBIC)
            if restore_wall:
                wall = ((1 - floor) * visible * (1 - coverage))[..., None]
                change = source - plate
                output += (1 - settings["wall_smoothing"]) * change * wall
                if settings["wall_color"] < 1:
                    change -= change.mean(2, keepdims=True)
                    output += (
                        (1 - settings["wall_color"]) * settings["wall_smoothing"]
                        * change * wall
                    )
        matched = appearance() if appearance is not None else None
        if has_shadow:
            continuation = (
                shadows.continuation(extended, cleaned, aux["shadow"], aux["floor"],
                                     paper, aux["valid"], settings)
                if paper is not None else None
            )
            shadows.restore(source, output, plate, coverage, floor, alpha, settings, matched,
                            continuation=continuation)


def treat(rgb: np.ndarray, masks: dict, settings: dict) -> np.ndarray:
    """Treat linear-light float RGB or encoded, unsigned RGB with authored coverage."""
    treatment = SurfaceTreatment(settings)
    encoded = np.issubdtype(rgb.dtype, np.unsignedinteger)
    maximum = np.iinfo(rgb.dtype).max if encoded else 1
    source = rgb.astype("f") / maximum
    if encoded:
        source = color.decode(source)
    shape = source.shape[:2]
    subject = np.asarray(masks.get("subject", np.zeros(shape)), dtype="f")
    paper = np.asarray(masks.get("paper", masks.get("backdrop", np.ones(shape))), dtype="f") > .5
    excluded = grow(subject > .001, 2)
    config = cli.config(["process", "rendition.tif"])
    config._surface_treatment = treatment
    cleaned, aux = backdrop.clean(
        source, paper, excluded, config, None, shape, {},
        floor_override=masks.get("floor"), shadow_override=masks.get("shadow"),
    )
    output = cleaned.copy()
    output += treatment.relight(cleaned, config.even_strength, aux["floor"], True)
    treatment.restore(source, output, cleaned, aux, subject, aux["shadow"],
                      paper=paper if "shadow" not in masks else None)
    output = output * (1 - subject[..., None]) + source * subject[..., None]
    if encoded:
        output = np.rint(color.encode(output.clip(0, 1)) * maximum).astype(rgb.dtype)
    else:
        output = output.clip(0, 1).astype(rgb.dtype)
    output[subject == 1] = rgb[subject == 1]
    return output
