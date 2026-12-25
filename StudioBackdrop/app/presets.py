"""Read and write reusable settings-only Light Work presets."""

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import reference
from .composition import SETTING_GROUPS, transferable, validate_frame_settings
from .surfaces import CONTROLS
from .treatment import MODES, Replacement

_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _number(value, label, lower, upper):
    if type(value) not in (int, float) or not lower <= value <= upper:
        raise ValueError(f"Invalid {label}")


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError("Use a color in #RRGGBB format")


def _check_reference(record):
    if not isinstance(record, dict):
        raise ValueError("Invalid reference appearance")
    try:
        frozen = reference.freeze(record)
        regions = frozen["regions"]
        if not isinstance(regions, dict) or not set(regions) <= set(reference.REGIONS):
            raise ValueError("Invalid reference regions")
        for region in regions:
            appearance = reference.region_appearance(frozen, region)
            grid = reference.plate_grid(appearance["plate"])
            if not np.all((0 <= grid) & (grid <= 1)):
                raise ValueError("Invalid reference plate coverage")
            shadow = appearance["shadow"]
            if not isinstance(shadow, dict) or set(shadow) != set(reference.SHADOW_KEYS):
                raise ValueError("Invalid reference shadow settings")
            for key, value in shadow.items():
                _number(value, key, 0, 1)
            grain = appearance["grain"]
            if grain is not None:
                _check_reference_grain(grain)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid frozen reference appearance") from error


def _check_reference_grain(grain):
    if grain["mode"] not in ("auto", "gaussian", "correlated", "poisson-gaussian", "off"):
        raise ValueError("Invalid reference grain mode")
    for key in ("intensity", "gain", "variance"):
        _number(grain[key], f"reference grain {key}", 0, _FLOAT32_MAX)
    _number(grain["correlation"], "reference grain correlation", 0, float(np.nextafter(1., 0.)))
    covariance = grain["covariance"]
    if not isinstance(covariance, list) or len(covariance) != 3:
        raise ValueError("Invalid reference grain covariance")
    for row in covariance:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Invalid reference grain covariance")
        for value in row:
            _number(value, "reference grain covariance", -_FLOAT32_MAX, _FLOAT32_MAX)
    if "calibration" in grain:
        calibration = grain["calibration"]
        if not isinstance(calibration, dict) or set(calibration) != {"sigma", "tones", "amplitudes"}:
            raise ValueError("Invalid reference grain calibration")
        _number(calibration["sigma"], "reference grain kernel radius", 0, 2.5)
        tones, amplitudes = calibration["tones"], calibration["amplitudes"]
        if (not isinstance(tones, list) or not isinstance(amplitudes, list)
                or not 1 <= len(tones) == len(amplitudes) <= 8):
            raise ValueError("Invalid reference grain tone curve")
        for tone, amplitude in zip(tones, amplitudes):
            _number(tone, "reference grain tone", 0, 1)
            _number(amplitude, "reference grain amplitude", .05, 8)
        if tones != sorted(tones):
            raise ValueError("Invalid reference grain tone order")


def _validate_settings(settings):
    if not isinstance(settings, dict) or not settings or not set(settings) <= SETTING_GROUPS.keys():
        raise ValueError("Invalid Light Work preset settings")
    if not all(isinstance(value, dict) for value in settings.values()):
        raise ValueError("Invalid Light Work preset settings")
    for key, value in settings.get("surface_settings", {}).items():
        if key not in CONTROLS:
            raise ValueError(f"Unknown surface setting {key}")
        if value is not None or key != "sweep_position":
            _number(value, CONTROLS[key][0].lower(), 0, 1)
    validate_frame_settings(settings.get("frame_settings", {}))
    background = settings.get("background_settings", {})
    mode = background.get("mode", "seamless")
    if mode not in tuple(MODES):
        raise ValueError("Unknown background mode")
    if mode == "reference":
        if set(background) != {"mode", "reference"}:
            raise ValueError("Invalid reference background settings")
        _check_reference(background.get("reference"))
    elif mode == "replacement":
        kind = background.get("kind")
        if kind == "solid":
            if set(background) != {"mode", "kind", "color"}:
                raise ValueError("Invalid solid background settings")
            _color(background.get("color"))
        elif kind in ("linear", "radial", "multipoint"):
            if set(background) != {"mode", "kind", "stops"}:
                raise ValueError("Invalid gradient settings")
            stops = background.get("stops")
            if not isinstance(stops, (list, tuple)):
                raise ValueError("Invalid gradient points")
            for stop in stops:
                if not isinstance(stop, (list, tuple)) or len(stop) != 3:
                    raise ValueError("Invalid gradient point")
                x, y, color = stop
                _number(x, "gradient position", 0, 1)
                _number(y, "gradient position", 0, 1)
                _color(color)
        else:
            raise ValueError("Choose a reusable replacement background for the preset")
        Replacement(background)
    elif set(background) - {"mode"}:
        raise ValueError("Invalid background settings")


def save(path, settings):
    path = Path(path)
    values = transferable(settings)
    if not values:
        raise ValueError("Select reusable settings for the preset")
    _validate_settings(values)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({"version": 1, "settings": values}, stream, indent=2, allow_nan=False)
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def load(path):
    with Path(path).open(encoding="utf-8") as stream:
        record = json.load(stream)
    if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
        raise ValueError("Unknown Light Work preset version")
    settings = record.get("settings")
    _validate_settings(settings)
    return transferable(settings)
