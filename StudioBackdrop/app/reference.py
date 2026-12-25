"""Self-contained background appearance records for the current batch."""

import base64
import hashlib
import json
from copy import deepcopy

import cv2 as cv
import numpy as np

GRID = 48
REGIONS = ("wall", "floor")
SHADOW_KEYS = (
    "shadow_density", "shadow_softness", "secondary_shadow", "shadow_color",
    "wall_shadow_removal",
)


def _digest(record):
    payload = {key: value for key, value in record.items() if key != "digest"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze(record):
    """Copy and verify a finished render's appearance without retaining file paths."""
    record = deepcopy(record)
    if record.get("version") not in (1, 2) or record.get("digest") != _digest(record):
        raise ValueError("Invalid frozen reference appearance")
    return record


def floor_geometry(floor, valid, method, corrected):
    floor_support = (floor > .85) & valid
    # The automatic fallback draws a guidance curve even when no bend is observed.
    has_floor = (method != "fallback" or corrected) and floor_support.mean() > .015
    bend = np.argmax(floor > .5, axis=0).astype("f")
    bend[~np.any(floor > .5, axis=0)] = len(floor) - 1
    if not has_floor:
        bend[:] = len(floor) - 1
    has_wall = np.mean((floor < .15) & valid) > .015 if has_floor else bool(valid.any())
    return bend / max(1, len(floor) - 1), {
        name for name, present in zip(REGIONS, (has_wall, has_floor)) if present
    }


def capture(plate, bend, appearances):
    """Store bounded linear-light plates in coordinates relative to each region."""
    height, width = plate.shape[:2]
    if max(height, width) > GRID:
        plate = cv.GaussianBlur(
            plate, (0, 0), sigmaX=max(.25, width / (2 * GRID)), sigmaY=max(.25, height / (2 * GRID)),
        )
    columns = np.linspace(0, width - 1, GRID, dtype="f")
    boundary = np.interp(columns, np.arange(width), bend).astype("f")
    levels = np.linspace(0, 1, GRID, dtype="f")[:, None]
    maps = {}
    for region in REGIONS:
        if region not in appearances:
            continue
        heights = levels * boundary if region == "wall" else boundary + levels * (1 - boundary)
        sampled = cv.remap(
            plate, np.broadcast_to(columns, (GRID, GRID)).copy(), heights * (height - 1),
            cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE,
        )
        grain, shadow = appearances[region]
        maps[region] = {
            "plate": base64.b64encode(sampled.clip(0, 1).astype("<f2").tobytes()).decode(),
            "grain": grain,
            "shadow": shadow,
        }
    record = {"version": 2, "regions": maps}
    return {**record, "digest": _digest(record)}


def region_appearance(record, region):
    appearance = record["regions"][region]
    if record["version"] == 1:
        return {"plate": appearance, "grain": record["grain"], "shadow": record["shadow"]}
    return appearance


def plate_grid(encoded):
    return np.frombuffer(base64.b64decode(encoded, validate=True), "<f2").reshape(
        GRID, GRID, 3,
    ).astype("f")
