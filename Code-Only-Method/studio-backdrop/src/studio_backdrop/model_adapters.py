"""Local, pinned ONNX adapters for the selection engine."""

from __future__ import annotations

import hashlib
import os
from collections import namedtuple
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np

from .utils import resize

Model = namedtuple("Model", "file sha256")
POSE = Model(
    "yolo11n-pose.onnx",
    "84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9",
)
PORTRAIT = Model(
    "birefnet-portrait.onnx",
    "1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99",
)
PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
}


def model_path(config, model):
    overrides = getattr(config, "_optional_model_paths", None)
    if overrides is not None:
        return overrides.get(model.file)
    return Path(config.model_path).resolve().with_name(model.file)


@lru_cache(maxsize=2)
def load_model(path, model, device):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != model.sha256:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
    provider = PROVIDERS[device]
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} unavailable")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(7, os.cpu_count() or 1) if device == "cpu" else 3
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=[provider])


def poses(rgb, config):
    """Return retained person boxes and COCO landmarks in source coordinates."""
    path = model_path(config, POSE)
    if path is None or not path.is_file():
        return None
    model = load_model(path, POSE, config.device)
    inp = model.get_inputs()[0]
    _, _, height, width = inp.shape
    if (height, width) != (480, 640):
        raise ValueError("Unexpected YOLO11 input size")
    h, w = rgb.shape[:2]
    scale = min(height / h, width / w)
    rh, rw = round(h * scale), round(w * scale)
    top, left = (height - rh) // 2, (width - rw) // 2
    padded = np.full((height, width, 3), 114 / 255, np.float32)
    padded[top : top + rh, left : left + rw] = resize(rgb, (rh, rw), cv.INTER_AREA)
    boxes = model.run(None, {inp.name: padded.transpose(2, 0, 1)[None]})[0][0].T
    if boxes.ndim != 2 or boxes.shape[1] != 56:
        raise ValueError("Unexpected YOLO11 pose predictions")
    boxes = boxes[np.isfinite(boxes).all(axis=1) & (boxes[:, 4] >= 0.25)]
    bounds = np.column_stack((boxes[:, :2] - boxes[:, 2:4] / 2, boxes[:, 2:4]))
    indices = cv.dnn.NMSBoxes(bounds.tolist(), boxes[:, 4].tolist(), 0.245, 0.48)
    output = []
    for i in np.asarray(indices, dtype=int).ravel():
        x, y, bw, bh = bounds[i]
        box = ((x - left) / scale, (y - top) / scale, bw / scale, bh / scale)
        joints = boxes[i, 5:].reshape(-1, 3).copy()
        joints[:, :2] = (joints[:, :2] - (left, top)) / scale
        output.append((box, joints))
    return output


def portrait(rgb, config):
    """Return a second segmentation prediction, using the upstream transform."""
    path = model_path(config, PORTRAIT)
    if path is None:
        raise ValueError("BiRefNet Portrait unavailable")
    model = load_model(path, PORTRAIT, config.device)
    inp = model.get_inputs()[0]
    normalized = (
        resize(rgb, (1024, 1024), cv.INTER_LINEAR)
        - np.array([0.485, 0.456, 0.406], dtype="f")
    ) / np.array([0.229, 0.224, 0.225], dtype="f")
    logits = model.run(None, {inp.name: normalized.transpose(2, 0, 1)[None]})[
        -1
    ].squeeze()
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("Invalid BiRefNet Portrait prediction")
    probability = 1 / (1 + np.exp(-np.clip(logits, -60, 60)))
    return resize(probability, rgb.shape[:2])


def recover_people(rgb, coarse, config, metrics, detect_crop):
    """Recheck person proposals which lack an independently predicted torso."""
    proposals = poses(rgb, config)
    if proposals is None:
        return coarse
    metrics["_poses"] = proposals
    metrics["pose_model_sha256"] = POSE.sha256
    metrics["person_proposals"] = len(proposals)
    metrics["pose_crop_retries"] = 0
    h, w = rgb.shape[:2]
    ch, cw = coarse.shape
    people = np.zeros((ch, cw), bool)
    for (x, y, bw, bh), joints in proposals:
        x_left = max(0, int((x - 0.08 * bw) * cw / w))
        x_right = min(cw, int((x + 1.08 * bw) * cw / w) + 1)
        y_top = max(0, int((y - 0.08 * bh) * ch / h))
        y_bottom = min(ch, int((y + 1.08 * bh) * ch / h) + 1)
        people[y_top:y_bottom, x_left:x_right] = True
        torso = joints[[5, 6, 11, 12]]
        torso = torso[torso[:, 2] > 0.45]
        if not len(torso):
            continue
        center = torso[:, :2].mean(axis=0)
        ix, iy = np.round(center * (cw / w, ch / h)).astype(int)
        inside = 0 <= ix < cw and 0 <= iy < ch
        if inside and coarse[iy, ix] > 0.48:
            continue
        margin = 0.12 * max(bw, bh)
        x0, x1 = max(0, int(x - margin)), min(w, int(x + bw + margin) + 1)
        y0, y1 = max(0, int(y - margin)), min(h, int(y + bh + margin) + 1)
        if min(x1 - x0, y1 - y0) < 32:
            continue
        metrics["pose_crop_retries"] += 1
        local = detect_crop(rgb[y0:y1, x0:x1])
        dx0, dx1 = round(x0 * cw / w), round(x1 * cw / w)
        dy0, dy1 = round(y0 * ch / h), round(y1 * ch / h)
        ww, hh = dx1 - dx0, dy1 - dy0
        if not inside or ww < 1 or hh < 1:
            continue
        local = resize(local, (hh, ww))
        if not (
            0 <= iy - dy0 < hh
            and 0 <= ix - dx0 < ww
            and local[iy - dy0, ix - dx0] > 0.55
        ):
            metrics.setdefault("warnings", []).append(
                "A detected person needs mask review."
            )
            continue
        _, labels = cv.connectedComponents((local > 0.18).astype("uint8"))
        proposal = labels[iy - dy0, ix - dx0]
        if proposal:
            region = coarse[dy0:dy1, dx0:dx1]
            np.maximum(region, local * (labels == proposal), out=region)
    if proposals:
        # Significant disconnected salient regions without a person proposal
        # can be a separate prop or a false selection. Let the user decide.
        _, labels, stats, _ = cv.connectedComponentsWithStats(
            (coarse > 0.45).astype("uint8")
        )
        has_person = np.unique(labels[people])
        suspect = stats[:, cv.CC_STAT_AREA] > 0.001 * coarse.size
        suspect[has_person] = False
        suspect[0] = False
        if suspect.any():
            metrics.setdefault("warnings", []).append(
                "A separate selected object needs prop review."
            )
    return coarse
