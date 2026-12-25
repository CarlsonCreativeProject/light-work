"""Only model operation: foreground confidence. No network or model downloader."""

import hashlib
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np


@lru_cache(maxsize=1)
def session(path, device):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    if not Path(path).is_file():
        raise FileNotFoundError(f"Provision U2Net at {path} or pass --foreground-mask")
    provider = {
        "cpu": "CPUExecutionProvider",
        "cuda": "CUDAExecutionProvider",
        "coreml": "CoreMLExecutionProvider",
    }[device]
    if provider not in ort.get_available_providers():
        raise ValueError(f"{provider} unavailable")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.log_severity_level = 3
    m = ort.InferenceSession(str(path), sess_options=opts, providers=[provider])
    with open(path, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if m.get_inputs()[0].shape != [1, 3, 320, 320]:
        raise ValueError("Expected rembg U2Net 320 ONNX model")
    return m, digest


def predict(proxy, c, metrics):
    m, digest = session(c.model_path, c.device)
    metrics.update(model_sha256=digest, providers=m.get_providers())
    x = cv.resize(proxy, (320, 320), interpolation=cv.INTER_AREA)
    x = (x / max(float(x.max()), 1e-6) - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    out = m.run(
        [m.get_outputs()[0].name],
        {m.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype("f")},
    )[0][0, 0]
    if not np.isfinite(out).all() or np.ptp(out) < 0.2:
        raise ValueError("Ambiguous foreground. Supply a matte.")
    return cv.resize(
        (out - out.min()) / np.ptp(out),
        proxy.shape[1::-1],
        interpolation=cv.INTER_CUBIC,
    ).clip(0, 1)
