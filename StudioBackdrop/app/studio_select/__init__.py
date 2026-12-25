"""Studio Select v0.2 (study v011). Only the render worker imports Metal."""
import atexit
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np
from studio_backdrop import vision_bridge

from .. import models
from . import finish, locate
from .refine import refine

NAME = "Studio Select v0.2"
VERSION = (NAME, "v011", "MLX/Metal", "fp16/fp32", "fine", "overlap")
PORTRAIT = "birefnet-portrait.onnx"
POSE = "yolo11n-pose.onnx"
_VISION_POLICY = """(version 1)
(allow default)
(deny network*)
(deny mach-lookup (global-name "com.apple.nsurlsessiond"))
(deny mach-lookup (global-name "com.apple.nsurlsessiond.privileged"))
"""
_lock = threading.Lock()
_worker = None


def assets(root, manifest):
    hashes = {}
    for key in ("portrait", "pose", "vision"):
        pack = manifest["packs"][key]
        for item in pack["releases"][pack["default"]]:
            name = models._filename(item["filename"])
            if not models._verified(root / name, item):
                raise ValueError(f"{NAME} requires a verified {name}. Restore the private model files.")
            hashes[name] = item["sha256"]
    if set(hashes) != {PORTRAIT, POSE, *vision_bridge.FILES}:
        raise ValueError(f"{NAME} model inventory is incomplete.")
    return hashes


def resources():
    if getattr(sys, "frozen", False):
        from ..preflight import frozen_installation
        install = frozen_installation()
        return install / "models", (install / "LightworkVision/LightworkVision",)
    import studio_backdrop
    engine = Path(studio_backdrop.__file__).resolve().parents[2]
    root = Path(os.environ.get("STUDIO_MODEL_DIR", engine / "models")).resolve()
    python = Path(os.environ.get("STUDIO_VISION_PYTHON", engine / ".venv-vision/bin/python"))
    return root, (python, "-I", Path(vision_bridge.__file__).resolve())


def identity():
    root, command = resources()
    hashes = assets(root, models.load_components())
    for item in command:
        if isinstance(item, Path):
            try:
                stat = item.stat()
                hashes[item.name] = models._digest(item, stat.st_size, stat.st_mtime_ns,
                                                   stat.st_ctime_ns, stat.st_ino)
            except OSError as error:
                raise ValueError(f"{NAME} detector unavailable. Restore {item.name}.") from error
    return VERSION, tuple(sorted(hashes.items()))


class Detector(vision_bridge._Worker):
    def __init__(self, root, command, cache):
        self.lock = threading.Lock()
        # Keep the launcher out of resources() so identity() hashes only the helper.
        restricted = sys.platform == "darwin" and getattr(sys, "frozen", False)
        if restricted:
            command = ("/usr/bin/sandbox-exec", "-p", _VISION_POLICY, *command)
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                [*command, root], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                env={**os.environ, "MPLCONFIGDIR": str(cache / "mpl"), "MPLBACKEND": "Agg",
                     "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                     "PYINSTALLER_RESET_ENVIRONMENT": "1"},
            )
            self.version = json.loads(self.proc.stdout.readline())
            if not isinstance(self.version, str) or not self.version:
                raise ValueError("Invalid detector version.")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            if self.proc is not None:
                self.close()
            if restricted:
                raise RuntimeError(
                    "Studio Select could not start the detector with network access blocked."
                ) from error
            raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()


def cache_locations():
    override = os.environ.get("STUDIO_SELECT_CACHE")
    if override is not None:
        return Path(override) / "v011", None
    home = Path.home()
    mac_cache = home / "Library" / "Caches"
    legacy = mac_cache / "StudioBackdrop" / "v011"
    if sys.platform == "darwin":
        root = mac_cache / "Lightwork"
    elif sys.platform == "win32":
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData" / "Local"))
        root = local / "Lightwork" / "Cache"
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")) / "lightwork"
    return root / "v011", legacy


def network(path, cache, digest, *, legacy_cache=None):
    import onnxruntime as ort
    from .metal_graph import Network

    ort.disable_telemetry_events()
    folded = cache / f"{digest}-{ort.__version__}.onnx"
    if not folded.is_file():
        if legacy_cache is not None:
            legacy_folded = legacy_cache / folded.name
            if legacy_folded.is_file():
                return Network(str(legacy_folded))
        with TemporaryDirectory(dir=cache) as temp:
            target = Path(temp) / "portrait.onnx"
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.optimized_model_filepath = str(target)
            ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            target.replace(folded)
    return Network(str(folded))


def predict(net, rgb):
    x = cv.resize(rgb.astype("f") / 255, (1024, 1024))
    z = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
    logits = net(z.transpose(2, 0, 1)[None])
    if not np.isfinite(logits).all():
        raise ValueError("Invalid prediction")
    return 1 / (1 + np.exp(-logits.clip(-60, 60)))


class Selector:
    def __init__(self, key):
        self.key = key
        self.root, self.command = resources()
        self.cache, legacy_cache = cache_locations()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.detector = None
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studio-hands")

        self.startup = self.executor.submit(Detector, self.root, self.command, self.cache)
        try:
            self.net = network(self.root / PORTRAIT, self.cache, dict(key[1])[PORTRAIT], legacy_cache=legacy_cache)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        if self.startup is not None and not self.startup.cancelled() and not self.startup.exception():
            self.startup.result().close()
        if self.detector is not None:
            self.detector.close()

    def detect(self, rgb):
        start = perf_counter()
        if self.startup is not None:
            startup, self.startup = self.startup, None
            self.detector = startup.result()
        if self.detector is None:
            self.detector = Detector(self.root, self.command, self.cache)
        points = locate.locate(rgb, self.root / POSE, self.detector)
        return points, perf_counter() - start

    def select(self, rgb, stats, metrics):
        start = perf_counter()
        pending = self.executor.submit(self.detect, rgb)
        prior = predict(self.net, rgb)
        mid = perf_counter()
        alpha = refine(rgb, cv.resize(prior, rgb.shape[1::-1]))
        if not np.isfinite(alpha).all():
            raise ValueError("Invalid full-size matte")
        mask = np.rint(alpha * 65535).astype(np.uint16)
        end = perf_counter()
        stats.update(predict=mid-start, refine=end-mid)
        try:
            centers, elapsed = pending.result()
            stats.update(locate=elapsed, locate_wait=perf_counter()-end)
            mask, hands = finish.process(rgb, mask, centers, fine=True)
            stats.update(polish=hands["polish"], finish=hands["finish"])
            metrics["hand_landmark_centers"] = hands["centers"]
            metrics["mediapipe"] = {"version": self.detector.version, "models": vision_bridge.FILES}
        except Exception as error:
            if self.detector is not None:
                self.detector.close()
                self.detector = None
            metrics["mediapipe"] = {"error": str(error)}
            metrics["warnings"].append(f"{NAME} hand refinement incomplete. Review hands and arms. {error}")
            stats["incomplete"] = True
        stats["total"] = perf_counter() - start
        return mask


def close():
    global _worker
    with _lock:
        if _worker is not None:
            _worker.close()
            _worker = None


atexit.register(close)


def prime():
    """Overlap verified model loading with Lightroom's first TIFF export."""
    global _worker
    with _lock:
        if _worker is None:
            _worker = Selector(identity())


def infer(proxy, key, metrics):
    global _worker
    if (proxy.ndim != 3 or proxy.shape[2] != 3 or min(proxy.shape[:2]) < 32
            or not np.isfinite(proxy).all()):
        raise ValueError(f"{NAME} requires finite RGB input at least 32 pixels on each side.")
    rgb = np.ascontiguousarray(np.rint(np.clip(proxy, 0, 1) * 255), dtype=np.uint8)
    hashes = dict(key[1])
    stats = {"provider": NAME, "backend": VERSION[2], "cache_hit": False}
    with _lock:
        start = perf_counter()
        stats["warm"] = _worker is not None and _worker.key == key
        try:
            if not stats["warm"]:
                if _worker is not None:
                    _worker.close()
                    _worker = None
                _worker = Selector(key)
            stats["setup"] = perf_counter() - start
            mask = _worker.select(rgb, stats, metrics)
        except Exception as error:
            cause = error
            while cause.__cause__ is not None:
                cause = cause.__cause__
            raise RuntimeError(f"{NAME} failed. {cause}") from error
    if (not isinstance(mask, np.ndarray) or mask.shape != rgb.shape[:2]
            or mask.dtype != np.uint16 or (mask.max() > 0 and mask.min() == mask.max())):
        raise ValueError(f"{NAME} returned an invalid or empty subject mask.")
    if not mask.any():
        # Outdoor and object photos may contain no detectable portrait.
        stats.update(no_subject=True, incomplete=True)
        metrics.setdefault("warnings", []).append(
            "No subject detected. Use Remove without protection or paint a subject mask first."
        )
    metrics.update(studio_select=stats, portrait_model_sha256=hashes[PORTRAIT],
                   pose_model_sha256=hashes[POSE], providers=[VERSION[2]])
    return mask.astype(np.float32) / 65535.0
