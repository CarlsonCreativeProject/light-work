"""Local MediaPipe Tasks helper. Keep its OpenCV build out of the main runtime."""

import atexit
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

FILES = {
    "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "hair_segmenter.tflite": "2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84",
}


def verified(directory):
    for name, digest in FILES.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def serve(directory):
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    import mediapipe as mp

    verified(directory)
    v = mp.tasks.vision

    def base(name):
        return mp.tasks.BaseOptions(
            model_asset_buffer=(directory / name).read_bytes(),
            delegate=mp.tasks.BaseOptions.Delegate.CPU,
        )

    def send(obj):
        out.write(json.dumps(obj).encode() + b"\n")

    with (
        v.HandLandmarker.create_from_options(
            v.HandLandmarkerOptions(
                base_options=base("hand_landmarker.task"),
                num_hands=6,
                min_hand_detection_confidence=0.3,
            )
        ) as hands,
        v.ImageSegmenter.create_from_options(
            v.ImageSegmenterOptions(
                base_options=base("hair_segmenter.tflite"), output_confidence_masks=True
            )
        ) as hair,
    ):
        send(mp.__version__)
        out.flush()
        inp = sys.stdin.buffer
        while line := inp.readline():
            task, h, w = json.loads(line)
            rgb = np.frombuffer(inp.read(h * w * 3), np.uint8).reshape(h, w, 3)
            im = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            if task == "hands":
                send(
                    [
                        [[p.x * w, p.y * h] for p in hand]
                        for hand in hands.detect(im).hand_landmarks
                    ]
                )
            else:
                result = hair.segment(im)
                m = result.confidence_masks[-1].numpy_view().astype("<f4").reshape(h, w)
                send(m.size)
                out.write(m.tobytes())
            out.flush()


class _Worker:
    def __init__(self, directory):
        verified(directory)
        env = Path(__file__).resolve().parents[2] / ".venv-vision"
        exe = os.environ.get("STUDIO_VISION_PYTHON") or env / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        self.lock = threading.Lock()
        self.temp = tempfile.TemporaryDirectory()
        self.proc = subprocess.Popen(
            [str(exe), "-I", str(Path(__file__).resolve()), str(directory)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={
                **os.environ,
                "MPLCONFIGDIR": self.temp.name,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )
        atexit.register(self.close)
        self.version = json.loads(self.proc.stdout.readline())

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.temp.cleanup()

    def request(self, task, rgb):
        h, w = rgb.shape[:2]
        with self.lock:
            self.proc.stdin.write(json.dumps([task, h, w]).encode() + b"\n")
            self.proc.stdin.write(
                np.rint(rgb.clip(0, 1) * 255).astype(np.uint8).tobytes()
            )
            self.proc.stdin.flush()
            value = json.loads(self.proc.stdout.readline())
            if task == "hands":
                return [np.array(hand, "f") for hand in value]
            if value != h * w:
                raise ValueError("Unexpected hair dimensions")
            m = np.frombuffer(self.proc.stdout.read(value * 4), "<f4").reshape(h, w)
            if not np.isfinite(m).all():
                raise ValueError("Invalid hair output")
            return m.clip(0, 1)


@lru_cache(maxsize=1)
def _worker(directory):
    return _Worker(directory)


class Vision:
    def __init__(self, c, metrics):
        self.metrics = metrics
        self.dir = getattr(c, "_vision_model_dir", Path(c.model_path).resolve().parent)
        self.stats = metrics["mediapipe"] = {"hands": 0, "hair": 0, "located": 0}

    def call(self, task, rgb):
        if not self.stats.get("error"):
            try:
                if self.dir is None:
                    raise ValueError("Local MediaPipe weights are unavailable")
                server = _worker(self.dir)
                self.stats.update(version=server.version, models=FILES)
                result = server.request(task, rgb)
                self.stats[task] += 1
                if task == "hands":
                    self.stats["located"] += len(result)
                return result
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                self.stats["error"] = str(e)
                self.metrics.setdefault("warnings", []).append(
                    "MediaPipe unavailable. Check hand and hair edges."
                )
        return [] if task == "hands" else None

    def hand_points(self, rgb):
        return self.call("hands", rgb)

    def hair_confidence(self, rgb):
        return self.call("hair", rgb)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
