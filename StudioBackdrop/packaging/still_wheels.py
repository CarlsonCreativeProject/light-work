"""Package one standalone cv2 extension for Light Work's separate Python environments."""

import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile, ZipInfo

VERSION = "5.1.0.95+lightwork.3"
TAG = "cp312-cp312-macosx_15_0_arm64"
EXTENSION = "cv2.cpython-312-darwin.so"
LICENSES = {
    "OpenCV-LICENSE": "LICENSE",
    "OpenCV-contrib-LICENSE": "../opencv_contrib/LICENSE",
    "MLAS-LICENSE": "3rdparty/mlas/LICENSE",
    "OpenCV-COPYRIGHT": "COPYRIGHT",
    "opencv-python-LICENSE": "../LICENSE.txt",
    "libpng-LICENSE": "3rdparty/libpng/LICENSE",
    "libtiff-LICENSE.md": "3rdparty/libtiff/LICENSE.md",
    "libjpeg-turbo-LICENSE.md": "3rdparty/libjpeg-turbo/LICENSE.md",
    "libjpeg-turbo-README.ijg": "3rdparty/libjpeg-turbo/README.ijg",
    "zlib-LICENSE": "3rdparty/zlib/LICENSE",
}


def write_wheel(output: Path, name: str, payload: dict[str, bytes]) -> None:
    stem = f"{name}-{VERSION}"
    info = f"{stem}.dist-info"
    metadata = [
        "Metadata-Version: 2.4",
        f"Name: {name}",
        f"Version: {VERSION}",
        "Summary: Modified minimal OpenCV still-image build for Light Work only",
        "Requires-Python: >=3.12,<3.13",
        "Requires-Dist: numpy>=2,<3",
        "License-Expression: Apache-2.0 AND MIT AND libpng-2.0 AND Zlib AND libtiff AND IJG AND BSD-3-Clause",
        *(f"License-File: {filename}" for filename in LICENSES),
        "",
        "Light Work builds the standalone cv2 extension from the OpenCV 5.1.0.95",
        "headless source distribution with photo, xphoto, ximgproc, dnn and their dependencies.",
        "The build includes TIFF, JPEG and PNG support. Both distribution names provide",
        "the same headless build without GUI, FFmpeg or video I/O.",
        "Install only one in each environment.",
        "",
    ]
    files = {
        EXTENSION: payload[EXTENSION],
        f"{info}/METADATA": "\n".join(metadata).encode(),
        f"{info}/WHEEL": (
            "Wheel-Version: 1.0\n"
            "Generator: Light Work still_wheels.py\n"
            "Root-Is-Purelib: false\n"
            f"Tag: {TAG}\n"
        ).encode(),
        **{f"{info}/licenses/{filename}": payload[filename] for filename in LICENSES},
    }
    record = io.StringIO()
    rows = csv.writer(record, lineterminator="\n")
    for path, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
        rows.writerow([path, f"sha256={digest.decode()}", len(data)])
    rows.writerow([f"{info}/RECORD", "", ""])
    files[f"{info}/RECORD"] = record.getvalue().encode()

    target = output / f"{stem}-{TAG}.whl"
    # Fixed timestamp and permissions keep the wheel independent of source file metadata.
    with ZipFile(target, "w") as wheel:
        for path, data in files.items():
            entry = ZipInfo(path, (1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            wheel.writestr(entry, data)
    print(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extension", type=Path)
    parser.add_argument("opencv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.extension.name != EXTENSION:
        parser.error(f"Expected {EXTENSION}")
    # Test the actual extension in isolation before it can become a build input.
    import subprocess
    import sys
    subprocess.run([sys.executable, "-I", "-c", """
from pathlib import Path
import sys
sys.path.insert(0, str(Path(sys.argv[1]).resolve().parent))
import cv2
if Path(cv2.__file__).resolve() != Path(sys.argv[1]).resolve() or hasattr(cv2, "VideoCapture"):
    raise SystemExit("Expected the local still-image extension.")
if b"/Users/" in Path(cv2.__file__).read_bytes():
    raise SystemExit("OpenCV carries a local user path.")
import numpy as np
for ext in (".tif", ".png", ".jpg"):
    samples = np.arange(256, dtype=np.uint16).reshape(16, 16) * 257
    if ext == ".jpg":
        samples = samples.astype(np.uint8)
    ok, encoded = cv2.imencode(ext, samples)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if not ok or decoded is None or decoded.shape != samples.shape or decoded.dtype != samples.dtype:
        raise SystemExit("OpenCV image codec unavailable: " + ext)
    if ext != ".jpg" and not np.array_equal(decoded, samples):
        raise SystemExit("Inexact OpenCV mask round trip.")
for symbol in (cv2.ximgproc.guidedFilter, cv2.xphoto.inpaint, cv2.inpaint,
               cv2.dnn.NMSBoxes, cv2.imencode, cv2.imdecode):
    if not callable(symbol):
        raise SystemExit("Incomplete OpenCV photo build.")
""", str(args.extension)], check=True)
    payload = {EXTENSION: args.extension.read_bytes()}
    for filename, source in LICENSES.items():
        payload[filename] = (args.opencv / source).read_bytes()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("opencv_contrib_python_headless", "opencv_contrib_python"):
        write_wheel(args.output, name, payload)


if __name__ == "__main__":
    main()
