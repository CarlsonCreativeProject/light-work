#!/usr/bin/env bash
# Freeze the isolated detector using its own MediaPipe and OpenCV runtime.
set -euo pipefail
output="$1"
engine="$PWD/Code-Only-Method/studio-backdrop"
if [[ "${STUDIO_BUILD_MODE:-release}" == release ]]; then
    python="$output/vision/bin/python"
    if [[ $# != 2 || "$2" != "$python" || "$output" != "$STUDIO_RELEASE_ROOT" ]]; then
        echo "Release blocked. Expected the provisioned detector interpreter." >&2
        exit 1
    fi
    vision="$output/vision/lib/python3.12/site-packages"
    "$python" -I -B -c 'import pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
if pathlib.Path(sys.prefix).resolve() != root / "vision" or pathlib.Path(sys.base_prefix).resolve() != root / "runtime":
    raise SystemExit("Release blocked. Unexpected detector Python environment.")' "$output"
else
    python="StudioBackdrop/.venv/bin/python"
    vision="$engine/.venv-vision/lib/python3.12/site-packages"
fi
export PYINSTALLER_CONFIG_DIR="$output/cache"
export MPLCONFIGDIR="$output/mpl"
# MediaPipe imports drawing_utils at startup. Only its 3D plotting function
# needs pyplot. Defer that import in the staged build copy so the detector
# does not scan system fonts or create a disposable Matplotlib cache.
stage="$(mktemp -d "$output/vision-stage.XXXXXX")"
cp -R "$vision/mediapipe" "$stage/"
"$python" - "$stage" <<'PYTHON'
from pathlib import Path
import sys
path = Path(sys.argv[1]) / "mediapipe/tasks/python/vision/drawing_utils.py"
source = path.read_text()
line = "import matplotlib.pyplot as plt"
if source.count(line) != 1 or source.count("  plt.figure(") != 1:
    raise SystemExit("Review the changed MediaPipe plotting imports before freezing.")
path.write_text(source.replace(line, "").replace("  plt.figure(", "  " + line + "\n  plt.figure("))
PYTHON
PYTHONPATH="$stage:$vision" "$python" -m PyInstaller --noconfirm \
    --name LightworkVision --onedir --console --specpath "$output" \
    --distpath "$output/install" --workpath "$output/build" \
    --add-binary "$stage/mediapipe/tasks/c/libmediapipe.dylib:mediapipe/tasks/c" \
    --exclude-module matplotlib --exclude-module PySide6 --exclude-module tkinter --exclude-module pytest \
    --exclude-module sounddevice --exclude-module IPython \
    --exclude-module pillow_heif --exclude-module pyheif --exclude-module pyheif_pillow_opener \
    --exclude-module heif --exclude-module libheif \
    "$engine/src/studio_backdrop/vision_bridge.py"
