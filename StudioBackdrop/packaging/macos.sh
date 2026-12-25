#!/usr/bin/env bash
set -euo pipefail

studio="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project="$(dirname "$studio")"
output="${1:-$project/.superpowers/verification/3.5/macos}"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "Build the macOS package on Apple Silicon." >&2
    exit 1
fi
cd "$project"
mode="${STUDIO_BUILD_MODE:-release}"
if [[ "$mode" == rehearsal ]]; then
    if [[ $# != 1 || "$output" != /* ]]; then
        echo "Provide a fresh absolute rehearsal output path." >&2
        exit 1
    fi
    mkdir -m 700 "$output"
    printf '%s\n' 'INTERNAL REHEARSAL — NOT FOR DISTRIBUTION' > "$output/NOT FOR DISTRIBUTION.txt"
    unset PYTHONHOME PYTHONPATH STUDIO_DEVELOPER_MODEL_DIR STUDIO_MODEL_DIR STUDIO_VISION_PYTHON
    export PYTHONNOUSERSITE=1
    export PYTHONPATH="$project/Code-Only-Method/studio-backdrop/src"
    export PYTHONPYCACHEPREFIX="$output/pycache"
elif [[ "$mode" == release ]]; then
    # Bootstrap only the standard-library verifier. The freezer and helper
    # must come from the two freshly provisioned environments.
    if [[ $# != 1 || "$output" != /* || "${STUDIO_RELEASE_ARTIFACTS:-}" != /* ||
          "${STUDIO_RELEASE_BOOTSTRAP:-}" != /* ]]; then
        echo "Release blocked. Supply absolute paths for the bootstrap Python, artifacts and fresh output." >&2
        exit 1
    fi
    exec /usr/bin/env -i PATH=/usr/bin:/bin "$STUDIO_RELEASE_BOOTSTRAP" -I -B -S \
        "$studio/packaging/release_inputs.py" --build "$STUDIO_RELEASE_ARTIFACTS" "$output"
elif [[ "$mode" != private-developer ]]; then
    echo "Unknown Light Work build mode." >&2
    exit 1
fi
export PYINSTALLER_CONFIG_DIR="$output/cache"
"$studio/.venv/bin/python" -m PyInstaller --noconfirm \
    --distpath "$output/install" --workpath "$output/build" "$studio/packaging/desktop.spec"
if [[ "$mode" == rehearsal ]]; then
    mkdir "$output/install/Lightwork.lrplugin"
    for name in Info Import Render Resume SessionHost Start; do
        cp "$studio/Lightwork.lrplugin/$name.lua" "$output/install/Lightwork.lrplugin/"
    done
else
    ditto "$studio/Lightwork.lrplugin" "$output/install/Lightwork.lrplugin"
fi

if [[ "$mode" == private-developer || "$mode" == rehearsal ]]; then
    bash "$studio/packaging/vision.sh" "$output"
    "$studio/.venv/bin/python" -I -B -S "$studio/packaging/check_codecs.py" "$output/install"
    mkdir -p "$output/install/models"
    for file in birefnet-portrait.onnx yolo11n-pose.onnx hand_landmarker.task hair_segmenter.tflite; do
        source_model="$project/Code-Only-Method/studio-backdrop/models/$file"
        if ! cmp -s "$source_model" "$output/install/models/$file"; then
            cp "$source_model" "$output/install/models/$file.new"
            mv -f "$output/install/models/$file.new" "$output/install/models/$file"
        fi
    done
    if [[ "$mode" == private-developer ]]; then
        printf '%s\n' "$project/Code-Only-Method/studio-backdrop/models" > "$output/install/private-model-directory.txt"
    fi
    "$output/install/Light Work.app/Contents/MacOS/Lightwork" --preflight
    if [[ "$mode" == rehearsal ]]; then
        "$studio/.venv/bin/python" -B -m StudioBackdrop.packaging.verify_install \
            "$output/install" "$output/fingerprint.json"
    fi
fi
