#!/usr/bin/env bash
# Offline build for the two isolated Light Work macOS environments.
set -euo pipefail
if [[ $# != 3 || "$(uname -sm)" != "Darwin arm64" ]]; then
    echo "Usage on Apple Silicon: bash still_opencv.sh PYTHON SDIST NEW_DIRECTORY" >&2
    exit 1
fi
script="$(cd "$(dirname "$0")" && pwd)"
python="$1"
archive="$2"
work="$3"
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1
mkdir "$work"
work="$(cd "$work" && pwd)"
"$python" -I - "$archive" "$work" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys, tarfile
import numpy
if sys.version_info[:2] != (3, 12) or numpy.__version__ != '2.5.5':
    raise SystemExit('Use CPython 3.12 with NumPy 2.5.5.')
archive = Path(sys.argv[1])
if sha256(archive.read_bytes()).hexdigest() != '5044818ec42c92175611f04c789927e6d99eab2d3fccbd413aae3f7747b5eb42':
    raise SystemExit('Unexpected OpenCV source archive.')
with tarfile.open(archive) as package:
    package.extractall(sys.argv[2], filter='data')
PY
opencv="$work/opencv_contrib_python_headless-5.1.0.95/opencv"
build="$work/build"
# Strip local source paths from compiled diagnostics.
prefix_map="-ffile-prefix-map=\"$work\"=opencv-build"
cmake -S "$opencv" -B "$build" -G Ninja \
    -DCMAKE_C_FLAGS="$prefix_map" -DCMAKE_CXX_FLAGS="$prefix_map" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DCMAKE_INSTALL_PREFIX="$work/install" -DBUILD_SHARED_LIBS=OFF -DBUILD_LIST=core,imgproc,imgcodecs,photo,xphoto,ximgproc,dnn,python3 \
    -DOPENCV_EXTRA_MODULES_PATH="$opencv/../opencv_contrib/modules" -DWITH_FLATBUFFERS=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
    -DWITH_FFMPEG=OFF -DWITH_AVFOUNDATION=OFF -DWITH_GSTREAMER=OFF -DBUILD_opencv_videoio=OFF \
    -DWITH_HARFBUZZ=OFF -DWITH_KLEIDICV=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_OPENCL=OFF -DWITH_PROTOBUF=OFF \
    -DWITH_OPENEXR=OFF -DWITH_JASPER=OFF -DWITH_OPENJPEG=OFF -DWITH_JPEG=ON -DBUILD_JPEG=ON -DWITH_TIFF=ON -DBUILD_TIFF=ON \
    -DWITH_WEBP=OFF -DWITH_AVIF=OFF -DWITH_PNG=ON -DBUILD_PNG=ON -DBUILD_ZLIB=ON \
    -DOPENCV_SKIP_PYTHON_LOADER=ON -DPYTHON3_EXECUTABLE="$python" -DPYTHON_DEFAULT_EXECUTABLE="$python" \
    -DPYTHON3_INCLUDE_DIR="$("$python" -I -c 'import sysconfig; print(sysconfig.get_path("include"))')" \
    -DPYTHON3_LIBRARY="$("$python" -I -c 'import sys; print(sys.base_prefix + "/lib/libpython3.12.dylib")')" \
    -DPYTHON3_NUMPY_INCLUDE_DIRS="$("$python" -I -c 'import numpy; print(numpy.get_include())')"
# Keep source and interpreter paths out of cv2.getBuildInformation().
"$python" -I - "$build/modules/core/version_string.inc" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
lines = path.read_text().splitlines(keepends=True)
keys = ('Location (extra)', 'CMake build tool', 'Interpreter', 'Libraries', 'numpy', 'Python (for build)',
        'Install to', 'C++ compiler', 'C++ flags (Release)', 'C++ flags (Debug)', 'C flags (Release)', 'C flags (Debug)')
for i, line in enumerate(lines):
    key = line.lstrip('" ').partition(':')[0]
    if key in keys:
        lines[i] = line.partition(':')[0] + ': local build' + chr(92) + 'n"' + chr(10)
path.write_text(''.join(lines))
# This build has no OpenCV sample data or development data search directories.
config = path.parents[2] / 'opencv_data_config.hpp'
text = config.read_text()
for folder in ('build', 'install'):
    text = text.replace(str(config.parent.parent / folder), '/usr/share/light-work/opencv/' + folder)
config.write_text(text)
PY
cmake --build "$build" --target opencv_python3 --parallel "${JOBS:-8}"
"$python" -I "$script/still_wheels.py" "$build"/lib/python3/cv2*.so "$opencv" "$work/wheels"
