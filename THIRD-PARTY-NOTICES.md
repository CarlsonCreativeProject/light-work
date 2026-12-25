# Light Work · Source and dependency notices

Light Work’s desktop app, Lightroom Classic plug-in, build scripts and tests are licensed under [GNU AGPL version 3 only](LICENSE) unless a file states other terms. The [Studio Backdrop engine](Code-Only-Method/studio-backdrop/) retains its [Apache License 2.0](Code-Only-Method/studio-backdrop/LICENSE). Preserve both licenses in copies of this tree.

## Separately supplied components

The source archive excludes model weights and third-party runtime binaries. The disk image includes both. Keep the original licenses, credits, modification records and corresponding source with the exact components you redistribute.

- [Model files](MODEL-FILES.md) lists the model origins, versions and checksums. The [YOLO11n pose export](https://huggingface.co/unileon-robotics/YOLO11-ONNX) is identified as AGPL-3.0. The [BiRefNet portrait model](https://huggingface.co/ZhengPeng7/BiRefNet-portrait) uses the [MIT license](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE), copyright 2024 ZhengPeng.
- Google’s [MediaPipe hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) and [hair](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) records identify Apache-2.0. The [vision build](StudioBackdrop/packaging/vision.sh) modifies a staged copy of MediaPipe’s drawing utilities by deferring a plotting import. Include that change in the notice for the packaged SDK. Preserve its complete NOTICE, including the [MediaPipe Tasks privacy notice](https://pypi.org/project/mediapipe/#description) about on-device inputs and usage metrics. See [detector privacy](BUILDING.md#detector-privacy-during-testing).
- HEIC export and validation use the macOS ImageIO and CoreFoundation frameworks installed on the Mac. Light Work ships no copy of those frameworks. The build excludes pillow-heif, libheif, libde265, x265 and the Qt HEIF plug-in.
- Both environments use the [OpenCV 5.1.0.95 source distribution](https://pypi.org/project/opencv-contrib-python-headless/5.1.0.95/#files) with a [local build](StudioBackdrop/packaging/still_opencv.sh) for still images. It omits video I/O, FFmpeg and the HEIF plug-ins. Include the applicable OpenCV, libjpeg-turbo, libpng, libtiff, zlib, MLAS and other bundled notices from the reviewed build in any binary distribution. Preserve the modification record for this build.
- The [component manifest](StudioBackdrop/packaging/components.json) records the exact build inputs, redistribution decisions and notice hashes. [Model files](MODEL-FILES.md#terms-and-provenance) documents the grants and remaining uncertainties for U²-Net, Big-LaMa and YOLO11n-pose.

## Binary releases

For the 0.1.0 build 38 beta, obtain the three [matching source archives](README.md#matching-source-and-downloads) alongside the disk image at no additional charge. The `Notices` folder beside the installed app contains the pinned credits, licenses and change records. The app’s `Contents/Resources/Licenses` directory contains both project licenses and this notice.

- `Light-Work-0.1.0-source.tar.gz` supplies the desktop app, Lightroom plug-in, engine and scripts used to build and install the app.
- `Light-Work-0.1.0-YOLO11n-pose-source.zip` contains the original checkpoint, Ultralytics source archives, architecture and settings, credits, license and conversion instructions. See `YOLO-source/Architecture.md` and `YOLO-source/Export.md` in the extracted archive.
- `Light-Work-0.1.0-runtime-sources.tar.gz` contains `Runtime/Sources` and `Runtime/Notices` for Qt, PySide6, Shiboken6 and image libraries. `ExtraSources` includes OpenCV, certifi, ml_dtypes, setuptools and PyInstaller. `Artifacts` contains the pinned notices, engine source inventory and two still-image OpenCV wheels. See [building from release archives](BUILDING.md#build-from-release-archives) for restoring the remaining inputs.

## Qt and library replacement

Light Work uses Qt Base, Qt SVG, Qt Image Formats, PySide6 Essentials and Shiboken6 version 6.12.1 under the GNU Lesser General Public License version 3. See `Runtime/Notices/qtbase-LGPL-3.0-only.txt` and `Runtime/Notices/qtbase-GPL-3.0-only.txt` in the runtime source archive for the full terms. You may modify the libraries, use compatible replacements and reverse engineer the combined work to debug your modifications.

Extract the runtime source archive and read `Runtime/Replacement.md` for the Qt SVG example, including the library path, linking changes, local signing and checks. Work on a separate copy of the complete installation. The example was tested with the upstream binary in a build 36 rehearsal. Independent compilation and the production signing configuration require separate verification.
