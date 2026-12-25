# Light Work · Source and dependency notices

Light Work’s desktop app, Lightroom Classic plug-in, build scripts and tests are licensed under [GNU AGPL version 3 only](LICENSE) unless a file states other terms. The [Studio Backdrop engine](Code-Only-Method/studio-backdrop/) retains its [Apache License 2.0](Code-Only-Method/studio-backdrop/LICENSE). Preserve both licenses in copies of this tree.

## Separately supplied components

This source checkout includes neither model weights nor third-party runtime binaries. A built app can contain both. Keep the original licenses and any applicable attribution, modification and source notices with the exact components you redistribute.

- [Model files](MODEL-FILES.md) lists the model origins, versions and checksums. The [YOLO11n pose export](https://huggingface.co/unileon-robotics/YOLO11-ONNX) is identified as AGPL-3.0. The [BiRefNet portrait model](https://huggingface.co/ZhengPeng7/BiRefNet-portrait) uses the [MIT license](https://github.com/ZhengPeng7/BiRefNet/blob/main/LICENSE), copyright 2024 ZhengPeng.
- Google’s [MediaPipe hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) and [hair](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) records identify Apache-2.0. The [vision build](StudioBackdrop/packaging/vision.sh) modifies a staged copy of MediaPipe’s drawing utilities by deferring a plotting import. Include that change in the notice for the packaged SDK. Preserve its complete NOTICE, including the [MediaPipe Tasks privacy notice](https://pypi.org/project/mediapipe/#description) about on-device inputs and usage metrics. See [detector privacy](BUILDING.md#detector-privacy-during-testing).
- HEIC export and validation use the macOS ImageIO and CoreFoundation frameworks installed on the Mac. Light Work ships no copy of those frameworks. The build excludes pillow-heif, libheif, libde265, x265 and the Qt HEIF plug-in.
- Both environments use the [OpenCV 5.1.0.95 source distribution](https://pypi.org/project/opencv-contrib-python-headless/5.1.0.95/#files) with a [local build](StudioBackdrop/packaging/still_opencv.sh) for still images. It omits video I/O, FFmpeg and the HEIF plug-ins. Include the applicable OpenCV, libjpeg-turbo, libpng, libtiff, zlib, MLAS and other bundled notices from the reviewed build in any binary distribution. Preserve the modification record for this build.
- Review the licenses of the [Qt modules](https://www.qt.io/development/download-open-source), Python, OpenCV and each other packaged dependency. The [component manifest](StudioBackdrop/packaging/components.json) records current build requirements and unresolved decisions.

## Binary releases

This is a source notice. Binary distributions need their own complete notices and corresponding source. Provide the source that matches the specific build, including build instructions, scripts, local changes and any required third-party source. Check that the source, required notices and any installation information are accessible to recipients alongside the download. The current production build remains blocked pending these checks.
