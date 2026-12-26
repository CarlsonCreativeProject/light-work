# Build Light Work 0.1.2

Use a fresh checkout on Apple silicon with macOS 27.0 or later and native arm64 CPython 3.12.16. The build host runs macOS 27.2.1. Light Work requires an Apple silicon Mac with an M-series chip, macOS 15 Sequoia or newer and a compatible version of Adobe Lightroom Classic. Intel Macs, Windows and the cloud version of Lightroom are unsupported. Use the exact MLX and Metal wheels in the release manifest. A newer host can select variants that require a newer OS even at the same MLX version. Run commands in the same shell from the directory containing `StudioBackdrop` and `Code-Only-Method`. The source tree includes the Lightroom plug-in, desktop, engine, tests and packaging code. Bring your own Python, dependencies, model files and test photos.

**Scope.** The first five sections cover development and internal rehearsals. For the 0.1.2 release, follow [Build from release archives](#build-from-release-archives) instead. The Light Work source is AGPL-3.0-only. The [engine](Code-Only-Method/studio-backdrop/LICENSE) retains Apache-2.0. Dependencies, models and artwork keep their respective terms.

## 1. Prepare local dependencies

Use a separate wheel directory outside the checkout. The desktop and detector require different OpenCV distributions. Keep their environments separate. The commands below use a local wheel directory, including dependencies of the listed packages. For a connected setup, the following **optional download step** obtains Python wheels from your configured package index. Review your index and package sources first. No models are downloaded.

```sh
engine="$PWD/Code-Only-Method/studio-backdrop"
wheels="$(mktemp -d)"
python3.12 -c 'import platform, sys; assert platform.machine() == "arm64" and sys.version_info[:3] == (3, 12, 16)'
sed '/^-e /d; /^opencv-contrib-python-headless==/d' StudioBackdrop/requirements-desktop.txt > "$wheels/desktop.txt"
python3.12 -m pip download --only-binary=:all: -d "$wheels" \
  -r "$wheels/desktop.txt" 'setuptools==84.2.1' wheel \
  'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.11'
python3.12 -m pip download --only-binary=:all: -d "$wheels" \
  -r "$engine/requirements-vision.txt" 'numpy==2.5.5'
python3.12 -m pip download --only-binary=:all: -d "$wheels" 'cmake==3.31.10' 'ninja==1.13.0'
curl --fail --location --output "$wheels/opencv.tar.gz" \
  https://files.pythonhosted.org/packages/76/f7/52d9f0730e1e067461e6e91926d666b57ec8659ff530bf9e8a0bce309109/opencv_contrib_python_headless-5.1.0.95.tar.gz
```

Alternatively, set `engine` as above and point `wheels` at a trusted, populated local directory. The development wheel collection is not a reviewed release lock. If a pinned version is unavailable for this platform, stop and resolve the dependency before continuing.

## 2. Build still-image OpenCV and install offline

Use the Apple command line developer tools. The [build script](StudioBackdrop/packaging/still_opencv.sh) checks the source digest, compiles the OpenCV modules needed for masks, subject detection, inpainting, contours, TIFF masks, JPEG and PNGs and [packages](StudioBackdrop/packaging/still_wheels.py) the same extension under the two distribution names expected by the engine and MediaPipe. The local version suffix identifies this restricted build. These wheels are for Light Work only. They omit video I/O, FFmpeg, unused contrib modules and GUI tools. The installer check rejects the FFmpeg libraries bundled with stock wheels. Pillow, imagecodecs and tifffile continue to handle the other delivery formats. AVIF uses AV1.

```sh
cvwork="$(mktemp -d)"
python3.12 -m venv "$cvwork/tools"
"$cvwork/tools/bin/python" -m pip install --no-index --find-links "$wheels" \
  'numpy==2.5.5' 'cmake==3.31.10' 'ninja==1.13.0'
PATH="$cvwork/tools/bin:$PATH" bash StudioBackdrop/packaging/still_opencv.sh \
  "$cvwork/tools/bin/python" "$wheels/opencv.tar.gz" "$cvwork/build"
cp "$cvwork/build/wheels/"*.whl "$wheels/"
```

Use fresh environments. The desktop requirements install the engine in editable mode. Installing it from the checkout keeps its default model paths valid. The detector environment contains MediaPipe and non-headless OpenCV. The desktop uses headless OpenCV, Qt and MLX.

```sh
python3.12 -m venv StudioBackdrop/.venv
python3.12 -m venv "$engine/.venv-vision"
desktop="$PWD/StudioBackdrop/.venv/bin/python"
vision="$engine/.venv-vision/bin/python"
"$desktop" -m pip install --no-index --find-links "$wheels" 'setuptools==84.2.1' wheel \
  'pyinstaller==6.22.3' 'pyinstaller-hooks-contrib==2026.11'
"$desktop" -m pip install --no-index --find-links "$wheels" --no-build-isolation \
  -r StudioBackdrop/requirements-desktop.txt
"$vision" -m pip install --no-index --find-links "$wheels" \
  -r "$engine/requirements-vision.txt" 'numpy==2.5.5' 'opencv-contrib-python==5.1.0.95+lightwork.3'
"$desktop" -m pip check
"$vision" -m pip check
```

The [desktop requirements](StudioBackdrop/requirements-desktop.txt) list runtime and test pins. The [engine requirements](Code-Only-Method/studio-backdrop/requirements.txt) add its dependency ranges. The [detector requirements](Code-Only-Method/studio-backdrop/requirements-vision.txt) pin MediaPipe 1.4.0. The internal freezer runs from the desktop environment and stages the detector package from the separate environment. Its [helper script](StudioBackdrop/packaging/vision.sh) defers a plotting import in the staged copy.

## 3. Run tests and the CLI

Run the packaging checks before adding models. Use a temporary directory **outside** the checkout because the release gate rejects outputs inside the project. The simulated disk-image tests use mock tools. They do not create or mount an installer.

```sh
QT_QPA_PLATFORM=offscreen "$desktop" -m pytest -q \
  StudioBackdrop/tests/test_license_payload.py \
  StudioBackdrop/tests/test_macos_target.py \
  StudioBackdrop/tests/test_release_inputs.py \
  StudioBackdrop/tests/test_release_dmg.py \
  StudioBackdrop/tests/test_rehearsal_dmg.py
(cd "$engine" && "$desktop" -m pytest -q -m 'not model' tests)
StudioBackdrop/.venv/bin/studio-backdrop --help
```

For a standalone edit with your own foreground mask, see the [engine guide](Code-Only-Method/studio-backdrop/README.md). For the desktop, follow [model provisioning](MODEL-FILES.md). Only local model files are used by ordinary processing.

Some desktop tests call the selector’s identity check even when they provide a synthetic matte. Run the full desktop suite only after installing all six model files and the detector environment. A missing model error in an analysis test signals a local setup problem.

```sh
QT_QPA_PLATFORM=offscreen "$desktop" -m pytest -q StudioBackdrop/tests
```

## 4. Run with Lightroom Classic

Use a disposable catalog and copied photos. Check that no other enabled Light Work entry or saved launcher override points at an older installation. In **File → Plug-in Manager → Add**, select the checkout’s `StudioBackdrop/Lightwork.lrplugin`. The plug-in can launch the sibling `app/desktop.py` with `.venv/bin/python` from a fresh checkout. Select a copy and choose **Library → Plug-in Extras → Open in Light Work**. Review the result and confirm that approval and delivery create a separate output in the intended catalog.

## Detector privacy during testing

The packaged macOS app starts LightworkVision under a process-local network restriction. It requires the deprecated macOS utility `/usr/bin/sandbox-exec`. Missing support or an incompatible outer sandbox can prevent detector startup. The app never retries without the policy. Verify both the denial and a successful hand and hair run on each supported system. A nested sandbox can prevent that check. This is a beta compatibility constraint.

Developer Python sessions and standalone helper launches bypass the packaged launcher. Read the [SDK notice](https://pypi.org/project/mediapipe/#description) before using them. Use synthetic inputs and a controlled network for detector testing.

## 5. Build an internal rehearsal

Provision all six [model files](MODEL-FILES.md). The build needs macOS developer tools including `codesign`, `otool` and `lipo`. Use a fresh absolute path with room for the build, models and verification files. The following route requires a new sibling directory named `Rehearsal` for the optional internal image command.

```sh
rehearsal="$(dirname "$PWD")/Rehearsal"
STUDIO_BUILD_MODE=rehearsal bash StudioBackdrop/packaging/macos.sh "$rehearsal"
"$rehearsal/install/Light Work.app/Contents/MacOS/Lightwork" --preflight --check-heic
```

The optional `--check-heic` flag writes a synthetic test photo in temporary storage and checks the native ImageIO round trip. Look for `heic.ok` in its JSON output. Run this on a Mac with access to the system encoder. The ordinary startup check does no encoding.

On macOS 15, ImageIO can return the system sRGB profile for a Little CMS sRGB input. The [HEIC profile check](StudioBackdrop/tools/export-settings/README.md) verifies the system profile bytes and compares RGB transforms in both directions. The test also requires the original camera make, upright orientation and a maximum RGB error of eight levels.

Keep the application, Lightroom plug-in, `LightworkVision` and `models` together. The app contains the project license, engine license and source notice under `Contents/Resources/Licenses`. The script verifies their contents and writes `fingerprint.json` outside it. Optional local image verification uses `hdiutil` to create, mount read-only, extract and eject an internal disk image. Run only after the rehearsal succeeds. The image builder puts the app’s `Lightwork.icns` on the draggable folder using a hidden Finder resource fork. It checks the icon on the mounted volume and the extracted copy, then compares the rest of the contents with the original installation. The signed app stays unchanged.

```sh
"$desktop" -B -m StudioBackdrop.packaging.rehearsal_dmg
```

The image and its verification files are for internal testing only. The launcher and helper are locally signed. This developer route does not establish distribution rights, notarization, clean-machine compatibility or live Lightroom delivery.

## Build from release archives

These instructions describe the 0.1.2 beta. Use the [matching source archives](README.md#matching-source-and-downloads) and a trusted native arm64 CPython 3.12.16 bootstrap on macOS 27.0 or later. Install the Apple command line developer tools. The release builder creates separate desktop and detector environments.

### Verify and unpack

Start in a directory containing the three source archives and `SHA256SUMS.txt`. Check each archive before extracting it. The disk image is optional for building.

~~~sh
set -e
for archive in Light-Work-0.1.2-{source.tar.gz,runtime-sources.tar.gz,YOLO11n-pose-source.zip}; do
  grep -F "  $archive" SHA256SUMS.txt | shasum -a 256 -c
done
python3.12 -I -B -c 'import platform, sys; assert platform.machine() == "arm64" and sys.version_info[:3] == (3, 12, 16)'
work="$(mktemp -d)"
work="$(cd "$work" && pwd -P)"
mkdir "$work/source" "$work/runtime" "$work/pose"
tar -xzf Light-Work-0.1.2-source.tar.gz -C "$work/source"
tar -xzf Light-Work-0.1.2-runtime-sources.tar.gz -C "$work/runtime"
unzip -q Light-Work-0.1.2-YOLO11n-pose-source.zip -d "$work/pose"
(cd "$work/pose/YOLO-source" && shasum -a 256 -c SHA256SUMS.txt)
(cd "$work/runtime/Runtime" && shasum -a 256 -c SHA256SUMS.txt)
manifest="$(find "$work/source" -path '*/StudioBackdrop/packaging/components.json' -type f)"
test -f "$manifest"
source_root="${manifest%/StudioBackdrop/packaging/components.json}"
~~~

Confirm all three archive names report `OK`. The pose archive documents the conversion. Use the exact published ONNX file for the build, since a new export may differ.

### Restore the pinned inputs

Follow [model provisioning](MODEL-FILES.md#verify-before-installation) for all six files, using `$source_root` as the repository root. Place the verified files in `$source_root/Code-Only-Method/studio-backdrop/models`. If you have the matching installation, copy the four selector files from `models` and U²-Net and LaMa from `Light Work.app/Contents/Resources/StudioBackdrop/models`, then run the same checks.

The runtime archive supplies the two custom OpenCV wheels, `engine-0.1.0.json` and reviewed notice texts in `Artifacts`. From the directory containing `restore-inputs.py`, run the connected preparation step below. It fetches the remaining public PyPI wheels by filename and SHA-256 from the [component manifest](StudioBackdrop/packaging/components.json). It also downloads and verifies the [Astral Python archive](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215) and repacks it for the builder.

~~~sh
cd "$work/runtime"
python3.12 -I -B restore-inputs.py "$manifest"
artifacts="$work/runtime/Artifacts"
~~~

The input archive is `cpython-3.12.16+20261215-aarch64-apple-darwin-install_only.tar.gz` with SHA-256 `8f49cf65aeaf5f9e412ba809c8fd298bdd062e51995dcbe68fc566d70495ead4`. Repacking removes the leading `python/` directory so `bin/python3.12` is at the root, preserving entry order, contents, modes and relative links. The gzip header uses an empty filename and zero timestamp. The resulting `python-3.12.16-astral-20261215-macos-arm64.tar.gz` must match the manifest hash `e39084fa888b620aa728e78eadfdd1dd77b84079fd85d2dc731fdd3dc358d720`. Stop if any input fails verification.

### Build and verify the disk image

The [input verifier](StudioBackdrop/packaging/release_inputs.py) checks the models, source inventory, notices, approvals and pinned wheel sets. It installs offline into isolated environments. The [release image script](StudioBackdrop/packaging/release_dmg.py) checks the build fingerprint, creates the image locally and verifies the extracted installation.

~~~sh
cd "$source_root"
bootstrap="$(python3.12 -I -B -c 'import sys; print(sys.executable)')"
STUDIO_RELEASE_BOOTSTRAP="$bootstrap" STUDIO_RELEASE_ARTIFACTS="$artifacts" \
  bash StudioBackdrop/packaging/macos.sh "$work/build"
PYTHONPATH="$source_root/Code-Only-Method/studio-backdrop/src" \
  "$work/build/desktop/bin/python" -B -m StudioBackdrop.packaging.release_dmg \
  --build "$work/build" --artifacts "$artifacts" --output "$work/image"
(cd "$work/image" && shasum -a 256 -c Light-Work-0.1.2.dmg.sha256)
~~~

The local image is `$work/image/Light-Work-0.1.2.dmg`. Its checksum verifies this build. Signing and image metadata can vary. For a downloaded image use the release’s `SHA256SUMS.txt`. Check the actual installer on a clean Mac, including offline startup, Lightroom delivery and session recovery. See [third-party notices](THIRD-PARTY-NOTICES.md#qt-and-library-replacement) for library replacements.

### Checking macOS 15 compatibility

We tested the standalone app in virtual machines running macOS 15.6.1 and 26.6.2. Live Lightroom Classic integration remains untested on both systems. The development Mac runs macOS 27.2.1.

The 0.1.2 release build uses the macOS 15 variants of MLX and MLX Metal 0.33.0 with PySide6 Essentials and Shiboken 6.11.3. The installer verifies the application minimum, each native arm64 load command and the MLX Metal shader targets on both the original installation and its extracted copy. Pip sees only the exact wheels listed for the current environment. A wheel filename alone cannot establish compatibility.

On Apple Silicon running Sequoia 15, Tahoe 26 and macOS 27, copy the complete folder from the image. From that folder, run these checks without changing system protections.

~~~sh
sw_vers -productVersion
uname -m
codesign --verify --deep --strict "Light Work.app"
codesign --verify --deep --strict LightworkVision/LightworkVision
"Light Work.app/Contents/MacOS/Lightwork" --preflight --check-heic
~~~

Use the corresponding Lightroom plug-in with a disposable catalog and photo copies. Confirm a 16-bit TIFF return and a native HEIC return, inspect the subject edges and backdrop and verify Metal acceleration. Compare identical Lightroom renditions, masks, embedded profiles and processing times on the same Mac. Treat successful binary checks as a prerequisite for this test.

## Signed incremental releases

0.1.1 is the first version with an installer helper. Publish its full DMG and source companions. For each subsequent version, keep a verified extraction of each supported earlier installer. Build the new version and verify its DMG first. The version tag must be vX.Y.Z with an uploaded Light-Work-X.Y.Z.dmg, including for GitHub prereleases.

Run from the target source root with the target build environment, verified inputs and provisioned models. Use only trusted release folders. The previous and current arguments are extracted Light Work folders. The private signing key stays on the release Mac, outside source control, distribution folders and hosted CI. Protect a separate offline backup. The public key in StudioBackdrop/app/update_key.py must correspond to the installed updater. A lost key requires a manual installer transition.

~~~sh
PYTHONPATH="$source_root/Code-Only-Method/studio-backdrop/src" \
  "$work/build/desktop/bin/python" -B -m StudioBackdrop.packaging.release_update \
  "$previous" "$current" "$private_key" "$new_output"
~~~

This verifies the two installations, creates and signs a file-level ZIP, reconstructs a disposable copy and checks it against the target. Include the generated ZIP and its .sig file together on the target GitHub release, with the DMG, matching source archives and checksums for all files. Repeat for each supported older version. Do not publish a rehearsal package or a patch from a modified installation. If no compatible patch exists, users can download the full image. Test the released update on a separate Mac before recommending automatic installation broadly.
