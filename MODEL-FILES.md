# Local model files

The source tree contains no pretrained weights. Choose the files you need, review their upstream terms, and obtain them separately. These links point to model binaries. Download into a staging directory first. The filenames and hashes below identify the tested inputs. A digest match checks identity and does not grant permission to redistribute a file.

## Which files to use

- The [standalone engine](Code-Only-Method/studio-backdrop/README.md) accepts a foreground mask or trimap without weights. For automatic selection, start with U²-Net. The engine can also use pose, portrait and MediaPipe assistance.
- Light Work uses the first four files for Studio Select v0.2. Portrait inference uses MLX/Metal. The pose model runs on CPU to locate wrists. The isolated MediaPipe helper handles hands and hair.
- The internal rehearsal requires all six. U²-Net and LaMa are embedded in the app. The four Studio Select files remain in the sibling `models` directory.

## Exact files

Save each file under the listed name, including the renamed portrait export. The four selector entries and the core entry come from [components.json](StudioBackdrop/packaging/components.json). [Remove](StudioBackdrop/app/general_remove.py) specifies LaMa. Its upstream link uses a moving branch, so check the hash before using it.

| File and download | Bytes | SHA-256 |
| --- | ---: | --- |
| [`yolo11n-pose.onnx`](https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/a7b7ac1/yolo11n-pose.onnx) | 11,786,115 | `84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9` |
| [`birefnet-portrait.onnx`](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/dd7167f6a8b54ff7efc29a4c988938d79866464f/onnx/model.onnx) | 972,666,916 | `1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99` |
| [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | 7,819,105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| [`hair_segmenter.tflite`](https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite) | 781,618 | `2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84` |
| [`u2net.onnx`](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx) | 175,997,641 | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` |
| [`lama_fp32.onnx`](https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx) | 208,044,816 | `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6` |

## Verify before installation

From the repository root, set `staged` to a directory containing the downloaded files. The command checks all six locally, without contacting a server. For standalone use, keep only the lines for your chosen files.

```sh
staged=/absolute/path/to/downloaded-models
(
  cd "$staged" || exit 1
  shasum -a 256 -c <<'SHA256'
84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9  yolo11n-pose.onnx
1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99  birefnet-portrait.onnx
fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1  hand_landmarker.task
2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84  hair_segmenter.tflite
8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491  u2net.onnx
1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6  lama_fp32.onnx
SHA256
)
```

Proceed only when every selected file reports `OK`. Copy the verified files into `Code-Only-Method/studio-backdrop/models/` in the checkout. Create the directory if needed. Keep files local and out of version control. Use the [build instructions](BUILDING.md) for the app and helper environments.

The build and ordinary processing use local files. The optional `--models install` command explicitly requests a network download into a separate registry. It is unnecessary for this setup.

## Terms and provenance

The Light Work source license does not replace upstream terms. The pose exporter identifies AGPL-3.0. The portrait exporter lists MIT. Google’s hand and hair model cards specify Apache 2.0. The LaMa exporter lists Apache 2.0. The U²-Net author identifies Apache 2.0 for the original checkpoints, but the rembg maintainer could not establish the exact checkpoint or converter behind this ONNX file. Review the applicable terms, training-data restrictions, attributions, conversion history and notices before redistribution. This source tree does not authorize a model bundle.

[Pose](https://huggingface.co/unileon-robotics/YOLO11-ONNX) · [Portrait](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX) · [Hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) · [Hair](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) · [LaMa](https://huggingface.co/Carve/LaMa-ONNX) · [U²-Net export provenance](https://github.com/danielgatis/rembg/issues/837)
