# Local model files

The source tree contains no pretrained weights. Choose the files you need, review their upstream terms, and obtain them separately. These links point to model binaries. Download into a staging directory first. The filenames and hashes below identify the tested inputs. A digest match checks identity and does not grant permission to redistribute a file.

## Which files to use

- The [standalone engine](Code-Only-Method/studio-backdrop/README.md) accepts a foreground mask or trimap without weights. For automatic selection, start with U²-Net. The engine can also use pose, portrait and MediaPipe assistance.
- Light Work uses the first four files for Studio Select v0.2. Portrait inference uses MLX/Metal. The pose model runs on CPU to locate wrists. The isolated MediaPipe helper handles hands and hair.
- Both release and rehearsal builds require all six files. U²-Net and LaMa are embedded in the app. The four Studio Select files remain in the sibling `models` directory. The disk image includes these files.

## Exact files

Save each file under the listed name, including the renamed portrait export. The [component manifest](StudioBackdrop/packaging/components.json) identifies the model inputs. [Remove](StudioBackdrop/app/general_remove.py) uses LaMa. The table pins the reviewed LaMa export to a specific revision.

| File and download | Bytes | SHA-256 |
| --- | ---: | --- |
| [`yolo11n-pose.onnx`](https://huggingface.co/unileon-robotics/YOLO11-ONNX/resolve/a7b7ac1/yolo11n-pose.onnx) | 11,786,115 | `84159992482a6011cea95f352180cdef6088808c11872a823e2f2a868a31d0b9` |
| [`birefnet-portrait.onnx`](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/dd7167f6a8b54ff7efc29a4c988938d79866464f/onnx/model.onnx) | 972,666,916 | `1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99` |
| [`hand_landmarker.task`](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task) | 7,819,105 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| [`hair_segmenter.tflite`](https://storage.googleapis.com/mediapipe-models/image_segmenter/hair_segmenter/float32/1/hair_segmenter.tflite) | 781,618 | `2628cf3ce5f695f604cbea2841e00befcaa3624bf80caf3664bef2656d59bf84` |
| [`u2net.onnx`](https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx) | 175,997,641 | `8d10d2f3bb75ae3b6d527c77944fc5e7dcd94b29809d47a739a7a728a912b491` |
| [`lama_fp32.onnx`](https://huggingface.co/Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx) | 208,044,816 | `1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6` |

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

This distribution relies on the published model grants and uses the exact files above without changing the weights or graphs. The application license applies to Light Work code. Each model retains its own terms. See [third-party notices](THIRD-PARTY-NOTICES.md) for the companion archives and credits.

- **YOLO11n-pose** uses the AGPL-3.0 static export from Unileon Robotics. The [matching source archive](README.md#matching-source-and-downloads) includes the Ultralytics checkpoint and a reconstructed conversion procedure. The checkpoint predates the first public YOLO11 source release. Its architecture matches Ultralytics 8.3.0. The original training revision, exporter patches and exact conversion environment remain uncertain.
- **BiRefNet Portrait** uses the MIT-licensed export. Light Work renames the file. **Hand Landmarker Full** and **Hair Segmenter** use the Apache-2.0 Google models.
- **U²-Net** relies on the [author’s Apache-2.0 grant for the released weights](https://github.com/xuebinqin/U-2-Net/issues/208#issuecomment-847883906). The rembg export matches the published architecture across all 1,055 nodes and the original checkpoint across all 238 initializers after batch normalization folding. The [maintainer](https://github.com/danielgatis/rembg/issues/837) could not identify the original converter. The comparison supports a format conversion without independent graph additions. The [DUTS publisher](https://saliencydetection.net/duts/) reserves rights over annotations. The published terms reviewed give no explicit downstream condition for trained weights.
- **Big-LaMa** relies on the Apache-2.0 terms in the [Carve model card](https://huggingface.co/Carve/LaMa-ONNX/tree/c3c0c9e468934d62e79c329e35d82dd09ff8c444), the [checkpoint mirror](https://huggingface.co/smartywu/big-lama/tree/05cb2be7f8dbe6ca7c6e78f4fc827a4b2baaa4a9) and the [LaMa repository](https://github.com/advimman/lama). A project collaborator [referred to the repository license](https://github.com/advimman/lama/issues/230) when asked about pretrained weights. The 606 initializer arrays match the upstream-linked generator within 0.00000048 after conversion. Carve adapted the Fourier code. The original checkpoint archive has no separate license statement. The scope of the original weights grant and any downstream Places2 conditions remain unconfirmed.

[Pose](https://huggingface.co/unileon-robotics/YOLO11-ONNX) · [Portrait](https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX) · [Hand](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full) · [Hair](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Hair) · [LaMa](https://huggingface.co/Carve/LaMa-ONNX) · [U²-Net export provenance](https://github.com/danielgatis/rembg/issues/837)
