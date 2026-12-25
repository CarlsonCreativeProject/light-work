# Studio Backdrop engine

This Apache-2.0 Python package supplies image processing for Light Work and a standalone command-line tool. The CLI works on local images without Lightroom. It uses a supplied foreground mask, a trimap or local model weights. The desktop app uses a separate Studio Select provider.

See [build instructions](../../BUILDING.md) for Python setup and [model files](../../MODEL-FILES.md) for optional weights. Run the examples below from this directory with the desktop environment active. Use copies of your own photographs and new output paths.

## Single photo

For a first run without weights, supply a grayscale PNG matching the oriented source dimensions. White marks the subject and black marks the backdrop. An RGB TIFF with an embedded profile is a good starting point.

```sh
studio-backdrop process portrait.tif --foreground-mask subject.png --output clean.tif --debug
```

For automatic selection, provision U²-Net and use an explicit path. Keep any optional models beside it. The CLI defaults to CPU.

```sh
studio-backdrop process portrait.tif --model-path models/u2net.onnx --output automatic.tif --debug
```

Inspect the result at full resolution. Review warnings and the selection in `debug/automatic/` before processing more photos. `--dry-run` checks input and model loading without running detection. `studio-backdrop --help` lists the controls. Defaults come from [the packaged YAML](src/studio_backdrop/default.yaml). The composition-specific presets require their original frames, which are absent from this source tree.

## Batch

Use a separate output directory. Start with a small set of similarly lit photos. The batch writes per-image status and warnings to `report.json`.

```sh
studio-backdrop batch input --output-dir results --model-path models/u2net.onnx --workers 1
```

## Tests

```sh
python -m pytest -q -m 'not model' tests
```

The model-marked tests require local weights. The main package supports Python 3.11 or newer. Use Python 3.12.16 for the desktop build. The separate `requirements-tested.txt` records an earlier Linux test environment.

[Engine license](LICENSE) · [Source](src/studio_backdrop/) · [Tests](tests/)
