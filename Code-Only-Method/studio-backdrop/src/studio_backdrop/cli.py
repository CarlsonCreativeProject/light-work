"""Local studio paper processing."""

import argparse as ap
import copy
import json
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from .pipeline import process


def parser():
    p = ap.ArgumentParser(
        epilog="Examples: studio-backdrop process in.jpg --output out.tif --debug   |   studio-backdrop batch input --output-dir results. See README for controls and config/default.yaml for defaults.",
        prog="studio-backdrop",
        description=__doc__,
        argument_default=ap.SUPPRESS,
    )

    def add(*args, **kwargs):
        key = args[0].lstrip("-")
        help_text = {
            "preset": "Exact uncropped SFB frames only (414 pointe, 914 leap)",
            "smooth-strength": "Low-frequency cleanup, 0 to 1 (default 0.95)",
            "floor-start": "Override bend center as a fraction of image height (0 to 1)",
            "even-strength": "Match left and right backdrop illumination, 0 to 1 (adaptive default 0.90, otherwise 0)",
            "texture-strength": "Surface detail removal, 0 to 1 (default 1)",
            "grain-intensity": "Noise amplitude multiplier (default 0.85)",
            "preserve-shadows": "Retain original floor shadows (default on)",
            "feather": "Feather sigma in native pixels (automatic for adaptive masks, otherwise 0.6)",
            "backdrop-box": "Visible paper limits, x1 y1 x2 y2 in oriented pixels",
            "adaptive": "Maximum quality at 2048 px (default for automatic guided masks). Use --no-adaptive for 320 px.",
            "workers": "Concurrent images (default 1)",
            "debug": "Save masks, metrics and comparisons",
            "model-path": "Local U2Net ONNX file (default models/u2net.onnx)",
            "input": "Source image or batch directory",
            "command": "Run a single image or a directory",
        }
        kwargs.setdefault("help", help_text.get(key, key.replace("-", " ")))
        return p.add_argument(*args, **kwargs)

    add("command", choices=["process", "batch"])
    add("input")
    for n in [
        "config",
        "output",
        "output-dir",
        "debug-dir",
        "input-profile",
        "output-profile",
        "model-path",
        "foreground-mask",
        "trimap",
        "backdrop-polygon",
        "backdrop-mask",
        "shadow-mask",
    ]:
        add("--" + n)
    for k, choices in dict(
        preset="pointe leap",
        format="tiff png",
        compression="deflate lzw none",
        selection_effort="balanced exhaustive",
        model_type="u2net u2net-baseline birefnet",
        device="cpu cuda coreml",
        matting="guided closed-form",
        extension_mode="hybrid polynomial directional",
        inpaint_method="telea ns",
        smooth_method="gaussian bilateral box guided",
        grain_mode="auto gaussian correlated poisson-gaussian off",
        metadata="safe none preserve-compatible",
    ).items():
        add("--" + k.replace("_", "-"), choices=choices.split())
    for n in [
        "adaptive",
        "recursive",
        "overwrite",
        "dry-run",
        "verbose",
        "best-effort",
        "preserve-shadows",
        "decontaminate",
    ]:
        add("--" + n, action=ap.BooleanOptionalAction)
    for n in [
        "mask-erode",
        "mask-dilate",
        "guided-radius",
        "poly-degree",
        "inpaint-radius",
        "blend-width",
        "seed",
        "workers",
        "tile-size",
    ]:
        add("--" + n, type=int)
    for n in [
        "feather",
        "guided-eps",
        "decontamination-strength",
        "minimum-confidence",
        "smooth-strength",
        "floor-start",
        "even-strength",
        "smooth-radius",
        "texture-strength",
        "grain-intensity",
        "shadow-strength",
    ]:
        add("--" + n, type=float)
    for n in ["backdrop-box", "grain-sample", "backdrop-seed"]:
        add("--" + n, type=int, nargs=2 if n.endswith("seed") else 4)
    add("--debug", nargs="?", const="full", choices=["full", "light"])
    return p


def config(argv):
    p = parser()
    args = vars(p.parse_args(argv))
    values = {a.dest: None for a in p._actions if a.dest != "help"}
    for file in (Path(__file__).with_name("default.yaml"), args.get("config")):
        if file:
            for k, v in yaml.safe_load(Path(file).read_text()).items():
                if k not in values:
                    raise ValueError(f"Unknown setting {k}")
                values[k] = v
    values.update(args)
    # Resolve bundled defaults from the package, independent of caller cwd.
    if values.get("model_path") == "models/u2net.onnx" and "model_path" not in args:
        models = Path(
            os.environ.get(
                "STUDIO_MODEL_DIR", Path(__file__).resolve().parents[2] / "models"
            )
        )
        values["model_path"] = str((models / "u2net.onnx").resolve())
    for act in p._actions:
        v = values.get(act.dest)
        if v is None:
            continue
        if act.choices and v not in act.choices:
            raise ValueError("Invalid " + act.dest)
        if isinstance(act, ap.BooleanOptionalAction) and not isinstance(v, bool):
            raise ValueError(act.dest)
        if act.type:
            seq = [v] if not act.nargs else v
            if len(seq) != (act.nargs or 1):
                raise ValueError(act.dest)
            for x in seq:
                if (
                    not isinstance(x, (float, int))
                    or not 0 <= x < float("inf")
                    or (act.type is int and not isinstance(x, int))
                ):
                    raise ValueError(act.dest)
                if (
                    act.dest.endswith("strength") or act.dest == "minimum_confidence"
                ) and x > 1:
                    raise ValueError("Use 0–1 for " + act.dest)
    c = ap.Namespace(**values)
    if (
        not 1 <= c.poly_degree <= 3
        or c.workers < 1
        or c.tile_size < 64
        or c.guided_eps <= 0
        or not 1 <= c.inpaint_radius <= 100
    ):
        raise ValueError(
            "Invalid degree, workers, tile size, epsilon or inpaint radius"
        )
    if sum(
        bool(x)
        for x in (c.backdrop_mask, c.backdrop_polygon, c.backdrop_box, c.backdrop_seed)
    ) > 1 or (c.trimap and c.foreground_mask):
        raise ValueError("Conflicting mask or paper settings")
    if c.floor_start is not None and c.floor_start > 1:
        raise ValueError("Use 0–1 for floor-start")
    custom_selection = bool(
        c.preset
        or c.foreground_mask
        or c.trimap
        or c.matting != "guided"
        or c.mask_erode is not None
        or c.mask_dilate is not None
    )
    if c.adaptive is None:
        c.adaptive = not custom_selection
    if c.feather is None and not c.adaptive:
        c.feather = 0.6
    if c.even_strength is None:
        c.even_strength = 0.90 if c.adaptive else 0.0
    if c.adaptive and custom_selection:
        raise ValueError("Use adaptive mode alone with automatic guided selection")
    return c


def job(args):
    path, dest, c = args
    try:
        if dest.exists() and not c.overwrite:
            return dict(file=path.name, status="skipped")
        if c.dry_run:
            from .image_io import read
            from .segmentation import session

            read(path, c.input_profile)
            if not (c.foreground_mask or c.trimap or c.preset):
                if c.adaptive:
                    from .adaptive import dynamic_session

                    dynamic_session(c.model_path, c.device)
                else:
                    session(c.model_path, c.device)
            return dict(file=path.name, status="validated")
        return dict(status="succeeded", **process(path, dest, c))
    except Exception as e:
        if c.verbose:
            import traceback

            traceback.print_exc()
        return dict(status="failed", file=path.name, error=str(e))


def safe_workers(files, requested, model_type):
    """Limit parallel allocations using decoded size and per-session overhead."""
    if requested <= 1:
        return 1
    from PIL import Image

    max_pixels = 0
    for path in files:
        try:
            with Image.open(path) as im:
                max_pixels = max(max_pixels, im.width * im.height)
        except (OSError, ValueError):
            return 1
    import psutil

    reserve = (8 if model_type == "birefnet" else 6) * 1024**3 + max_pixels * 300
    return max(
        1,
        min(
            requested,
            len(files),
            (os.cpu_count() or 1) // 7,
            int(psutil.virtual_memory().available * 0.7 / reserve),
        ),
    )


def main(argv=None):
    try:
        c = config(argv)
        root = Path(c.input).resolve()
        batch = c.command == "batch"
        if batch:
            if not root.is_dir() or not c.output_dir or c.output:
                raise ValueError("Batch needs directory and --output-dir")
            folder = Path(c.output_dir).resolve()
            if folder == root:
                raise ValueError("Use separate output directory")
            files = sorted(
                x
                for x in (root.rglob("*") if c.recursive else root.glob("*"))
                if x.is_file()
                and folder not in x.parents
                and x.suffix.lower() in [".tif", ".tiff", ".jpg", ".jpeg", ".png"]
            )
        else:
            if not root.is_file() or c.output_dir:
                raise ValueError("Need input file and optional --output")
            files = [root]
        if c.output and c.format == "png" and Path(c.output).suffix.lower() != ".png":
            raise ValueError("Output suffix conflicts with PNG format")
        if not files:
            raise ValueError("No inputs")
        tasks = []
        seen = {
            Path(v).resolve()
            for v in (c.foreground_mask, c.backdrop_mask, c.trimap, c.shadow_mask)
            if v
        }
        for f in files:
            folder2 = folder / f.relative_to(root).parent if batch else f.parent
            dest = (
                Path(c.output).resolve()
                if c.output
                else folder2 / (f.stem + "_retouched." + c.format)
            )
            if (
                dest.suffix.lower() not in (".png", ".tiff", ".tif")
                or dest.resolve() in files
                or dest.resolve() in seen
            ):
                raise ValueError("Unsafe output name, extension or collision")
            seen.add(dest.resolve())
            cfg = copy.copy(c)
            if batch:
                if c.debug_dir:
                    cfg.debug_dir = str(Path(c.debug_dir) / f.relative_to(root).parent)
            tasks.append((f, dest, cfg))
        c.workers = safe_workers(files, c.workers, c.model_type)
        if c.workers == 1:
            report = list(map(job, tasks))
        else:
            with ProcessPoolExecutor(
                c.workers, mp_context=mp.get_context("spawn")
            ) as pool:
                report = list(pool.map(job, tasks))
        for row in report:
            print(
                row["file"],
                row["status"],
                row.get("error", ""),
                *row.get("warnings", []),
            )
        if batch:
            print(
                "  ".join(
                    f"{status} {sum(r['status'] == status for r in report)}"
                    for status in ("succeeded", "skipped", "failed", "validated")
                )
            )
        if batch and not c.dry_run:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                "w", dir=folder, delete=False, encoding="utf-8"
            ) as f:
                json.dump(report, f, indent=2)
            os.replace(f.name, folder / "report.json")
        return int(any(x["status"] == "failed" for x in report))
    except Exception as e:
        print(str(e), file=sys.stderr)
        return 2
