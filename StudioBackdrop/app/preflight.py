"""Check a relocated Lightwork installation without initializing Qt."""

import json
import os
import plistlib
import sys
from pathlib import Path
from xml.parsers.expat import ExpatError

from .models import resolve_models
from .version import BUILD, DESKTOP_IDENTIFIER, VERSION, check_plugin_info

_PLUGIN_FILES = ("Info", "Import", "Render", "Resume", "SessionHost", "Start")


def frozen_core_directory(support: Path) -> Path:
    resources = support / "StudioBackdrop"
    if (resources / "packaging" / "private-developer-build").is_file():
        override = os.environ.get("STUDIO_DEVELOPER_MODEL_DIR")
        if not override:
            install = support.parents[2] if support.name == "Frameworks" else support.parents[1]
            config = install / "private-model-directory.txt"
            if config.is_file():
                override = config.read_text(encoding="utf-8-sig").rstrip("\r\n")
        if override:
            candidate = Path(override)
            if not candidate.is_absolute():
                raise ValueError("The developer model directory must be absolute.")
            return candidate
    return resources / "models"


def frozen_installation() -> Path:
    executable = Path(sys.executable).resolve()
    if sys.platform == "darwin":
        return executable.parents[3]
    return executable.parents[1]


def preflight(bundle: Path) -> dict:
    """Check the launcher, Qt platform plug-in, Lua bundle and verified offline core."""
    install = Path(bundle).resolve()
    if install.suffix == ".app":
        install = install.parent
    mac = install / "Light Work.app" / "Contents"
    errors = []
    if mac.is_dir():
        launcher = mac / "MacOS" / "Lightwork"
        support = mac / "Frameworks"
        qt_name = "libqcocoa.dylib"
        expected = {
            "CFBundleName": "Light Work",
            "CFBundleDisplayName": "Light Work",
            "CFBundleExecutable": "Lightwork",
            "CFBundleIdentifier": DESKTOP_IDENTIFIER,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": str(BUILD),
        }
        try:
            metadata = plistlib.loads((mac / "Info.plist").read_bytes())
            if not isinstance(metadata, dict) or any(
                metadata.get(field) != value for field, value in expected.items()
            ):
                errors.append(f"Light Work bundle metadata does not match {VERSION} (build {BUILD}).")
        except (OSError, ValueError, ExpatError) as error:
            errors.append(f"Could not verify Light Work bundle metadata. {error}")
    else:
        launcher = install / "Lightwork" / "Lightwork.exe"
        support = launcher.parent / "_internal"
        qt_name = "qwindows.dll"

    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        errors.append("Light Work launcher missing or not executable.")
    qt = support / "PySide6" / "Qt" / "plugins" / "platforms"
    if not (qt / qt_name).is_file():
        # PySide6 on Windows stores its plug-ins directly inside the package.
        qt = support / "PySide6" / "plugins" / "platforms"
    if not (qt / qt_name).is_file():
        errors.append(f"Qt platform plugin missing ({qt_name}).")
    plugin = install / "Lightwork.lrplugin"
    if any(not (plugin / f"{name}.lua").is_file() for name in _PLUGIN_FILES):
        errors.append("Lightroom plug-in files are incomplete.")
    else:
        try:
            check_plugin_info(plugin / "Info.lua")
        except (OSError, ValueError) as error:
            errors.append(f"Could not verify Lightroom plug-in metadata. {error}")

    inventory = support / "StudioBackdrop" / "packaging" / "components.json"
    try:
        manifest = json.loads(inventory.read_text(encoding="utf-8"))
        if "studio_select" in manifest:
            from .studio_select import assets
            assets(install / "models", manifest)
            helper = install / manifest["studio_select"]["helper"]
            if not helper.is_file() or not os.access(helper, os.X_OK):
                errors.append("Studio Select v0.2 detector missing or not executable.")
        else:
            directory = frozen_core_directory(support)
            if not resolve_models(directory, manifest)["core_ready"]:
                errors.append(f"Verified offline core model missing in {directory}.")
    except (OSError, ValueError, TypeError, KeyError) as error:
        errors.append(f"Could not verify the offline model inventory. {error}")
    return {"ok": not errors, "errors": errors}


def check_heic(report: dict) -> None:
    """Exercise the installed export path with a synthetic, tagged working TIFF."""
    from tempfile import TemporaryDirectory

    report["heic"] = {"ok": False}
    try:
        import imagecodecs
        import numpy as np
        import tifffile

        from . import formats

        color = np.array([140, 91, 45], dtype=np.uint16)
        pixels = np.broadcast_to(color * 257, (64, 96, 3))
        profile = imagecodecs.cms_profile("srgb")
        with TemporaryDirectory() as folder:
            master = Path(folder) / "master.tif"
            tifffile.imwrite(master, pixels, photometric="rgb", metadata=None, iccprofile=profile,
                             extratags=[(271, "s", 0, "Light Work", False)])
            output = formats.encode(master, {"codec": "heic", "color_space": "source"}, Path(folder))
            size = output.stat().st_size
            actual, icc, orientation, tags = formats.inspect(output, "heic")
            if not size or actual.shape != pixels.shape or actual.dtype != np.uint8:
                raise ValueError("Invalid size or RGB dimensions.")
            if not formats.profile_matches("heic", profile, icc) or orientation != 1 or tags.get(271) != "Light Work":
                raise ValueError("ICC profile or capture metadata changed.")
            max_error = int(np.abs(actual.astype(np.int16) - color.astype(np.int16)).max())
            if max_error > 8:
                raise ValueError(f"Maximum RGB difference of {max_error} exceeds 8.")
        report["heic"] = {"ok": True, "bytes": size, "shape": list(actual.shape), "max_rgb_error": max_error}
    except Exception as error:
        report["ok"] = False
        report["errors"].append(f"HEIC export check failed. {error}")
