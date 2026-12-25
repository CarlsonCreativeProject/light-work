# -*- mode: python ; coding: utf-8 -*-

import os
import platform
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

studio = Path(SPECPATH).resolve().parent
project = studio.parent
engine = project / "Code-Only-Method" / "studio-backdrop"
sys.path.insert(0, str(project))

from StudioBackdrop.app.models import load_components
from StudioBackdrop.app.version import (
    BUILD, DESKTOP_IDENTIFIER, VERSION, VERSION_PARTS, check_plugin_info,
)

try:
    check_plugin_info(studio / "Lightwork.lrplugin" / "Info.lua")
except (OSError, ValueError) as error:
    raise SystemExit(str(error)) from error

target = {
    ("darwin", "arm64"): "macos-arm64",
    ("win32", "AMD64"): "windows-x64",
}.get((sys.platform, platform.machine()))
if target is None:
    raise SystemExit("Build on Apple Silicon macOS or Windows x64.")

from StudioBackdrop.packaging.release_inputs import license_resources

inventory = studio / "packaging" / "components.json"
datas = [
    *((str(path), directory) for path, directory in license_resources()),
    (str(inventory), "StudioBackdrop/packaging"),
    (str(studio / "app" / "lightwork-white.png"), "StudioBackdrop/app"),
    (str(studio / "app" / "lightwork-black.png"), "StudioBackdrop/app"),
    (str(engine / "src" / "studio_backdrop" / "default.yaml"), "studio_backdrop"),
]
if target == "macos-arm64":
    datas.append((str(studio / "packaging" / "LightworkDock.png"), "StudioBackdrop/packaging"))
build_mode = os.environ.get("STUDIO_BUILD_MODE", "release")
if build_mode in ("private-developer", "rehearsal", "release"):
    if target != "macos-arm64":
        raise SystemExit("Studio Select v0.2 requires Apple silicon.")
    if build_mode == "release":
        from StudioBackdrop.packaging.release_inputs import check_release_environment

        check_release_environment()
    from importlib.util import find_spec
    mlx_lib = Path(find_spec("mlx.core").origin).parent / "lib"
    datas.append((str(mlx_lib / "mlx.metallib"), "mlx/lib"))
    if build_mode == "private-developer":
        marker = Path(workpath) / "private-developer-build"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("Private developer build. Do not distribute.\n", encoding="utf-8")
        datas.append((str(marker), "StudioBackdrop/packaging"))
    else:
        from StudioBackdrop.app.general_remove import LAMA
        from StudioBackdrop.app.models import _verified
        from StudioBackdrop.app.studio_select import assets

        model_root = engine / "models"
        manifest = load_components()
        assets(model_root, manifest)
        for item in (manifest["core"], LAMA):
            path = model_root / item["filename"]
            if not _verified(path, item):
                raise SystemExit(f"Invalid embedded model: {path.name}")
            datas.append((str(path), "StudioBackdrop/models"))
else:
    raise SystemExit("Unknown Lightwork build mode.")

def shipped_codec(name):
    if name.partition(".")[2].lstrip("_").split(".")[0] in {"heif", "heic", "hevc", "x265"}:
        return False
    return all(not part.startswith("test") and part != "__main__"
               for part in name.split("."))

analysis = Analysis(
    [str(studio / "app" / "desktop.py")],
    pathex=[str(project), str(engine / "src")],
    datas=datas,
    binaries=[(str(mlx_lib / "libmlx.dylib"), ".")],
    # The MLX extension imports these Python modules at initialization.
    hiddenimports=collect_submodules("imagecodecs", filter=shipped_codec) + [
        "mlx._reprlib_fix", "mlx.__array_api_info", "mlx.utils",
    ],
    # PyMatting uses cached Numba functions that need their source paths.
    module_collection_mode={"pymatting": "py"},
    excludes=["pytest", "pytest_qt", "lupa", "tkinter", "matplotlib", "IPython",
              "pillow_heif", "pyheif", "pyheif_pillow_opener", "heif", "libheif"],
)
# Qt can decode HEIF through macOS even without a bundled libheif.
analysis.binaries = [
    entry for entry in analysis.binaries
    if Path(entry[0]).name not in {"libqmacheif.dylib", "libqheif.dylib", "libqmacheic.dylib"}
]
pyz = PYZ(analysis.pure)
icon = str(studio / "packaging" / "Lightwork.icns")
exe_options = {}
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable,
        VarFileInfo, VarStruct, VSVersionInfo,
    )

    windows_version = (*VERSION_PARTS, BUILD)
    exe_options["icon"] = icon
    exe_options["version"] = VSVersionInfo(
        ffi=FixedFileInfo(filevers=windows_version, prodvers=windows_version),
        kids=[
            StringFileInfo([StringTable("040904B0", [
                StringStruct("FileDescription", "Light Work"),
                StringStruct("FileVersion", f"{VERSION}.{BUILD}"),
                StringStruct("InternalName", "Lightwork"),
                StringStruct("OriginalFilename", "Lightwork.exe"),
                StringStruct("ProductName", "Light Work"),
                StringStruct("ProductVersion", VERSION),
            ])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])]),
        ],
    )
exe = EXE(
    pyz, analysis.scripts, [], exclude_binaries=True, name="Lightwork",
    console=sys.platform == "win32", upx=False, **exe_options,
)
if sys.platform == "darwin":
    # BUNDLE collects the payload directly. There is no second onedir copy.
    app = BUNDLE(
        exe, analysis.binaries, analysis.datas, name="Light Work.app",
        icon=icon,
        bundle_identifier=DESKTOP_IDENTIFIER,
        info_plist={
            "CFBundleName": "Light Work",
            "CFBundleDisplayName": "Light Work",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": str(BUILD),
            "LSMinimumSystemVersion": "15.0",
        },
    )
else:
    distribution = COLLECT(
        exe, analysis.binaries, analysis.datas, name="Lightwork", upx=False,
    )
