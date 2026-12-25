"""Verify the relocated macOS layout and fingerprint the exact payload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from StudioBackdrop.app import models, preflight
from StudioBackdrop.app.general_remove import LAMA
from StudioBackdrop.app.studio_select import assets
from StudioBackdrop.packaging.check_codecs import check_codec_name, check_payload

STUDIO = Path(__file__).resolve().parents[1]
APP = "Light Work.app"
PLUGIN = "Lightwork.lrplugin"
HELPER = "LightworkVision"
MACH_O = {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}


def check_names(directory, names):
    if directory.is_symlink() or {path.name for path in directory.iterdir()} != set(names):
        raise ValueError(f"Unexpected contents in {directory}")


def fingerprint(root, *, folder_icon=False, release=False):
    """Record files and relative links, including executable permissions."""
    entries = {}
    if folder_icon:
        from StudioBackdrop.packaging.rehearsal_dmg import verify_folder_icon

        verify_folder_icon(root)
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if folder_icon and name == "Icon\r":
            continue
        if path.name in {".DS_Store", "private-developer-build", "private-model-directory.txt"}:
            raise ValueError(f"Forbidden file: {name}")
        if release and path.name == "direct_url.json":
            raise ValueError(f"Forbidden file: {name}")
        if path.is_symlink():
            link = os.readlink(path)
            if os.path.isabs(link) or not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"External link: {name}")
            entries[name] = {"link": link}
        elif path.is_file():
            with path.open("rb") as stream:
                magic = stream.read(4)
                stream.seek(0)
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            entries[name] = {"sha256": digest, "mode": path.stat().st_mode & 0o777}
            if magic in MACH_O:
                entries[name]["mach_o"] = True
        elif not path.is_dir():
            raise ValueError(f"Unexpected file type: {name}")
    return entries


def verify_native(path):
    subprocess.run(["/usr/bin/lipo", "-verify_arch", "arm64", str(path)], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(path)], check=True)
    commands = subprocess.check_output(
        ["/usr/bin/otool", "-arch", "arm64", "-l", str(path)], text=True,
    )
    for reference in re.findall(r"^\s*(?:path|name) (.+?) \(offset \d+\)", commands, re.M):
        check_codec_name(reference)
        if reference in {"@loader_path", "@executable_path"}:
            continue
        if not reference.startswith((
            "/System/Library/", "/usr/lib/", "@loader_path/", "@executable_path/", "@rpath/",
        )):
            raise ValueError(f"Unexpected native reference in {path}: {reference}")


def verify_license_payload(app):
    """Match every regular resource to the exact source document."""
    from StudioBackdrop.packaging.release_inputs import license_resources

    resources = app / "Contents/Resources"
    licenses = resources / "Licenses"
    check_names(licenses, ["Light-Work", "Engine", "THIRD-PARTY-NOTICES.md"])
    for source, directory in license_resources():
        path = resources / directory / source.name
        if path.parent != licenses:
            check_names(path.parent, [source.name])
        if (not source.is_file() or source.resolve() != source
                or not path.is_file() or path.resolve() != path
                or not source.stat().st_size or path.read_bytes() != source.read_bytes()):
            raise ValueError(f"Missing or mismatched license resource: {path}")


def verify(root, *, release=False):
    root = root.resolve(strict=True)
    check_payload(root)
    required_directories = [APP, PLUGIN, HELPER, "models"]
    if release:
        from StudioBackdrop.packaging.release_inputs import TARGET, verify_notices

        required_directories.append("Notices")
        notices = models.load_components()["build"][TARGET]["notices"]
        check_names(root / "Notices", notices)
        verify_notices({"notices": notices}, root / "Notices")
    # Only the extracted drag target has the Finder custom icon. The original
    # release fingerprint remains strict and includes every input file.
    folder_icon = (root / "Icon\r").exists()
    if folder_icon:
        required_directories.append("Icon\r")
    check_names(root, required_directories)
    entries = fingerprint(root, folder_icon=folder_icon, release=release)
    verify_license_payload(root / APP)
    plugin = root / PLUGIN
    check_names(plugin, [f"{name}.lua" for name in preflight._PLUGIN_FILES])
    for path in plugin.iterdir():
        if path.is_symlink() or path.read_bytes() != (STUDIO / PLUGIN / path.name).read_bytes():
            raise ValueError(f"Mismatched Lightroom plug-in: {path.name}")

    support = root / APP / "Contents/Frameworks/StudioBackdrop"
    if (support / "packaging/components.json").read_bytes() != models.COMPONENTS.read_bytes():
        raise ValueError("Packaged model inventory differs from source.")
    manifest = models.load_components()
    check_names(root / "models", assets(root / "models", manifest))
    embedded = (support / "models").resolve(strict=True)
    required = [manifest["core"], LAMA]
    check_names(embedded, [item["filename"] for item in required])
    for item in required:
        if not models._verified(embedded / item["filename"], item):
            raise ValueError(f"Invalid embedded model: {item['filename']}")

    for bundle in (root / APP, root / HELPER / HELPER):
        subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", str(bundle)],
                       check=True)
    for name, metadata in entries.items():
        if metadata.get("mach_o"):
            verify_native(root / name)
    launcher = root / APP / "Contents/MacOS/Lightwork"
    subprocess.run([str(launcher), "--preflight"], cwd=root.parent,
                   env={"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin"}, check=True)
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("install", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    if args.report.resolve().is_relative_to(args.install.resolve()):
        parser.error("Store the report outside the payload.")
    entries = verify(args.install, release=args.release)
    with args.report.open("x") as stream:
        json.dump(entries, stream, indent=2)
    print(f"Verified {len(entries)} files and links.")


if __name__ == "__main__":
    main()
