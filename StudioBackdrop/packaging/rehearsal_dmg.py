"""Create and verify an internal Light Work rehearsal image on macOS."""

import hashlib
import os
import plistlib
import shutil
import json
import struct
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

PACKAGING = Path(__file__).resolve().parent
STUDIO = PACKAGING.parent
REHEARSAL = STUDIO.parents[1] / "Rehearsal"
VOLUME = "Light Work INTERNAL"
TITLE = "INTERNAL • NOT FOR DISTRIBUTION"
FOLDER = "Light Work"
POSITIONS = {FOLDER: (196, 198), "Applications": (464, 198)}
WIDTH, HEIGHT = 660, 428
ICON_SIZE = 112
FOLDER_ICON = "Icon\r"
FINDER_INFO = "com.apple.FinderInfo"


class ImageDesign(NamedTuple):
    volume: str
    title: str
    color: str
    filename: str


INTERNAL = ImageDesign(
    VOLUME, TITLE, "#9b3229", "Light-Work-0.1.0-INTERNAL-NOT-FOR-DISTRIBUTION.dmg",
)


def background(scale, design=INTERNAL):
    image = Image.new("RGB", (WIDTH * scale, HEIGHT * scale), "#f6f6f8")
    draw = ImageDraw.Draw(image)

    def label(y, text, size, color, weight="Regular"):
        font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size * scale)
        if weight != "Regular":
            for index in range(1, 16):
                face = ImageFont.truetype(font.path, size * scale, index=index)
                if face.getname()[1] == weight:
                    font = face
                    break
        draw.text((WIDTH * scale // 2, y * scale), text, font=font, fill=color, anchor="mm")

    icon = Image.open(PACKAGING / "LightworkDock.png").convert("RGBA")
    icon = icon.resize((52 * scale, 52 * scale), Image.Resampling.LANCZOS)
    image.paste(icon, (218 * scale, 40 * scale), icon)
    label(27, design.title, 13, design.color, "Bold")
    draw.text((354 * scale, 65 * scale), "Light Work", anchor="mm", fill="#1c1d22",
              font=ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 30 * scale, index=1))
    label(104, "Drag the entire Light Work folder to Applications.", 16, "#383940")
    draw.line([(302 * scale, 198 * scale), (358 * scale, 198 * scale)], "#83858f", 3 * scale)
    draw.line([(345 * scale, 185 * scale), (358 * scale, 198 * scale),
               (345 * scale, 211 * scale)], "#83858f", 3 * scale)
    draw.line([(60 * scale, 292 * scale), (600 * scale, 292 * scale)], "#d3d4d9", scale)
    label(321, "After copying, eject this disk image.", 15, "#26272c", "Bold")
    label(348, "In Lightroom Classic, open File > Plug-in Manager and click Add.", 14, "#383940")
    label(371, "Select Applications / Light Work / Lightwork.lrplugin.", 14, "#383940")
    return image


def write_artwork(root, design=INTERNAL):
    artwork = root / ".background"
    artwork.mkdir()
    # Finder needs both logical and Retina representations in the same TIFF.
    pages = [background(scale, design) for scale in (1, 2)]
    for scale, page in enumerate(pages, 1):
        page.encoderinfo = {"dpi": (72 * scale, 72 * scale)}
    pages[0].save(artwork / "background.tiff", save_all=True, append_images=pages[1:],
                  compression="tiff_adobe_deflate", dpi=(72, 72))
    shutil.copyfile(PACKAGING / "Lightwork.icns", root / ".VolumeIcon.icns")
    preview = pages[0].copy()
    for name, (x, y) in POSITIONS.items():
        asset = (PACKAGING / "Lightwork.icns" if name == FOLDER else
                 Path("/System/Library/CoreServices/CoreTypes.bundle/Contents/Resources/ApplicationsFolderIcon.icns"))
        icon = Image.open(asset)
        icon = icon.convert("RGBA").resize((ICON_SIZE, ICON_SIZE), Image.Resampling.LANCZOS)
        preview.paste(icon, (x - ICON_SIZE // 2, y - ICON_SIZE // 2), icon)
        ImageDraw.Draw(preview).text((x, 268), name, anchor="mm", fill="black",
                                     font=ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 15))
    preview.save(root.parent / "layout-preview.png")


def icon_resource():
    """Encode the complete ICNS as the custom-icon resource in a classic resource fork."""
    data = (PACKAGING / "Lightwork.icns").read_bytes()
    payload = struct.pack(">I", len(data)) + data
    # One icns type, one unnamed resource (-16455), no attributes or name list.
    types = struct.pack(">H4sHHhHII", 0, b"icns", 0, 10, -16455, 0xffff, 0, 0)
    index = bytes(8) + struct.pack(">HH", 28, 28 + len(types)) + types
    header = struct.pack(">IIII", 256, 256 + len(payload), len(payload), 16 + len(index))
    return header + bytes(240) + payload + header + index


def set_folder_icon(folder):
    """Decorate only the staged drag target, outside the signed app bundle."""
    icon = folder / FOLDER_ICON
    icon.touch(exist_ok=False)
    (icon / "..namedfork/rsrc").write_bytes(icon_resource())
    for path, metadata in (
        (icon, b"iconMACS" + b"\x40\x00" + bytes(22)),
        (folder, bytes(8) + b"\x04\x00" + bytes(22)),
    ):
        subprocess.run(["/usr/bin/xattr", "-wx", FINDER_INFO, metadata.hex(), path], check=True)


def verify_folder_icon(folder):
    """Require the hidden zero-byte icon, both Finder flags and the exact resource."""
    icon = folder / FOLDER_ICON
    if (icon.is_symlink() or not icon.is_file() or icon.stat().st_size
            or icon.stat().st_nlink != 1):
        raise ValueError("Invalid custom folder icon file.")
    for path, flag in ((icon, 0x4000), (folder, 0x0400)):
        value = subprocess.run(
            ["/usr/bin/xattr", "-px", FINDER_INFO, path], capture_output=True, text=True,
        )
        metadata = bytes.fromhex(value.stdout)
        if value.returncode or len(metadata) != 32 or not int.from_bytes(metadata[8:10], "big") & flag:
            raise ValueError("Invalid custom folder icon Finder flags.")
    if (icon / "..namedfork/rsrc").read_bytes() != icon_resource():
        raise ValueError("Invalid custom folder icon resource.")


def background_alias(design=INTERNAL):
    """A version 2 Finder alias with only volume-relative hints, no host paths."""
    def field(kind, data):
        return struct.pack(">HH", kind, len(data)) + data + bytes(len(data) % 2)

    def unicode_name(name):
        return struct.pack(">H", len(name)) + name.encode("utf-16-be")

    filename = "background.tiff"
    # Finder resolves the path on the named volume. Dates and inode IDs are hints.
    timestamp = 0xE6EC8D80
    header = struct.pack(">4sHHH28pI2sHI64pII8sHHI2s10s", b"", 0, 2, 0,
                         design.volume.encode(), timestamp, b"H+", 5, 25, filename.encode(),
                         26, timestamp, b"", 65535, 65535, 0xD02, b"", b"")
    fields = [
        field(0, b".background"),
        field(16, struct.pack(">Q", timestamp << 16)),
        field(17, struct.pack(">Q", timestamp << 16)),
        field(1, struct.pack(">I", 25)),
        field(2, f"{design.volume}:.background:\0{filename}".encode()),
        field(14, unicode_name(filename)),
        field(15, unicode_name(design.volume)),
        field(18, f"/.background/{filename}".encode()),
        field(19, f"/Volumes/{design.volume}".encode()),
        field(65535, b""),
    ]
    record = bytearray(header + b"".join(fields))
    struct.pack_into(">H", record, 4, len(record))
    return bytes(record)


def finder_layout(design=INTERNAL):
    """Write a single-leaf Bud1 store for the volume root and its two icons."""
    def blob(name, key, value):
        return (struct.pack(">I", len(name)) + name.encode("utf-16-be") + key
                + b"blob" + struct.pack(">I", len(value)) + value)

    window = dict(ShowStatusBar=False, ShowToolbar=False, ShowTabView=False,
                  ContainerShowSidebar=False, ShowSidebar=False,
                  WindowBounds=f"{{{{200, 300}}, {{{WIDTH}, {HEIGHT + 32}}}}}")
    view = dict(viewOptionsVersion=1, backgroundType=2, backgroundImageAlias=background_alias(design),
                backgroundColorRed=1.0, backgroundColorGreen=1.0, backgroundColorBlue=1.0,
                gridOffsetX=0.0, gridOffsetY=0.0, gridSpacing=100.0, arrangeBy="none",
                showIconPreview=True, showItemInfo=False, labelOnBottom=True, textSize=15.0,
                iconSize=float(ICON_SIZE))
    records = [
        blob(".", b"bwsp", plistlib.dumps(window, fmt=plistlib.FMT_BINARY)),
        blob(".", b"icvp", plistlib.dumps(view, fmt=plistlib.FMT_BINARY)),
        struct.pack(">I", 1) + b"\x00.vSrnlong" + struct.pack(">I", 1),
    ]
    for name, position in sorted(POSITIONS.items()):
        records.append(blob(name, b"Iloc", struct.pack(">IIII", *position, 0xffffffff, 0xffff0000)))

    # Offsets are relative to byte four. The low five bits encode log2(block size).
    data = bytearray(4 + 16384)
    struct.pack_into(">I4sIII", data, 0, 1, b"Bud1", 2048, 2048, 2048)
    struct.pack_into(">IIIII", data, 36, 2, 0, len(records), 1, 4096)
    struct.pack_into(">IIIII", data, 2052, 3, 0, 2048 | 11, 32 | 5, 8192 | 13)
    offset = 2052 + 8 + 256 * 4
    struct.pack_into(">IB4sI", data, offset, 1, 4, b"DSDB", 1)
    offset += 13
    for power in range(32):
        free = power in (6, 7, 8, 9, 10, 12) or 14 <= power <= 30
        struct.pack_into(">I", data, offset, int(free))
        offset += 4
        if free:
            struct.pack_into(">I", data, offset, 1 << power)
            offset += 4
    leaf = struct.pack(">II", 0, len(records)) + b"".join(records)
    if len(leaf) > 4096:
        raise ValueError("Finder layout exceeds one page")
    data[8196:8196 + len(leaf)] = leaf
    return bytes(data)


def run(*args):
    subprocess.run(args, check=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root, *, folder_icon=False):
    """Reject escaping links and compare all file content and executable flags."""
    result = {}
    if folder_icon:
        verify_folder_icon(root)
    for path in root.rglob("*"):
        relative = str(path.relative_to(root))
        if folder_icon and relative == FOLDER_ICON:
            continue
        if path.is_symlink():
            target = os.readlink(path)
            if os.path.isabs(target) or not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"External link in install: {relative}")
            result[relative] = ("link", target)
        elif path.is_file():
            result[relative] = (digest(path), bool(path.stat().st_mode & 0o111))
        elif not path.is_dir():
            raise ValueError(f"Unexpected file: {relative}")
    return result


def make_image(install, output, design=INTERNAL):
    stage = output / "image"
    stage.mkdir()
    write_artwork(stage, design)
    (stage / ".DS_Store").write_bytes(finder_layout(design))
    (stage / "Applications").symlink_to("/Applications")
    run("/usr/bin/ditto", install, stage / FOLDER)
    set_folder_icon(stage / FOLDER)
    verify_folder_icon(stage / FOLDER)
    image = output / design.filename
    # DiscRecording hybrid images inject FinderInfo into signed libraries.
    run("/usr/bin/hdiutil", "create", "-srcfolder", stage, "-fs", "APFS",
        "-volname", design.volume, "-format", "UDZO", image)
    if image.stat().st_size >= 2 ** 31:
        raise ValueError("Image exceeds the GitHub release asset limit.")
    run("/usr/bin/hdiutil", "verify", image)
    mount = output / "mounted"
    mount.mkdir()
    run("/usr/bin/hdiutil", "attach", "-readonly", "-nobrowse", "-noautoopen",
        "-mountpoint", mount, image)
    try:
        if not os.statvfs(mount).f_flag & os.ST_RDONLY:
            raise ValueError("Image was not mounted read-only")
        if os.readlink(mount / "Applications") != "/Applications":
            raise ValueError("Invalid Applications shortcut")
        for name in (".DS_Store", ".background/background.tiff", ".VolumeIcon.icns"):
            if digest(mount / name) != digest(stage / name):
                raise ValueError(f"Invalid mounted artwork: {name}")
        verify_folder_icon(mount / FOLDER)
        copy = output / "Extracted Light Work"
        run("/usr/bin/ditto", mount / FOLDER, copy)
    finally:
        run("/usr/bin/hdiutil", "detach", mount)
    if inventory(copy, folder_icon=True) != inventory(install):
        raise ValueError("Extracted install differs from source")
    return image, copy


def main():
    if len(sys.argv) != 1:
        raise SystemExit("This command accepts no arguments and only builds an internal rehearsal.")
    if REHEARSAL.is_symlink() or (REHEARSAL / "install").is_symlink():
        raise ValueError("Expected a local rehearsal directory.")
    if not (REHEARSAL / "NOT FOR DISTRIBUTION.txt").is_file():
        raise ValueError("Missing internal rehearsal marker.")
    sys.path.insert(0, str(STUDIO.parent))
    from StudioBackdrop.packaging.verify_install import verify

    install = REHEARSAL / "install"
    source = verify(install)
    output = Path(tempfile.mkdtemp(prefix="dmg-", dir=REHEARSAL))
    print(f"{TITLE} — {output}", flush=True)
    image, copy = make_image(install, output)
    if verify(copy) != source:
        raise ValueError("Verified extraction differs from validated input.")
    (output / "payload.json").write_text(json.dumps(source, indent=2))
    checksum = digest(image)
    image.with_suffix(".dmg.sha256").write_text(f"{checksum}  {image.name}\n")
    print(f"{image.name} ({image.stat().st_size} bytes)\nSHA-256 {checksum}")


if __name__ == "__main__":
    main()

