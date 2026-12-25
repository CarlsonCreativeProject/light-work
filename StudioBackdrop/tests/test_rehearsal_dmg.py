"""Verify the fixed Finder layout without opening a Finder window."""

import plistlib
import struct

import pytest
from PIL import Image

from StudioBackdrop.packaging import rehearsal_dmg as dmg


def test_finder_layout():
    data = dmg.finder_layout()
    assert data[4:8] == b"Bud1"
    allocator = 4 + struct.unpack_from(">I", data, 8)[0]
    leaf = 4 + (struct.unpack_from(">I", data, allocator + 16)[0] & ~31)
    count = struct.unpack_from(">I", data, leaf + 4)[0]
    assert count == 5
    cursor = leaf + 8
    values = {}
    for _ in range(count):
        length = struct.unpack_from(">I", data, cursor)[0]
        cursor += 4
        name = data[cursor:cursor + 2 * length].decode("utf-16-be")
        cursor += 2 * length
        key, kind, size = struct.unpack_from(">4s4sI", data, cursor)
        cursor += 12
        if kind == b"long":
            values[name, key] = size
        else:
            assert kind == b"blob"
            values[name, key] = data[cursor:cursor + size]
            cursor += size
    assert values[".", b"vSrn"] == 1
    window = plistlib.loads(values[".", b"bwsp"])
    assert window["WindowBounds"] == "{{200, 300}, {660, 432}}"
    view = plistlib.loads(values[".", b"icvp"])
    assert view["iconSize"] == 112
    assert view["backgroundType"] == 2
    alias = view["backgroundImageAlias"]
    assert b"/.background/background.tiff" in alias
    assert b"/Volumes/Light Work INTERNAL" in alias
    assert len(alias) == struct.unpack_from(">H", alias, 4)[0]
    for name, coordinates in dmg.POSITIONS.items():
        assert struct.unpack_from(">II", values[name, b"Iloc"]) == coordinates


def test_artwork(tmp_path):
    stage = tmp_path / "image"
    stage.mkdir()
    dmg.write_artwork(stage)
    with Image.open(stage / ".background/background.tiff") as background:
        assert background.n_frames == 2
        for scale in (1, 2):
            background.seek(scale - 1)
            assert background.size == (660 * scale, 400 * scale)
            assert background.info["dpi"] == (72 * scale, 72 * scale)
    assert (stage / ".VolumeIcon.icns").read_bytes() == (dmg.PACKAGING / "Lightwork.icns").read_bytes()
    assert (tmp_path / "layout-preview.png").is_file()


def test_reject_external_symlink(tmp_path):
    install = tmp_path / "install"
    install.mkdir()
    (install / "outside").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="External link"):
        dmg.inventory(install)
