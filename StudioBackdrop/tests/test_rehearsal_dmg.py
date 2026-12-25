"""Verify the fixed Finder layout without opening a Finder window."""

import plistlib
import struct

import pytest
from PIL import Image

from StudioBackdrop.packaging import rehearsal_dmg as dmg
from StudioBackdrop.packaging import verify_install


def test_finder_layout():
    data = dmg.finder_layout()
    assert data[4:8] == b"Bud1"
    allocator = 4 + struct.unpack_from(">I", data, 8)[0]
    block_count, _ = struct.unpack_from(">II", data, allocator)
    blocks = struct.unpack_from(f">{block_count}I", data, allocator + 8)
    cursor = allocator + 8 + ((block_count + 255) // 256) * 256 * 4
    directory_count = struct.unpack_from(">I", data, cursor)[0]
    assert directory_count == 1
    cursor += 4
    directory = {}
    for _ in range(directory_count):
        length = data[cursor]
        cursor += 1
        name = data[cursor:cursor + length]
        cursor += length
        directory[name] = struct.unpack_from(">I", data, cursor)[0]
        cursor += 4
    assert b"DSDB" in directory
    descriptor = 4 + (blocks[directory[b"DSDB"]] & ~31)
    root, levels, record_count, node_count, page_size = struct.unpack_from(">IIIII", data, descriptor)
    assert (levels, node_count, page_size) == (0, 1, 4096)
    leaf = 4 + (blocks[root] & ~31)
    count = struct.unpack_from(">I", data, leaf + 4)[0]
    assert count == record_count == 5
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
    assert window["WindowBounds"] == "{{200, 300}, {660, 460}}"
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
            assert background.size == (660 * scale, 428 * scale)
            assert background.info["dpi"] == (72 * scale, 72 * scale)
    assert (stage / ".VolumeIcon.icns").read_bytes() == (dmg.PACKAGING / "Lightwork.icns").read_bytes()
    assert (tmp_path / "layout-preview.png").is_file()
    with Image.open(tmp_path / "layout-preview.png") as preview:
        x, y = dmg.POSITIONS[dmg.FOLDER]
        size = dmg.ICON_SIZE
        expected = Image.open(dmg.PACKAGING / "Lightwork.icns").convert("RGB")
        expected = expected.resize((size, size), Image.Resampling.LANCZOS)
        left, top = x - size // 2, y - size // 2
        assert preview.crop((left, top, left + size, top + size)).tobytes() == expected.tobytes()


def test_custom_icon_survives_ditto_and_only_verified_metadata_is_excluded(tmp_path):
    folder = tmp_path / dmg.FOLDER
    folder.mkdir()
    (folder / "sample").write_bytes(b"fixture")
    original = verify_install.fingerprint(folder)
    dmg.set_folder_icon(folder)
    copy = tmp_path / "copy"
    dmg.run("/usr/bin/ditto", folder, copy)
    dmg.verify_folder_icon(copy)
    assert verify_install.fingerprint(copy, folder_icon=True) == original
    assert dmg.FOLDER_ICON in verify_install.fingerprint(copy)

    fork = copy / dmg.FOLDER_ICON / "..namedfork/rsrc"
    resource = fork.read_bytes()
    data, index, size, length = struct.unpack_from(">IIII", resource)
    assert resource[data + 4:data + size] == (dmg.PACKAGING / "Lightwork.icns").read_bytes()
    assert resource[index:index + 16] == resource[:16]
    assert index + length == len(resource)
    assert struct.unpack_from(">4sHHh", resource, index + 30) == (b"icns", 0, 10, -16455)
    fork.write_bytes(resource[:-1] + b"\x01")
    with pytest.raises(ValueError, match="resource"):
        verify_install.fingerprint(copy, folder_icon=True)


def test_custom_icon_rejects_data_and_missing_finder_flag(tmp_path):
    dmg.set_folder_icon(tmp_path)
    dmg.run("/usr/bin/xattr", "-wx", dmg.FINDER_INFO, "00" * 32, tmp_path)
    with pytest.raises(ValueError, match="Finder flags"):
        dmg.verify_folder_icon(tmp_path)
    (tmp_path / dmg.FOLDER_ICON).write_bytes(b"extra data")
    with pytest.raises(ValueError, match="icon file"):
        dmg.verify_folder_icon(tmp_path)


def test_reject_external_symlink(tmp_path):
    install = tmp_path / "install"
    install.mkdir()
    (install / "outside").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="External link"):
        dmg.inventory(install)
