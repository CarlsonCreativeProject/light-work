import io
import sys

import imagecodecs
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from StudioBackdrop.app import apple_imageio, formats, preflight


@pytest.fixture
def master(tmp_path):
    ramp = np.linspace(0, 65535, 96, dtype=np.uint16)
    pixels = np.broadcast_to(ramp[None, :, None], (64, 96, 3)).copy()
    pixels[10:30, 10:30] = (55000, 22500, 2500)
    pixels[35:55, 65:85] = (2750, 58000, 40000)
    pixels[5, 5] = (65535, 0, 0)
    profile = imagecodecs.cms_profile("displayp3")
    path = tmp_path / "master.tif"
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=profile,
                     metadata=None, extratags=[
                         (274, "H", 1, 6, False),
                         (271, "s", 0, "Camera maker", False),
                         (700, "B", 12, b"Develop data", False),
                     ])
    return path, pixels, profile


@pytest.mark.parametrize("codec,bits,compression,quality,ext,lossless",
                         [
                             ("tiff", 16, "none", 90, ".tif", True),
                             ("tiff", 16, "zip", 90, ".tif", True),
                             ("tiff", 16, "lzw", 90, ".tif", True),
                             ("tiff", 8, "none", 90, ".tif", True),
                             ("tiff", 8, "zip", 90, ".tif", True),
                             ("tiff", 8, "lzw", 90, ".tif", True),
                             ("png", 8, "none", 90, ".png", True),
                             ("png", 16, "none", 90, ".png", True),
                             ("jpeg", 8, "none", 1, ".jpg", False),
                             ("jpeg", 8, "none", 100, ".jpg", False),
                             ("avif", 8, "none", 90, ".avif", True),
                             pytest.param("heic", 8, "none", 90, ".heic", False,
                                          marks=pytest.mark.skipif(sys.platform != "darwin",
                                                                   reason="Requires Apple ImageIO")),
                         ])
def test_codecs(master, tmp_path, codec, bits, compression, quality, ext, lossless):
    path, pixels, profile = master
    settings = dict(codec=codec, bits=bits, compression=compression, quality=quality)
    out = formats.encode(path, settings, tmp_path / "encoded")
    sizes, estimated = formats.preview_sizes(path, settings)
    assert not estimated and sizes[0][1] == out.stat().st_size
    assert out.suffix == ext and out != path
    actual, observed_profile, orientation, metadata = formats.inspect(out, codec)
    no_double_develop = "Develop" not in str(metadata) and 700 not in metadata
    assert (actual.dtype.itemsize * 8, actual.shape, orientation) == (bits, (96, 64, 3), 1)
    assert no_double_develop
    expected = np.rot90(pixels, -1).copy()
    if codec == "tiff" and bits == 16:
        assert observed_profile == profile
    else:
        expected_profile = ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(observed_profile)))
        assert "sRGB" in expected_profile
        expected = imagecodecs.cms_transform(expected, profile, observed_profile, colorspace="rgb",
                                             intent=1, outdtype=np.uint8 if bits == 8 else np.uint16)
    if lossless:
        assert np.array_equal(actual, expected)
    if codec == "tiff":
        with tifffile.TiffFile(out) as tiff:
            page = tiff.pages[0]
            expected_compression = {"none": 1, "zip": 8, "lzw": 5}[compression]
            assert page.compression == expected_compression
    if codec != "avif":
        assert metadata[271] == "Camera maker"
    if codec == "jpeg":
        with Image.open(out) as jpeg:
            assert jpeg.quantization[0][0] == (255 if quality == 1 else 1)


@pytest.mark.parametrize("bits,compression,tiff_compression", [
    (16, "none", 1), (16, "zip", 8), (16, "lzw", 5), (8, "none", 1),
])
def test_publish_tiff_with_export_dialog_settings(master, tmp_path, qtbot, bits, compression, tiff_compression):
    from uuid import uuid4

    from StudioBackdrop.app import delivery
    from StudioBackdrop.app.window import _ExportOptions
    from StudioBackdrop.tests.test_delivery import _job

    master_path, pixels, source_icc = master
    linear_red = imagecodecs.cms_transform(
        pixels[5:6, 5:6].astype(np.float32) / 65535,
        source_icc, imagecodecs.cms_profile("linearrgb"), colorspace="rgb", intent=1,
    )[0, 0]
    assert linear_red[0] > 1 and linear_red[1] < 0

    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Sample-106.CR3"
    source.touch()
    job = _job(root, source, 0)
    job["master"] = str(master_path)
    job["approved_master_sha256"] = delivery._digest(master_path)
    options = _ExportOptions(None, formats.normalize({}))
    qtbot.addWidget(options)
    if bits != 16:
        options.bits.setCurrentIndex(options.bits.findData(bits))
    if compression != "none":
        options.compression.setCurrentIndex(options.compression.findData(compression))
    job["export_settings"] = options.settings()

    output = delivery.publish(job, master_path)
    assert output.name == "Sample-106-Edit.tif"
    with tifffile.TiffFile(output) as tiff:
        page = tiff.pages[0]
        assert page.compression == tiff_compression
        assert page.bitspersample == bits
        assert 700 not in page.tags
        actual = page.asarray()
        actual_icc = page.tags[34675].value
    oriented = np.rot90(pixels, -1).copy()
    if bits == 16:
        assert actual_icc == source_icc
        np.testing.assert_array_equal(actual, oriented)
        assert "Source ICC profile" in options.message.text()
        assert "Source ICC profile" in formats.summary(job["export_settings"])
    else:
        assert "sRGB" in ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(actual_icc)))
        expected = imagecodecs.cms_transform(oriented, source_icc, actual_icc, colorspace="rgb",
                                             intent=1, outdtype=np.uint8)
        np.testing.assert_array_equal(actual, expected)
        assert "sRGB" in options.message.text()


def test_codecs_missing_encoder_leaves_no_files(master, tmp_path, monkeypatch):
    path, _, _ = master
    dest = tmp_path / "unavailable"
    monkeypatch.setattr(formats, "_has_avif", lambda: False)
    with pytest.raises(ValueError, match="AVIF"):
        formats.encode(path, {"codec": "avif"}, dest)
    unavailable_files = list(dest.glob("*"))
    assert unavailable_files == []


@pytest.mark.parametrize("icc", [None, b"invalid ICC", imagecodecs.cms_profile("gray")])
def test_tiff_preservation_requires_valid_rgb_profile(tmp_path, icc):
    path = tmp_path / "master.tif"
    tifffile.imwrite(path, np.zeros((3, 4, 3), dtype=np.uint16),
                     photometric="rgb", iccprofile=icc)
    destination = tmp_path / "encoded"
    with pytest.raises((ValueError, imagecodecs.CmsError)):
        formats.encode(path, {}, destination)
    assert not list(destination.glob("*"))


def test_jxl_requires_icc_support(master, tmp_path):
    with pytest.raises(ValueError, match="JPEG XL.*ICC"):
        formats.encode(master[0], {"codec": "jxl"}, tmp_path / "unavailable")


def test_heic_unavailable_blocks_preview_and_encoding(master, tmp_path, monkeypatch):
    monkeypatch.setattr(apple_imageio, "reason", lambda: "Apple ImageIO unavailable")
    settings = {"codec": "heic"}
    assert formats.unavailable_reason("heic") == "Apple ImageIO unavailable"
    with pytest.raises(ValueError, match="ImageIO unavailable"):
        formats.preview_sizes(master[0], settings)
    with pytest.raises(ValueError, match="ImageIO unavailable"):
        formats.encode(master[0], settings, tmp_path / "encoded")
    assert not (tmp_path / "encoded").exists()


def test_profile_matches_only_known_heic_srgb_substitution(monkeypatch, tmp_path):
    srgb = formats._srgb()
    p3 = imagecodecs.cms_profile("displayp3")
    assert formats.profile_matches("heic", p3, p3)
    assert not formats.profile_matches("heic", srgb, None)
    assert not formats.profile_matches("heic", srgb, b"invalid")
    assert not formats.profile_matches("heic", srgb, p3)
    # Even a system file with the expected name must pass the color check.
    system = tmp_path / "sRGB Profile.icc"
    monkeypatch.setattr(formats, "_SYSTEM_SRGB", system)
    system.write_bytes(p3)
    assert not formats.profile_matches("heic", srgb, p3)
    system.unlink()
    assert not formats.profile_matches("heic", srgb, p3)


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires ColorSync's system sRGB profile")
def test_heic_preflight_accepts_only_system_srgb(monkeypatch):
    system = formats._SYSTEM_SRGB.read_bytes()
    srgb = formats._srgb()
    assert formats.profile_matches("heic", srgb, system)
    assert not formats.profile_matches("tiff", srgb, system)
    assert not formats.profile_matches("heic", formats._adobe_rgb(), system)
    assert not formats.profile_matches("heic", imagecodecs.cms_profile("displayp3"), system)
    modified = bytearray(system)
    modified[24:26] = (2000).to_bytes(2, "big")
    assert not formats.profile_matches("heic", srgb, bytes(modified))

    def decode(data):
        output = io.BytesIO()
        with Image.open(io.BytesIO(data)) as image:
            image.save(output, "TIFF", icc_profile=system, exif=image.getexif())
        return output.getvalue()

    monkeypatch.setattr(apple_imageio, "reason", lambda: None)
    monkeypatch.setattr(apple_imageio, "encode", lambda data: data)
    monkeypatch.setattr(apple_imageio, "decode", decode)
    report = {"ok": True, "errors": []}
    preflight.check_heic(report)
    assert report["errors"] == []
    assert report["heic"]["ok"] and report["heic"]["max_rgb_error"] == 0


def test_heic_uses_sanitized_tiff_for_preview_and_export(master, tmp_path, monkeypatch):
    def encode(data):
        with tifffile.TiffFile(io.BytesIO(data)) as tiff:
            page = tiff.pages[0]
            assert page.compression == 1 and page.bitspersample == 8
            assert page.shape == (96, 64, 3)
            assert page.tags[34675].value == formats._adobe_rgb()
            assert page.tags[271].value == "Camera maker"
            assert 274 not in page.tags and 700 not in page.tags
        return b"native" + data

    def decode(data):
        assert data.startswith(b"native")
        return data[len(b"native"):]

    monkeypatch.setattr(apple_imageio, "reason", lambda: None)
    monkeypatch.setattr(apple_imageio, "encode", encode)
    monkeypatch.setattr(apple_imageio, "decode", decode)
    settings = {"codec": "heic", "color_space": "adobe_rgb"}
    out = formats.encode(master[0], settings, tmp_path / "encoded")
    assert formats.preview_sizes(master[0], settings) == (((90, out.stat().st_size),), False)


@pytest.mark.parametrize("failure", ["encode", "decode", "profile", "orientation", "multiple"])
def test_heic_rejects_failed_or_unsafe_output(master, tmp_path, monkeypatch, failure):
    def fail(data):
        raise OSError("ImageIO failed")

    def decode(data):
        if failure == "decode":
            return fail(data)
        with Image.open(io.BytesIO(data)) as image:
            frames = [image.copy()] if failure == "multiple" else []
            exif = Image.Exif()
            if failure == "orientation":
                exif[274] = 6
            output = io.BytesIO()
            image.save(output, "TIFF", save_all=True, append_images=frames, exif=exif,
                       icc_profile=None if failure == "profile" else image.info["icc_profile"])
            return output.getvalue()

    monkeypatch.setattr(apple_imageio, "reason", lambda: None)
    monkeypatch.setattr(apple_imageio, "encode", fail if failure == "encode" else lambda data: data)
    monkeypatch.setattr(apple_imageio, "decode", decode)
    with pytest.raises((OSError, ValueError), match="ImageIO failed|did not match|single delivery"):
        formats.encode(master[0], {"codec": "heic"}, tmp_path / "encoded")
    assert not list((tmp_path / "encoded").iterdir())


def test_host_compatibility_is_independent_of_encoder():
    assert formats.host_reason("tiff") is None
    assert formats.host_reason("heic") is None
    assert formats.host_reason("avif")
    assert formats.host_reason("jxl")


def test_save_reviewed_uses_selected_codec_at_1024(tmp_path, qtbot, monkeypatch):
    from pathlib import Path

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QToolButton

    from StudioBackdrop.tests.test_delivery import _host
    from StudioBackdrop.tests.test_window import open_review

    view = open_review(tmp_path, qtbot, monkeypatch)
    view.resize(1024, 650)
    save_button = next(button for button in view.grid_header_actions.findChildren(QToolButton)
                       if button.defaultAction() == view.save_reviewed)
    qtbot.waitUntil(save_button.isVisible)
    assert view.width() == 1024
    jobs = [row["job"] for row in view.state["photos"].values()]
    for job in jobs:
        Path(job["source"]).touch()
    root = Path(jobs[0]["input"]).parent.parent
    host = _host(root, jobs)
    view.controller.submit({**jobs[0], "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    qtbot.mouseClick(save_button, Qt.MouseButton.LeftButton)
    info = view._export_options_dialog
    assert info.windowTitle() == "Export Settings"
    assert info.codec.currentData() == "tiff"
    info.codec.setCurrentIndex(info.codec.findData("avif"))
    assert "Lightroom host" in info.message.text()
    assert not info.buttons.button(info.buttons.StandardButton.Ok).isEnabled()
    info.codec.setCurrentIndex(info.codec.findData("jpeg"))
    info.quality.setValue(100)
    qtbot.mouseClick(info.buttons.button(info.buttons.StandardButton.Ok), Qt.MouseButton.LeftButton)
    qtbot.waitUntil(lambda: bool(list((root / "import_requests").glob("*.request"))))
    host.poll()
    qtbot.waitUntil(lambda: len(view.state["receipts"]) == 1)
    output = tmp_path / "A-Edit.jpg"
    with Image.open(output) as image:
        assert image.quantization[0][0] == 1
    assert host.counts[str(output)] == 1


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires macOS renamex_np")
def test_exclusive_rename_recovers_an_interrupted_journal(tmp_path, monkeypatch, master):
    import errno
    from pathlib import Path
    from uuid import uuid4

    from StudioBackdrop.app import delivery
    from StudioBackdrop.tests.test_delivery import _job

    root = tmp_path / str(uuid4())
    (root / "input").mkdir(parents=True)
    source = tmp_path / "Original.CR3"
    source.touch()
    prior = tmp_path / "Original-Edit.png"
    prior.write_bytes(b"existing file")
    job = _job(root, source, 0)
    job["master"] = str(master[0])
    job["approved_master_sha256"] = delivery._digest(master[0])
    job["export_settings"] = {"codec": "png", "bits": 16}
    real_journal = delivery._write_journal

    def reject_links(*_):
        raise OSError(errno.ENOTSUP, "Volume does not support hard links")

    def interrupt_before_commit(path, record):
        if record["phase"] == "published":
            raise OSError("Interrupted after exclusive rename")
        real_journal(path, record)

    monkeypatch.setattr(delivery.os, "link", reject_links)
    monkeypatch.setattr(delivery, "_write_journal", interrupt_before_commit)
    with pytest.raises(delivery.PublicationUncertain, match="Interrupted after"):
        delivery.publish(job, Path(job["master"]))
    output = tmp_path / "Original-Edit-2.png"
    actual, _, _, _ = formats.inspect(output, "png")
    assert actual.dtype == np.uint16
    assert prior.read_bytes() == b"existing file"
    assert not list(tmp_path.glob(".lightwork-*.tmp"))

    monkeypatch.setattr(delivery, "_write_journal", real_journal)
    assert delivery.publish(job, Path(job["master"])) == output
    assert not (tmp_path / "Original-Edit-3.png").exists()


def test_rename_reconciliation_rejects_unrelated_identical_file(tmp_path):
    import hashlib

    from StudioBackdrop.app import delivery

    stage = tmp_path / "stage"
    final = tmp_path / "final"
    stage.write_bytes(b"same content")
    final.write_bytes(b"same content")
    record = {
        "phase": "intended", "method": "rename", "stage_id": delivery._file_id(stage),
        "master_sha256": hashlib.sha256(b"same content").hexdigest(),
    }
    stage.unlink()
    with pytest.raises(ValueError, match="Cannot confirm"):
        delivery.verify_journal_file(record, final, stage)


@pytest.mark.parametrize("codec", [
    "tiff",
    pytest.param("heic", marks=pytest.mark.skipif(sys.platform != "darwin", reason="Requires Apple ImageIO")),
])
def test_retains_exif_capture_values_from_rendition(master, tmp_path, codec):
    from PIL.TiffImagePlugin import IFDRational

    capture = tmp_path / "capture.jpg"
    exif = Image.Exif()
    exif[271] = "Camera maker"
    exif[306] = "2026:12:16 09:41:22"
    capture_tags = {
        33434: IFDRational(1, 160),
        33437: IFDRational(28, 10),
        34855: 400,
        36867: "2026:12:01 14:13:12",
        36868: "2026:12:01 14:13:14",
        37386: IFDRational(70, 1),
        42035: "Lens maker",
        42036: "70mm lens",
    }
    exif[34665] = capture_tags
    Image.new("RGB", (96, 64)).save(capture, exif=exif)
    encoded = formats.encode(master[0], {"codec": codec, "capture_source": capture}, tmp_path / "encoded")
    if codec == "heic":
        _, _, orientation, observed = formats.inspect(encoded, codec)
        assert orientation == 1 and observed[271] == "Camera maker"
        assert 306 not in observed
        assert {key: observed[key] for key in capture_tags} == capture_tags
        return
    with Image.open(encoded) as image:
        observed = image.getexif()
        assert observed[271] == "Camera maker"
        assert observed.get(306) is None
        assert observed.get_ifd(34665) == capture_tags
    with tifffile.TiffFile(encoded) as tiff:
        observed = tiff.pages[0].tags[34665].value
        assert observed["DateTimeOriginal"] == capture_tags[36867]
        assert observed["ExposureTime"] == (1, 160)


@pytest.mark.parametrize("invalid", [
    "broken settings", {"codec": "heic", "bits": 16}, {"codec": "unknown"}, {}, {"bits": 8},
    {"codec": "png", "bits": 16, "compression": "lzw", "quality": 90},
])
def test_invalid_saved_export_settings_require_an_explicit_format(tmp_path, qtbot, monkeypatch, invalid):
    from PySide6.QtCore import QSettings, Qt
    from PySide6.QtWidgets import QLabel

    from StudioBackdrop.tests.test_window import open_review

    preferences = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    preferences.setValue("export/confirm", False)
    preferences.setValue("export/settings", invalid)
    preferences.sync()
    view = open_review(tmp_path, qtbot, monkeypatch)
    first = next(iter(view.state["photos"].values()))["job"]
    view.controller.submit({**first, "type": "approve"})
    qtbot.waitUntil(view.save_reviewed.isEnabled)
    commands = []
    monkeypatch.setattr(view.controller, "submit", commands.append)
    view.save_reviewed.trigger()
    assert commands == []
    options = view._export_options_dialog
    assert any("saved export settings" in label.text().lower() for label in options.findChildren(QLabel))
    assert options.codec.currentIndex() == -1
    assert not options.buttons.button(options.buttons.StandardButton.Ok).isEnabled()
    options.codec.setCurrentIndex(options.codec.findData("jpeg"))
    qtbot.mouseClick(options.buttons.button(options.buttons.StandardButton.Ok), Qt.MouseButton.LeftButton)
    assert len(commands) == 1
    assert commands[0]["export_settings"]["codec"] == "jpeg"
