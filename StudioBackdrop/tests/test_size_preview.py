import io
from pathlib import Path
import threading

import imagecodecs
import numpy as np
import pytest
import tifffile
from PIL import Image, ImageCms

from StudioBackdrop.app import formats


@pytest.mark.parametrize("header", [
    bytes.fromhex("00000001 6d646174 0000000000000014"),
    bytes.fromhex("00000000 6d646174"),
])
def test_heic_preview_counts_media_without_extended_box_header(header):
    sample = io.BytesIO(bytes.fromhex("0000000c 66747970 68656963") + header + b"data")
    assert formats._payload_size(sample, "heic") == 4


@pytest.mark.parametrize("header", [
    bytes.fromhex("00000001 6d646174 00000000"),
    bytes.fromhex("00000001 6d646174 000000000000000f"),
    bytes.fromhex("00000001 6d646174 0000000000000020"),
])
def test_heic_preview_rejects_invalid_extended_box_size(header):
    with pytest.raises(ValueError, match="Invalid image container"):
        formats._payload_size(io.BytesIO(header), "heic")


@pytest.fixture
def master(tmp_path):
    path = tmp_path / "master.tif"
    rng = np.random.default_rng(12)
    pixels = rng.integers(0, 65536, (512, 1024, 3), dtype=np.uint16)
    pixels[80:160, 100:180] = (24018, 50000, 13870)
    source_icc = imagecodecs.cms_profile("displayp3")
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=source_icc, metadata=None,
                     extratags=[(271, "s", 0, "Capture camera", False)])
    return path, pixels, source_icc


@pytest.mark.parametrize(("settings", "quality"), [
    ({}, 80), ({"quality": 90}, 90), ({"quality": 1}, 1), ({"quality": 100}, 100),
])
def test_jpeg_defaults_only_when_quality_is_missing(settings, quality):
    assert formats.normalize({"codec": "jpeg", **settings})["quality"] == quality


@pytest.mark.parametrize("quality", [0, 101, 80.0, True])
def test_invalid_quality_is_rejected(quality):
    with pytest.raises(ValueError, match="from 1 to 100"):
        formats.normalize({"codec": "jpeg", "quality": quality})


@pytest.mark.parametrize(("space", "profile_name"), [
    ("srgb", "sRGB"), ("adobe_rgb", "Adobe RGB"), ("source", "Display P3"),
])
def test_jpeg_embeds_the_selected_profile_and_encodes_transformed_pixels(master, tmp_path,
                                                              space, profile_name):
    path, pixels, source_icc = master
    settings = {"codec": "jpeg", "quality": 100, "color_space": space}
    out = formats.encode(path, settings, tmp_path / "delivery")
    with Image.open(out) as image:
        profile = image.info["icc_profile"]
        name = ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(profile)))
        assert profile_name.lower() in name.lower()
        if space == "source":
            assert profile == source_icc
        expected = imagecodecs.cms_transform(
            pixels[110:111, 120:121], source_icc, profile,
            colorspace="rgb", intent=1, outdtype=np.uint8,
        ).ravel()
        np.testing.assert_allclose(np.asarray(image)[110, 120], expected, atol=2)
        assert image.getexif()[271] == "Capture camera"


def test_adobe_rgb_can_report_unavailable(tmp_path, monkeypatch, master):
    monkeypatch.setattr(formats.imagecodecs, "cms_profile", lambda _: b"")
    formats._adobe_rgb.cache_clear()
    settings = {"codec": "jpeg", "color_space": "adobe_rgb"}
    try:
        assert "Adobe RGB" in formats.profile_reason(settings)
        with pytest.raises(ValueError, match="Adobe RGB"):
            formats.encode(master[0], settings, tmp_path / "delivery")
    finally:
        formats._adobe_rgb.cache_clear()


def test_settled_burst_matches_real_output_using_capture_metadata(master, tmp_path, qtbot):
    from StudioBackdrop.app.size_preview import SizePreview

    capture = tmp_path / "capture.jpg"
    exif = Image.Exif()
    exif[271] = "Camera " + ("a" * 200)
    Image.new("RGB", (8, 8)).save(capture, exif=exif)
    scratch = tmp_path / "scratch"
    preview = SizePreview(scratch, debounce_ms=25)
    results = []
    preview.ready.connect(results.append)
    settings = {"codec": "jpeg", "capture_source": capture, "color_space": "source"}
    for quality in (20, 95, 80):
        token = preview.request(master[0], 3, {**settings, "quality": quality})
    qtbot.waitUntil(lambda: len(results) == 1)
    delivered = formats.encode(master[0], {**settings, "quality": 80}, tmp_path / "reference")
    result = results[0]
    assert result.generation == token and result.revision == 3
    assert result.bytes == delivered.stat().st_size
    assert not result.estimated and result.reason is None
    assert not list(scratch.iterdir())


def test_dragging_emits_a_labeled_proxy_then_release_measures(master, tmp_path, qtbot):
    from StudioBackdrop.app.size_preview import SizePreview

    scratch = tmp_path / "scratch"
    preview = SizePreview(scratch, debounce_ms=1)
    with qtbot.waitSignal(preview.ready) as dragging:
        preview.request(master[0], 1, {"codec": "jpeg"}, dragging=True)
    proxy, = dragging.args
    assert proxy.estimated and proxy.bytes > 0
    assert "estimate" in proxy.label.lower()

    with qtbot.waitSignal(preview.ready) as settled:
        preview.request(master[0], 1, {"codec": "jpeg"})
    result, = settled.args
    assert not result.estimated and result.bytes > 0
    assert not list(scratch.iterdir())


@pytest.mark.parametrize("settles_as_jpeg", [True, False])
def test_switch_discards_running_result(master, tmp_path, qtbot, monkeypatch, settles_as_jpeg):
    from StudioBackdrop.app.size_preview import SizePreview

    scratch = tmp_path / "scratch"
    preview = SizePreview(scratch, debounce_ms=0)
    results = []
    preview.ready.connect(results.append)
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    real_encode = formats.encode

    def encode(path, settings, temp):
        if settings["quality"] != 20:
            return real_encode(path, settings, temp)
        entered.set()
        try:
            assert release.wait(5)
            return real_encode(path, settings, temp)
        finally:
            finished.set()

    monkeypatch.setattr(formats, "encode", encode)
    preview.request(master[0], 1, {"codec": "jpeg", "quality": 20})
    qtbot.waitUntil(entered.is_set)
    try:
        other_photo = tmp_path / "second.tif"
        other_photo.write_bytes(master[0].read_bytes())
        token = preview.request(other_photo, 2, {
            "codec": "jpeg" if settles_as_jpeg else "tiff", "quality": 80,
        })
    finally:
        release.set()
    qtbot.waitUntil(finished.is_set)
    qtbot.waitUntil(lambda: not list(scratch.iterdir()))
    qtbot.waitUntil(lambda: len(results) == 1)
    assert results[0].generation == token and results[0].revision == 2
    assert (results[0].bytes is not None) == settles_as_jpeg


@pytest.mark.parametrize("missing", [True, False])
def test_unavailable_measurement_cleans_scratch(tmp_path, qtbot, missing):
    from StudioBackdrop.app.size_preview import SizePreview

    scratch = tmp_path / "scratch"
    preview = SizePreview(scratch, debounce_ms=0)
    path = tmp_path / "master.tif"
    if not missing:
        path.write_bytes(b"malformed working TIFF")
    with qtbot.waitSignal(preview.ready) as pending:
        preview.request(path, 1, {"codec": "jpeg"})
    result, = pending.args
    assert result.bytes is None and result.reason
    assert not list(scratch.glob("**/*"))


def test_sustained_drag_publishes_estimate_for_latest_quality(master, tmp_path, qtbot):
    from PySide6.QtCore import QTimer

    from StudioBackdrop.app.size_preview import SizePreview

    preview = SizePreview(tmp_path / "scratch", debounce_ms=100)
    requested = []
    results = []

    def request_next():
        quality = 20 + len(requested) % 76
        token = preview.request(master[0], 1, {"codec": "jpeg", "quality": quality}, dragging=True)
        requested.append(token)

    preview.ready.connect(lambda result: results.append((requested[-1], result)))
    drag = QTimer()
    drag.setInterval(5)
    drag.timeout.connect(request_next)
    drag.start()
    try:
        qtbot.waitUntil(lambda: len(requested) >= 5 and bool(results), timeout=3000)
        latest, result = results[0]
        assert result.estimated and result.bytes > 0 and result.generation == latest
    finally:
        drag.stop()
        preview.cancel()


@pytest.mark.parametrize("settings", [
    {"codec": "jpeg", "quality": 97},
    {"codec": "tiff", "bits": 8, "compression": "none"},
    {"codec": "png", "bits": 16},
])
def test_batch_measures_every_photo_with_its_capture(master, tmp_path, qtbot, settings):
    from StudioBackdrop.app.size_preview import SizePreview

    capture = tmp_path / "capture.jpg"
    exif = Image.Exif()
    exif[271] = "Camera " + ("a" * 201)
    exif[36867] = "2026:01:02 00:00:00"
    Image.new("RGB", (8, 8)).save(capture, exif=exif)
    second = tmp_path / "second.tif"
    tifffile.imwrite(second, master[1][:50], photometric="rgb", iccprofile=master[2])
    photos = ((str(master[0]), 1, "One", str(capture)), (second, 2, "Two", None))
    preview = SizePreview(tmp_path / "scratch", debounce_ms=0)
    with qtbot.waitSignal(preview.ready) as pending:
        token = preview.request_batch(photos, settings)
    result, = pending.args
    sizes = [formats.encode(Path(path), {**settings, "capture_source": source or path},
                            tmp_path / "reference").stat().st_size for path, _, _, source in photos]
    assert result.generation == token and result.bytes == round(sum(sizes) / len(sizes))
    assert not result.estimated and not result.reason
    assert not (tmp_path / "scratch").exists()


def test_batch_missing_photo_never_returns_partial_average(master, tmp_path, qtbot):
    from StudioBackdrop.app.size_preview import SizePreview

    preview = SizePreview(tmp_path / "scratch", debounce_ms=0)
    with qtbot.waitSignal(preview.ready) as pending:
        preview.request_batch(((master[0], 1, "One", None), (None, 2, "Two", None)), {})
    result, = pending.args
    assert result.bytes is None and result.reason


def test_batch_cancels_between_photos(master, tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.size_preview import SizePreview

    entered, release = threading.Event(), threading.Event()
    calls = []
    measure = formats.preview_sizes

    def block(path, settings, *, dragging):
        calls.append(path)
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return measure(path, settings, dragging=dragging)

    monkeypatch.setattr(formats, "preview_sizes", block)
    preview = SizePreview(tmp_path / "scratch", debounce_ms=0)
    results = []
    preview.ready.connect(results.append)
    first = (master[0], 1, "One", None)
    second = (master[0], 2, "Two", None)
    preview.request_batch((first, second), {"codec": "png"})
    qtbot.waitUntil(entered.is_set)
    token = preview.request_batch((first,), {})
    release.set()
    qtbot.waitUntil(lambda: len(results) == 1)
    assert results[0].generation == token and results[0].bytes
    assert len(calls) == 2


def test_batch_drag_reuses_samples_and_settles_at_selected_quality(master, tmp_path, qtbot, monkeypatch):
    from StudioBackdrop.app.size_preview import SizePreview

    measure = formats.preview_sizes
    measurements = []

    def count(path, settings, *, dragging):
        measurements.append(dragging)
        return measure(path, settings, dragging=dragging)

    monkeypatch.setattr(formats, "preview_sizes", count)
    preview = SizePreview(tmp_path / "scratch", debounce_ms=0)
    photos = ((master[0], 1, "Photo", None),)
    for quality, dragging in ((20, True), (95, True), (95, False)):
        with qtbot.waitSignal(preview.ready) as pending:
            token = preview.request_batch(photos, {"codec": "jpeg", "quality": quality}, dragging=dragging)
        result, = pending.args
        assert result.generation == token and result.estimated == dragging and result.bytes
        if quality == 20:
            low = result.bytes
        else:
            assert result.bytes > low
    assert measurements == [True, False]


@pytest.mark.parametrize("shape", [(1024, 1536), (1536, 1024)])
def test_sampled_jpeg_keeps_native_blocks_and_fixed_metadata(shape, tmp_path):
    path = tmp_path / "master.tif"
    pixels = np.random.default_rng(1).integers(0, 65536, (*shape, 3), dtype=np.uint16)
    tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=formats._srgb(),
                     extratags=[(271, "s", 0, "Camera " + "a" * 12000, False)])
    settings = {"codec": "jpeg", "quality": 80}
    sizes, estimated = formats.preview_sizes(path, settings)
    actual = formats.encode(path, settings, tmp_path / "reference").stat().st_size
    assert estimated and sizes[0][1] == pytest.approx(actual, rel=0.01)
